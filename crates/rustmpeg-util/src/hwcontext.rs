//! `libavutil/hwcontext.c` (FFmpeg release/9.1) — the generic hardware
//! device / hardware frames context lifecycle: device-type name lookup,
//! `AVHWDeviceContext` allocation/initialisation/derivation,
//! `AVHWFramesContext` allocation/initialisation, frame allocation,
//! software<->hardware transfer, mapping and frame-context derivation.
//!
//! Every function is a literal port of the corresponding C function in
//! `libavutil/hwcontext.c` (release/9.1).  The public structs mirror
//! `libavutil/hwcontext.h`; [`HWContextType`] mirrors `hwcontext_internal.h`.
//!
//! # Safe-Rust model (the crate is `#![forbid(unsafe_code)]`)
//!
//! Upstream stores the context structs *inside* the `AVBufferRef` data
//! allocation (`av_buffer_create((uint8_t*)ctx, sizeof(*ctx), ...)`), and
//! callers/backends recover them with `ref->data` casts.  Safe Rust cannot
//! cast a `Vec<u8>` back into a struct, so the contexts live in process-wide
//! registries and the `AVBufferRef` carries an 8-byte little-endian unique id
//! as its data:
//!
//! | C                                          | Rust                                                        |
//! |--------------------------------------------|-------------------------------------------------------------|
//! | `AVBufferRef *` device/frames handle       | [`AVBufferRef`] whose `data` is the 8-byte LE context id     |
//! | `ref->data` cast to the context struct     | registry lookup by id (`av_hwdevice_ctx_with` / `av_hwframe_ctx_with`) |
//! | `FFHWDeviceContext` / `FFHWFramesContext`  | the internal trailing fields are *flattened* into [`AVHWDeviceContext`] / [`AVHWFramesContext`] (see below) |
//! | `void *hwctx`, `void *user_opaque`         | `Option<Vec<u8>>` (owned, zeroed, freed on drop) / `Option<Box<dyn Any + Send + Sync>>` |
//! | `const AVClass *av_class`                  | embedded [`OptObject`] (`opts`), crate convention for AVOptions-enabled structs |
//! | `ff_mutex_t transfer_pool_lock`            | `Mutex<()>`                                                 |
//! | `AVHWDeviceContext *device_ctx` (raw ptr)  | `u64` device id (0 = NULL), for identity comparison         |
//!
//! The flattened internal fields (`hw_type`, `source_device`, `source_frames`,
//! `pool_internal`, `transfer_pool`, `transfer_pool_size`,
//! `source_allocation_map_flags`, `id`) are the trailing members of the C
//! `FFHWDeviceContext` / `FFHWFramesContext`.  Upstream backends reach them
//! with the `ffhwframesctx()` pointer cast; appending them to the public
//! struct is the safe-Rust equivalent and keeps the C callback signatures
//! (`&mut AVHWDeviceContext` / `&mut AVHWFramesContext`) intact.
//!
//! # Locking
//!
//! Each registry is one `Mutex<HashMap<u64, Context>>`.  Every public
//! function and internal helper acquires the lock, performs *its own*
//! operation (including its backend callback), and releases it before
//! returning; no lock is held across a call into another public function
//! (which would deadlock on the non-reentrant `Mutex`).  The C API is not
//! reentrant for a single context either, so a backend that re-enters the
//! same registry from its own callback is unsupported (documented limit).
//!
//! # Documented limits / deviations
//!
//! * **No hardware backends are registered.**  `hw_table` is empty (upstream
//!   populates it from `CONFIG_CUDA`/`CONFIG_VAAPI`/... which are not built in
//!   this clean-room port), so `av_hwdevice_ctx_alloc()` returns `None` for
//!   every type, `av_hwdevice_iterate_types()` always returns
//!   `AV_HWDEVICE_TYPE_NONE`, and `av_hwdevice_ctx_create()` returns
//!   `AVERROR(ENOMEM)`.  A `#[cfg(test)]` stub backend exercises the
//!   lifecycle in the unit tests only.
//! * **Frame-side references are not counted.**  In C, `frame->hw_frames_ctx`
//!   is an `AVBufferRef` that keeps the frames context alive.  Here it is a
//!   `frame::AVBuffer` (an `Arc<Vec<u8>>` with no drop callback) holding the
//!   id, so a frame does *not* extend the context's lifetime: the caller must
//!   keep the frames-context `AVBufferRef` alive while any frame uses it
//!   (otherwise the registry entry is gone and lookups return
//!   `AVERROR(EINVAL)` — a safe degradation of C's use-after-free).
//! * **`HWMapDescriptor` unmap callback is not automatic.**  C runs
//!   `ff_hwframe_unmap()` when the last reference to a mapped frame's
//!   `buf[0]` disappears.  The crate's `frame::AVBuffer` has no drop
//!   callback, so the descriptor is retained in a process-lifetime registry
//!   (a small, bounded leak) and the backend `unmap` callback is *not*
//!   invoked automatically.  The `av_hwframe_map()` unmap *path* (copying the
//!   original source frame) is fully functional.
//! * **`av_frame_alloc()` is infallible** in this crate (returns `AVFrame`,
//!   not `Option`), so the C `av_frame_alloc() == NULL` OOM checks are dead
//!   code here; `av_calloc`/`av_mallocz` OOM is still modelled.
//! * **`frame->extended_data = frame->data`** is a no-op: the crate's
//!   `AVFrame` has no `extended_data` pointer (it uses `data_offset` /
//!   `extended_data_offset`).
//! * **Transfer-buffer copy.**  `av_hwframe_get_transfer_buffer()` allocates
//!   through the transfer pool (`AVBufferPool`) like C, but the pool hands
//!   out `buffer::AVBufferRef` while `AVFrame.buf[0]` is `frame::AVBuffer`;
//!   the bytes are therefore copied into the frame (C shares the buffer).
//! * **Log item name.**  `hwdevice_ctx_class.item_name` is `None` (the C
//!   `hwdevice_ctx_get_name` returns the per-instance `hw_type->name`, which
//!   is not reachable from the crate's `OptObject`); the log prefix falls
//!   back to the class name.  Message text, level and order are preserved.
//! * **`hwconfig`** is a byte buffer (`Option<Vec<u8>>` / `Option<&[u8]>`);
//!   backends interpret the layout (C uses `void *`).
//! * **Pixel-format lists** (`pix_fmts`, `valid_hw_formats`, ...) are Rust
//!   slices/`Vec`s without the C `AV_PIX_FMT_NONE` terminator; readers stop
//!   at the terminator if a backend supplies one.
//! * **`device_derive`** receives `&mut` for both arguments (the C signature
//!   is non-const on both); the destination is temporarily removed from the
//!   registry while the callback runs so both entries can be borrowed.
//! * **`av_hwframe_get_buffer` / `transfer_data_alloc`** log the
//!   "Failed to map frame into derived frame context" / transfer messages
//!   without a log context where the registry lock would have to be re-taken.

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::buffer::{
    av_buffer_alloc, av_buffer_create, av_buffer_pool_get, av_buffer_pool_init,
    av_buffer_pool_init2, av_buffer_pool_uninit, av_buffer_ref, av_buffer_unref, AVBufferPool,
    AVBufferRef, AV_BUFFER_FLAG_READONLY,
};
use crate::error::averror;
use crate::frame::{
    av_frame_alloc, av_frame_free, av_frame_move_ref, av_frame_ref, av_frame_replace,
    av_frame_unref, AVBuffer as FrameBuffer, AVFrame,
};
use crate::imgutils::{av_image_fill_linesizes, av_image_fill_plane_sizes, ffalign};
use crate::log::{av_default_item_name, av_log, AV_LOG_ERROR};
use crate::mem::{av_calloc, av_mallocz};
use crate::opt::{class_category, AVClass, AVDictionary, OptObject};
use crate::pixdesc_data::av_pix_fmt_desc_get;
use crate::pixfmt::{av_pix_fmt_name, AV_PIX_FMT_NONE};
use crate::version::LIBAVUTIL_VERSION_INT;

// POSIX errno via AVERROR(e) = -(e) (errno.h).  Kept local: error.rs only
// carries the FFERRTAG family.
const ENOMEM: i32 = averror(12);
const EINVAL: i32 = averror(22);
const ENOSYS: i32 = averror(38);

/// `INT_MAX`.
const INT_MAX: i32 = i32::MAX;
/// `FRAME_ALIGN` (frame.c, `HAVE_SIMD_ALIGN_64`).
const FRAME_ALIGN: i32 = 64;

// ======================================================================
// hwcontext.h — enums & flags (crate convention: C enums are i32)
// ======================================================================

/// `enum AVHWDeviceType` (hwcontext.h), in declaration order.
pub const AV_HWDEVICE_TYPE_NONE: i32 = 0;
pub const AV_HWDEVICE_TYPE_VDPAU: i32 = 1;
pub const AV_HWDEVICE_TYPE_CUDA: i32 = 2;
pub const AV_HWDEVICE_TYPE_VAAPI: i32 = 3;
pub const AV_HWDEVICE_TYPE_DXVA2: i32 = 4;
pub const AV_HWDEVICE_TYPE_QSV: i32 = 5;
pub const AV_HWDEVICE_TYPE_VIDEOTOOLBOX: i32 = 6;
pub const AV_HWDEVICE_TYPE_D3D11VA: i32 = 7;
pub const AV_HWDEVICE_TYPE_DRM: i32 = 8;
pub const AV_HWDEVICE_TYPE_OPENCL: i32 = 9;
pub const AV_HWDEVICE_TYPE_MEDIACODEC: i32 = 10;
pub const AV_HWDEVICE_TYPE_VULKAN: i32 = 11;
pub const AV_HWDEVICE_TYPE_D3D12VA: i32 = 12;
pub const AV_HWDEVICE_TYPE_AMF: i32 = 13;
/// OpenHarmony Codec device.
pub const AV_HWDEVICE_TYPE_OHCODEC: i32 = 14;

/// `enum AVHWFrameTransferDirection` (hwcontext.h).
pub const AV_HWFRAME_TRANSFER_DIRECTION_FROM: i32 = 0;
pub const AV_HWFRAME_TRANSFER_DIRECTION_TO: i32 = 1;

/// `AV_HWFRAME_MAP_READ`.
pub const AV_HWFRAME_MAP_READ: i32 = 1 << 0;
/// `AV_HWFRAME_MAP_WRITE`.
pub const AV_HWFRAME_MAP_WRITE: i32 = 1 << 1;
/// `AV_HWFRAME_MAP_OVERWRITE`.
pub const AV_HWFRAME_MAP_OVERWRITE: i32 = 1 << 2;
/// `AV_HWFRAME_MAP_DIRECT`.
pub const AV_HWFRAME_MAP_DIRECT: i32 = 1 << 3;
/// Mask of the mapping flags preserved by `av_hwframe_ctx_create_derived`.
const AV_HWFRAME_MAP_MASK: i32 =
    AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE | AV_HWFRAME_MAP_DIRECT;

/// `hw_type_names[]` (hwcontext.c): index == `enum AVHWDeviceType`.
/// Index 0 (`AV_HWDEVICE_TYPE_NONE`) is NULL upstream.
const HW_TYPE_NAMES: [Option<&str>; 15] = [
    None,                 // AV_HWDEVICE_TYPE_NONE
    Some("vdpau"),        // AV_HWDEVICE_TYPE_VDPAU
    Some("cuda"),         // AV_HWDEVICE_TYPE_CUDA
    Some("vaapi"),        // AV_HWDEVICE_TYPE_VAAPI
    Some("dxva2"),        // AV_HWDEVICE_TYPE_DXVA2
    Some("qsv"),          // AV_HWDEVICE_TYPE_QSV
    Some("videotoolbox"), // AV_HWDEVICE_TYPE_VIDEOTOOLBOX
    Some("d3d11va"),      // AV_HWDEVICE_TYPE_D3D11VA
    Some("drm"),          // AV_HWDEVICE_TYPE_DRM
    Some("opencl"),       // AV_HWDEVICE_TYPE_OPENCL
    Some("mediacodec"),   // AV_HWDEVICE_TYPE_MEDIACODEC
    Some("vulkan"),       // AV_HWDEVICE_TYPE_VULKAN
    Some("d3d12va"),      // AV_HWDEVICE_TYPE_D3D12VA
    Some("amf"),          // AV_HWDEVICE_TYPE_AMF
    Some("ohcodec"),      // AV_HWDEVICE_TYPE_OHCODEC
];

// ======================================================================
// hwcontext_internal.h — HWContextType
// ======================================================================

/// C `int (*device_create)(AVHWDeviceContext *ctx, const char *device, AVDictionary *opts, int flags)`.
pub type DeviceCreateFn = fn(&mut AVHWDeviceContext, Option<&str>, Option<&AVDictionary>, i32) -> i32;
/// C `int (*device_derive)(AVHWDeviceContext *dst_ctx, AVHWDeviceContext *src_ctx, AVDictionary *opts, int flags)`.
pub type DeviceDeriveFn =
    fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32;
/// C `int (*device_init)(AVHWDeviceContext *ctx)`.
pub type DeviceInitFn = fn(&mut AVHWDeviceContext) -> i32;
/// C `void (*device_uninit)(AVHWDeviceContext *ctx)`.
pub type DeviceUninitFn = fn(&mut AVHWDeviceContext);
/// C `int (*frames_get_constraints)(AVHWDeviceContext *ctx, const void *hwconfig, AVHWFramesConstraints *constraints)`.
pub type FramesGetConstraintsFn =
    fn(&mut AVHWDeviceContext, Option<&[u8]>, &mut AVHWFramesConstraints) -> i32;
/// C `int (*frames_init)(AVHWFramesContext *ctx)`.
pub type FramesInitFn = fn(&mut AVHWFramesContext) -> i32;
/// C `void (*frames_uninit)(AVHWFramesContext *ctx)`.
pub type FramesUninitFn = fn(&mut AVHWFramesContext);
/// C `int (*frames_get_buffer)(AVHWFramesContext *ctx, AVFrame *frame)`.
pub type FramesGetBufferFn = fn(&mut AVHWFramesContext, &mut AVFrame) -> i32;
/// C `AVBufferRef *(*transfer_buffer_alloc)(void *device_ref, size_t size)`.
///
/// The C `void *device_ref` is the device `AVBufferRef *`; modelled as a
/// typed `&AVBufferRef` (a `*mut c_void` could not be cast back without
/// `unsafe` in this crate).
pub type TransferBufferAllocFn = fn(&AVBufferRef, usize) -> Option<AVBufferRef>;
/// C `int (*transfer_get_formats)(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub type TransferGetFormatsFn = fn(&mut AVHWFramesContext, i32, &mut Option<Vec<i32>>) -> i32;
/// C `int (*transfer_data_to)(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub type TransferDataToFn = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32;
/// C `int (*transfer_data_from)(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub type TransferDataFromFn = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32;
/// C `int (*map_to)(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src, int flags)`.
pub type MapToFn = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32;
/// C `int (*map_from)(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src, int flags)`.
pub type MapFromFn = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32;
/// C `int (*frames_derive_to)(AVHWFramesContext *dst_ctx, AVHWFramesContext *src_ctx, int flags)`.
pub type FramesDeriveToFn = fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32;
/// C `int (*frames_derive_from)(AVHWFramesContext *dst_ctx, AVHWFramesContext *src_ctx, int flags)`.
pub type FramesDeriveFromFn = fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32;

/// `HWContextType` (hwcontext_internal.h), field-for-field.
///
/// `pix_fmts` is a Rust slice (the C array is `AV_PIX_FMT_NONE`-terminated;
/// readers stop at a terminator if present).
pub struct HWContextType {
    /// `enum AVHWDeviceType type`.
    pub type_: i32,
    /// `const char *name`.
    pub name: &'static str,
    /// `const enum AVPixelFormat *pix_fmts`.
    pub pix_fmts: &'static [i32],
    /// `size_t device_hwctx_size`.
    pub device_hwctx_size: usize,
    /// `size_t device_hwconfig_size`.
    pub device_hwconfig_size: usize,
    /// `size_t frames_hwctx_size`.
    pub frames_hwctx_size: usize,
    pub device_create: Option<DeviceCreateFn>,
    pub device_derive: Option<DeviceDeriveFn>,
    pub device_init: Option<DeviceInitFn>,
    pub device_uninit: Option<DeviceUninitFn>,
    pub frames_get_constraints: Option<FramesGetConstraintsFn>,
    pub frames_init: Option<FramesInitFn>,
    pub frames_uninit: Option<FramesUninitFn>,
    pub frames_get_buffer: Option<FramesGetBufferFn>,
    pub transfer_buffer_alloc: Option<TransferBufferAllocFn>,
    pub transfer_get_formats: Option<TransferGetFormatsFn>,
    pub transfer_data_to: Option<TransferDataToFn>,
    pub transfer_data_from: Option<TransferDataFromFn>,
    pub map_to: Option<MapToFn>,
    pub map_from: Option<MapFromFn>,
    pub frames_derive_to: Option<FramesDeriveToFn>,
    pub frames_derive_from: Option<FramesDeriveFromFn>,
}

/// `hw_table[]` (hwcontext.c).  Empty in a non-test build: no backend
/// (`CONFIG_CUDA`, `CONFIG_VAAPI`, ...) is compiled into this clean-room port.
#[cfg(not(test))]
static HW_TABLE: &[&HWContextType] = &[];
/// Test-only stub backend (see the `test_backend` module); never present in a
/// non-test build, so the delivered behaviour matches upstream's empty table.
#[cfg(test)]
static HW_TABLE: &[&HWContextType] =
    &[&test_backend::TEST_HW_CONTEXT_TYPE, &test_backend::TEST_DERIVE_HW_CONTEXT_TYPE];

// ======================================================================
// hwcontext.h — public structs (with the FFHW* trailing fields flattened in)
// ======================================================================

/// `AVHWDeviceContext` (hwcontext.h) plus the trailing members of the C
/// `FFHWDeviceContext` (`hw_type`, `source_device`) and a Rust-only unique
/// `id`.  See the module docs for the modeling rationale.
pub struct AVHWDeviceContext {
    /// AVOptions storage; C `const AVClass *av_class` is its class.
    pub opts: OptObject,
    /// C `enum AVHWDeviceType type` — set at allocation, never changed.
    pub type_: i32,
    /// C `void *hwctx` — format-specific device context, allocated zeroed
    /// with `device_hwctx_size` bytes (`None` when size 0).
    pub hwctx: Option<Vec<u8>>,
    /// C `void (*free)(struct AVHWDeviceContext *ctx)`.
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// C `void *user_opaque` — arbitrary user data for the `free` callback.
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
    /// C `FFHWDeviceContext.hw_type` (flattened).
    pub hw_type: &'static HWContextType,
    /// C `FFHWDeviceContext.source_device` (flattened): for a derived device,
    /// a reference to the original device context it was derived from.
    pub source_device: Option<AVBufferRef>,
    /// Rust-only unique id (the registry key / handle data).
    pub id: u64,
}

impl std::fmt::Debug for AVHWDeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWDeviceContext")
            .field("type", &self.type_)
            .field("hwctx_size", &self.hwctx.as_ref().map(Vec::len))
            .field("has_free", &self.free.is_some())
            .field("hw_type", &self.hw_type.name)
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl AVHWDeviceContext {
    /// C `ctx->av_class`.
    #[must_use]
    pub fn av_class(&self) -> &AVClass {
        self.opts.class()
    }
}

/// `AVHWFramesContext` (hwcontext.h) plus the trailing members of the C
/// `FFHWFramesContext` (flattened, see the module docs).
pub struct AVHWFramesContext {
    /// AVOptions storage; C `const AVClass *av_class` is its class.
    pub opts: OptObject,
    /// C `AVBufferRef *device_ref` — owned reference to the parent device.
    pub device_ref: Option<AVBufferRef>,
    /// C `AVHWDeviceContext *device_ctx` — modelled as the device's unique id
    /// (0 = NULL); use `device_ref` to reach the device.
    pub device_ctx: u64,
    /// C `void *hwctx` — format-specific frame context (`None` when
    /// `frames_hwctx_size == 0`).
    pub hwctx: Option<Vec<u8>>,
    /// C `void (*free)(struct AVHWFramesContext *ctx)`.
    pub free: Option<fn(&mut AVHWFramesContext)>,
    /// C `void *user_opaque`.
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
    /// C `AVBufferPool *pool`.
    pub pool: Option<AVBufferPool>,
    /// C `int initial_pool_size`.
    pub initial_pool_size: i32,
    /// C `enum AVPixelFormat format` — the HW surface format.
    pub format: i32,
    /// C `enum AVPixelFormat sw_format` — the software data layout.
    pub sw_format: i32,
    /// C `int width, height` — allocated dimensions.
    pub width: i32,
    pub height: i32,
    /// C `FFHWFramesContext.hw_type` (flattened).
    pub hw_type: &'static HWContextType,
    /// C `FFHWFramesContext.pool_internal` (flattened).
    pub pool_internal: Option<AVBufferPool>,
    /// Rust-only: `pool` was adopted from `pool_internal` (and is therefore
    /// owned by this context and uninit'd in `hwframe_ctx_free`).  Upstream
    /// tracks this by pointer aliasing (`pool == pool_internal`); the crate's
    /// `AVBufferPool` is not `Clone`, so adoption moves the pool and records
    /// the ownership here.
    pub pool_adopted: bool,
    /// C `FFHWFramesContext.transfer_pool` (flattened).
    pub transfer_pool: Option<AVBufferPool>,
    /// C `FFHWFramesContext.transfer_pool_size` (flattened).
    pub transfer_pool_size: usize,
    /// C `FFHWFramesContext.transfer_pool_lock` (flattened).
    pub transfer_pool_lock: Mutex<()>,
    /// C `FFHWFramesContext.source_frames` (flattened): for a derived
    /// context, a reference to the original frames context.
    pub source_frames: Option<AVBufferRef>,
    /// C `FFHWFramesContext.source_allocation_map_flags` (flattened).
    pub source_allocation_map_flags: i32,
    /// Rust-only unique id (the registry key / handle data).
    pub id: u64,
}

impl std::fmt::Debug for AVHWFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWFramesContext")
            .field("device_ctx", &self.device_ctx)
            .field("format", &self.format)
            .field("sw_format", &self.sw_format)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("hw_type", &self.hw_type.name)
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl AVHWFramesContext {
    /// C `ctx->av_class`.
    #[must_use]
    pub fn av_class(&self) -> &AVClass {
        self.opts.class()
    }
}

/// `AVHWFramesConstraints` (hwcontext.h).
///
/// `valid_hw_formats` / `valid_sw_formats` are Rust `Vec`s (the C arrays are
/// `AV_PIX_FMT_NONE`-terminated; the terminator is not stored).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AVHWFramesConstraints {
    /// C `enum AVPixelFormat *valid_hw_formats`.
    pub valid_hw_formats: Option<Vec<i32>>,
    /// C `enum AVPixelFormat *valid_sw_formats` (may be `None`).
    pub valid_sw_formats: Option<Vec<i32>>,
    pub min_width: i32,
    pub min_height: i32,
    pub max_width: i32,
    pub max_height: i32,
}

/// `HWMapDescriptor` (hwcontext_internal.h).
pub struct HWMapDescriptor {
    /// C `AVFrame *source` — a reference to the original source of the mapping.
    pub source: Option<AVFrame>,
    /// C `AVBufferRef *hw_frames_ctx` — the frames context the mapping was
    /// made in (may differ from `source->hw_frames_ctx`).
    pub hw_frames_ctx: Option<AVBufferRef>,
    /// C `void (*unmap)(AVHWFramesContext *ctx, HWMapDescriptor *hwmap)`.
    pub unmap: Option<fn(&mut AVHWFramesContext, &mut HWMapDescriptor)>,
    /// C `void *priv` — hardware-specific private data.
    pub r#priv: Option<Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for HWMapDescriptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HWMapDescriptor")
            .field("has_source", &self.source.is_some())
            .field("has_hw_frames_ctx", &self.hw_frames_ctx.is_some())
            .field("has_unmap", &self.unmap.is_some())
            .finish_non_exhaustive()
    }
}

// ======================================================================
// Registries & id handling
// ======================================================================

/// Monotonic id counter (starts at 1 so 0 can mean NULL).
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

fn encode_id(id: u64) -> Vec<u8> {
    id.to_le_bytes().to_vec()
}

fn decode_id(bytes: &[u8]) -> Option<u64> {
    if bytes.len() < 8 {
        return None;
    }
    let mut a = [0u8; 8];
    a.copy_from_slice(&bytes[..8]);
    Some(u64::from_le_bytes(a))
}

// The registry locks are held across backend callbacks (see "Locking" in the
// module docs), so a panicking callback would poison them; recovering the
// inner value keeps cleanup/drop paths from double-panicking into an abort.
// The HashMap itself stays consistent (insert/remove are single operations).
fn devices_map() -> MutexGuard<'static, HashMap<u64, AVHWDeviceContext>> {
    static REG: OnceLock<Mutex<HashMap<u64, AVHWDeviceContext>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn frames_map() -> MutexGuard<'static, HashMap<u64, AVHWFramesContext>> {
    static REG: OnceLock<Mutex<HashMap<u64, AVHWFramesContext>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn maps_map() -> MutexGuard<'static, HashMap<u64, HWMapDescriptor>> {
    static REG: OnceLock<Mutex<HashMap<u64, HWMapDescriptor>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// `av_mallocz(sizeof(*ctxi))` OOM model for the metadata allocation.
fn alloc_ok(size: usize) -> bool {
    crate::mem::av_max_alloc_get() >= size
}

// ======================================================================
// AVClass statics (log.c / opt.c)
// ======================================================================

/// `av_default_item_name` adapted to `AVClass.item_name`'s `String` return
/// (the C callback returns `const char *`).
fn default_item_name(obj: &OptObject) -> String {
    av_default_item_name(obj).to_string()
}

fn hwdevice_ctx_class() -> &'static Arc<AVClass> {
    static C: OnceLock<Arc<AVClass>> = OnceLock::new();
    C.get_or_init(|| {
        Arc::new(AVClass {
            class_name: "AVHWDeviceContext",
            // C: hwdevice_ctx_get_name (per-instance hw_type->name); not
            // reachable from OptObject, so fall back to the class name.
            item_name: None,
            option: Vec::new(),
            version: LIBAVUTIL_VERSION_INT,
            log_level_offset_offset: 0,
            parent_log_context_offset: 0,
            category: class_category::HWDEVICE,
            query_ranges: None,
            child_class_iterate: None,
            state_flags_offset: 0,
        })
    })
}

/// C `hwdevice_ctx_get_name()` (static, the `hwdevice_ctx_class` item_name):
/// the device type's name.
///
/// Not wired as `AVClass.item_name`: the crate's `OptObject` log context
/// cannot reach the per-instance `hw_type`, so `hwdevice_ctx_class` falls
/// back to `class_name` (documented limit).  Exposed for source fidelity and
/// for backends/tests that want the per-device name.
#[must_use]
pub fn hwdevice_ctx_get_name(ctx: &AVHWDeviceContext) -> &'static str {
    ctx.hw_type.name
}

fn hwframe_ctx_class() -> &'static Arc<AVClass> {
    static C: OnceLock<Arc<AVClass>> = OnceLock::new();
    C.get_or_init(|| {
        Arc::new(AVClass {
            class_name: "AVHWFramesContext",
            item_name: Some(default_item_name),
            option: Vec::new(),
            version: LIBAVUTIL_VERSION_INT,
            log_level_offset_offset: 0,
            parent_log_context_offset: 0,
            category: class_category::NA,
            query_ranges: None,
            child_class_iterate: None,
            state_flags_offset: 0,
        })
    })
}

/// `imgutils_class` (imgutils.c), used by the local `av_image_check_size2`.
fn imgutils_class() -> &'static Arc<AVClass> {
    static C: OnceLock<Arc<AVClass>> = OnceLock::new();
    C.get_or_init(|| {
        Arc::new(AVClass {
            class_name: "IMGUTILS",
            item_name: Some(default_item_name),
            option: Vec::new(),
            version: LIBAVUTIL_VERSION_INT,
            log_level_offset_offset: 0,
            parent_log_context_offset: 0,
            category: class_category::NA,
            query_ranges: None,
            child_class_iterate: None,
            state_flags_offset: 0,
        })
    })
}

// ======================================================================
// hwcontext.c — device type names
// ======================================================================

/// `av_hwdevice_find_type_by_name()`.
///
/// Upstream uses `strcmp` (case-sensitive) despite the header doc saying
/// "case-insensitive"; the implementation is ported literally.
pub fn av_hwdevice_find_type_by_name(name: &str) -> i32 {
    for (type_, entry) in HW_TYPE_NAMES.iter().enumerate() {
        if let Some(entry) = entry {
            if *entry == name {
                return type_ as i32;
            }
        }
    }
    AV_HWDEVICE_TYPE_NONE
}

/// `av_hwdevice_get_type_name()`.
pub fn av_hwdevice_get_type_name(type_: i32) -> Option<&'static str> {
    if type_ > AV_HWDEVICE_TYPE_NONE && type_ < HW_TYPE_NAMES.len() as i32 {
        HW_TYPE_NAMES[type_ as usize]
    } else {
        None
    }
}

/// `av_hwdevice_iterate_types()`.
pub fn av_hwdevice_iterate_types(prev: i32) -> i32 {
    let mut next = 0;
    let mut set = false;
    for hw_type in HW_TABLE {
        if prev != AV_HWDEVICE_TYPE_NONE && hw_type.type_ <= prev {
            continue;
        }
        if !set || hw_type.type_ < next {
            next = hw_type.type_;
            set = true;
        }
    }
    if set {
        next
    } else {
        AV_HWDEVICE_TYPE_NONE
    }
}

// ======================================================================
// hwcontext.c — device context lifecycle
// ======================================================================

/// C `hwdevice_ctx_free()` (the `AVBufferRef` release callback).
fn hwdevice_ctx_free(_opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    let Some(id) = decode_id(&data) else {
        return;
    };
    // Remove first so the registry lock is not held across the callbacks
    // (which may drop other references).
    let mut ctx = devices_map().remove(&id);
    if let Some(ctx) = ctx.as_mut() {
        // uninit might still want access the hw context and the user
        // free() callback might destroy it, so uninit has to be called first
        if let Some(device_uninit) = ctx.hw_type.device_uninit {
            device_uninit(ctx);
        }
        if let Some(free) = ctx.free {
            free(ctx);
        }
        // av_buffer_unref(&ctxi->source_device); av_freep(&ctx->hwctx);
        // av_freep(&ctx);  — handled by dropping the entry.
    }
    drop(ctx);
}

/// `av_hwdevice_ctx_alloc()`.
pub fn av_hwdevice_ctx_alloc(type_: i32) -> Option<AVBufferRef> {
    let hw_type = HW_TABLE.iter().find(|t| t.type_ == type_)?;
    if !alloc_ok(core::mem::size_of::<AVHWDeviceContext>()) {
        return None;
    }
    let id = next_id();
    let mut ctx = AVHWDeviceContext {
        opts: OptObject::fake(Arc::clone(hwdevice_ctx_class())),
        type_,
        hwctx: None,
        free: None,
        user_opaque: None,
        hw_type,
        source_device: None,
        id,
    };

    if hw_type.device_hwctx_size != 0 {
        ctx.hwctx = Some(av_mallocz(hw_type.device_hwctx_size)?);
    }

    // The registry owns the context; the AVBufferRef is a handle carrying the
    // id (C owns the struct through the buffer's data allocation).
    devices_map().insert(id, ctx);
    let buf = av_buffer_create(
        encode_id(id),
        Some(hwdevice_ctx_free),
        None,
        AV_BUFFER_FLAG_READONLY,
    );
    if buf.is_none() {
        devices_map().remove(&id);
    }
    buf
}

/// `av_hwdevice_ctx_init()`.
pub fn av_hwdevice_ctx_init(r#ref: &AVBufferRef) -> i32 {
    let Some(id) = decode_id(r#ref.data()) else {
        return EINVAL;
    };
    let mut ret = 0;
    if let Some(ctx) = devices_map().get_mut(&id) {
        if let Some(device_init) = ctx.hw_type.device_init {
            ret = device_init(ctx);
        }
    } else {
        return EINVAL;
    }
    ret
}

/// `av_hwdevice_hwconfig_alloc()`.
pub fn av_hwdevice_hwconfig_alloc(r#ref: &AVBufferRef) -> Option<Vec<u8>> {
    let id = decode_id(r#ref.data())?;
    let (hw_type, size) = {
        let map = devices_map();
        let ctx = map.get(&id)?;
        (ctx.hw_type, ctx.hw_type.device_hwconfig_size)
    };
    let _ = hw_type;
    if size == 0 {
        return None;
    }
    av_mallocz(size)
}

/// `av_hwdevice_get_hwframe_constraints()`.
pub fn av_hwdevice_get_hwframe_constraints(
    r#ref: &AVBufferRef,
    hwconfig: Option<&[u8]>,
) -> Option<AVHWFramesConstraints> {
    let id = decode_id(r#ref.data())?;
    let mut map = devices_map();
    let ctx = map.get_mut(&id)?;
    let frames_get_constraints = ctx.hw_type.frames_get_constraints?;

    let mut constraints = AVHWFramesConstraints {
        min_width: 0,
        min_height: 0,
        max_width: INT_MAX,
        max_height: INT_MAX,
        valid_hw_formats: None,
        valid_sw_formats: None,
    };
    if frames_get_constraints(ctx, hwconfig, &mut constraints) >= 0 {
        Some(constraints)
    } else {
        None
    }
}

/// `av_hwframe_constraints_free()`.
pub fn av_hwframe_constraints_free(constraints: &mut Option<AVHWFramesConstraints>) {
    // C: av_freep(&(*constraints)->valid_hw_formats);
    //    av_freep(&(*constraints)->valid_sw_formats); av_freep(constraints);
    // Dropping the Vecs / Option does the equivalent.
    *constraints = None;
}

/// `av_hwdevice_ctx_create()`.
pub fn av_hwdevice_ctx_create(
    pdevice_ref: &mut Option<AVBufferRef>,
    type_: i32,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    let mut device_ref = av_hwdevice_ctx_alloc(type_);
    if device_ref.is_none() {
        *pdevice_ref = None;
        return ENOMEM;
    }

    let id = match device_ref.as_ref().and_then(|r| decode_id(r.data())) {
        Some(id) => id,
        None => {
            *pdevice_ref = None;
            return EINVAL;
        }
    };

    // if (!device_ctx->hw_type->device_create) { ret = AVERROR(ENOSYS); goto fail; }
    let mut ret = {
        let mut map = devices_map();
        let Some(ctx) = map.get_mut(&id) else {
            *pdevice_ref = None;
            return EINVAL;
        };
        let Some(device_create) = ctx.hw_type.device_create else {
            *pdevice_ref = None;
            return ENOSYS;
        };
        device_create(ctx, device, opts, flags)
    };
    if ret < 0 {
        *pdevice_ref = None;
        return ret;
    }

    ret = av_hwdevice_ctx_init(device_ref.as_ref().expect("allocated above"));
    if ret < 0 {
        *pdevice_ref = None;
        return ret;
    }

    *pdevice_ref = device_ref.take();
    0
}

/// `av_hwdevice_ctx_create_derived_opts()`.
pub fn av_hwdevice_ctx_create_derived_opts(
    dst_ref_ptr: &mut Option<AVBufferRef>,
    type_: i32,
    src_ref: &AVBufferRef,
    options: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    // tmp_ref = src_ref; while (tmp_ref) { ... if type matches, ref it ... }
    let mut tmp_ref = Some(src_ref.clone());
    while let Some(tmp) = tmp_ref {
        let Some(tmp_id) = decode_id(tmp.data()) else {
            break;
        };
        let (tmp_type, tmp_source) = {
            let map = devices_map();
            let Some(ctx) = map.get(&tmp_id) else {
                break;
            };
            (ctx.type_, ctx.source_device.clone())
        };
        if tmp_type == type_ {
            let dst_ref = av_buffer_ref(&tmp);
            if dst_ref.is_none() {
                *dst_ref_ptr = None;
                return ENOMEM;
            }
            *dst_ref_ptr = dst_ref;
            return 0;
        }
        tmp_ref = tmp_source;
    }

    let mut dst_ref = av_hwdevice_ctx_alloc(type_);
    if dst_ref.is_none() {
        *dst_ref_ptr = None;
        return ENOMEM;
    }
    let dst_id = match dst_ref.as_ref().and_then(|r| decode_id(r.data())) {
        Some(id) => id,
        None => {
            *dst_ref_ptr = None;
            return EINVAL;
        }
    };

    // Try to derive from each ancestor in turn.
    let mut tmp_ref = Some(src_ref.clone());
    while let Some(tmp) = tmp_ref {
        let Some(tmp_id) = decode_id(tmp.data()) else {
            break;
        };
        let tmp_source = {
            let map = devices_map();
            match map.get(&tmp_id) {
                Some(ctx) => ctx.source_device.clone(),
                None => break,
            }
        };
        // C: if (dst_ctx->hw_type->device_derive) { ... }  — the derive
        // callback belongs to the *destination* type.
        let derive_fn = devices_map()
            .get(&dst_id)
            .and_then(|c| c.hw_type.device_derive);
        let Some(device_derive) = derive_fn else {
            tmp_ref = tmp_source;
            continue;
        };

        // device_derive(&mut dst, &mut src, opts, flags): take dst out of the
        // registry so both entries can be borrowed from the same map.
        let mut dst_ctx = devices_map().remove(&dst_id);
        let ret = {
            let mut map = devices_map();
            match (dst_ctx.as_mut(), map.get_mut(&tmp_id)) {
                (Some(dst_ctx), Some(src_ctx)) => device_derive(dst_ctx, src_ctx, options, flags),
                _ => EINVAL,
            }
        };
        if let Some(dst_ctx) = dst_ctx {
            devices_map().insert(dst_id, dst_ctx);
        }

        if ret == 0 {
            let source_device = av_buffer_ref(src_ref);
            if source_device.is_none() {
                *dst_ref_ptr = None;
                return ENOMEM;
            }
            {
                let mut map = devices_map();
                if let Some(ctx) = map.get_mut(&dst_id) {
                    ctx.source_device = source_device;
                }
            }
            let ret = av_hwdevice_ctx_init(dst_ref.as_ref().expect("allocated above"));
            if ret < 0 {
                *dst_ref_ptr = None;
                return ret;
            }
            *dst_ref_ptr = dst_ref.take();
            return 0;
        }
        if ret != ENOSYS {
            *dst_ref_ptr = None;
            return ret;
        }
        tmp_ref = tmp_source;
    }

    *dst_ref_ptr = None;
    ENOSYS
}

/// `av_hwdevice_ctx_create_derived()`.
pub fn av_hwdevice_ctx_create_derived(
    dst_ref_ptr: &mut Option<AVBufferRef>,
    type_: i32,
    src_ref: &AVBufferRef,
    flags: i32,
) -> i32 {
    av_hwdevice_ctx_create_derived_opts(dst_ref_ptr, type_, src_ref, None, flags)
}

// ======================================================================
// hwcontext.c — frames context lifecycle
// ======================================================================

/// C `hwframe_ctx_free()` (the `AVBufferRef` release callback).
fn hwframe_ctx_free(_opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    let Some(id) = decode_id(&data) else {
        return;
    };
    let mut ctx = frames_map().remove(&id);
    if let Some(ctx) = ctx.as_mut() {
        // if (ctxi->pool_internal) av_buffer_pool_uninit(&ctxi->pool_internal);
        // (an adopted pool lives in `pool` now; a user-provided pool is not
        // owned and must not be uninit'd here.)
        if ctx.pool_internal.is_some() {
            av_buffer_pool_uninit(&mut ctx.pool_internal);
        }
        if ctx.pool_adopted {
            av_buffer_pool_uninit(&mut ctx.pool);
        }
        av_buffer_pool_uninit(&mut ctx.transfer_pool);
        // ff_mutex_destroy(&ctxi->transfer_pool_lock)
        ctx.transfer_pool_lock = Mutex::new(());
        if let Some(frames_uninit) = ctx.hw_type.frames_uninit {
            frames_uninit(ctx);
        }
        if let Some(free) = ctx.free {
            free(ctx);
        }
        // av_buffer_unref(&ctxi->source_frames);
        // av_buffer_unref(&ctx->device_ref);
        // av_freep(&ctx->hwctx); av_freep(&ctx);
        // — handled by dropping the entry.
    }
    drop(ctx);
}

/// `av_hwframe_ctx_alloc()`.
pub fn av_hwframe_ctx_alloc(device_ref_in: &AVBufferRef) -> Option<AVBufferRef> {
    let device_id = decode_id(device_ref_in.data())?;
    let (hw_type, device_ctx_id) = {
        let map = devices_map();
        let device_ctx = map.get(&device_id)?;
        (device_ctx.hw_type, device_ctx.id)
    };
    if !alloc_ok(core::mem::size_of::<AVHWFramesContext>()) {
        return None;
    }
    let id = next_id();
    let mut ctx = AVHWFramesContext {
        opts: OptObject::fake(Arc::clone(hwframe_ctx_class())),
        device_ref: None,
        device_ctx: device_ctx_id,
        hwctx: None,
        free: None,
        user_opaque: None,
        pool: None,
        initial_pool_size: 0,
        format: AV_PIX_FMT_NONE,
        sw_format: AV_PIX_FMT_NONE,
        width: 0,
        height: 0,
        hw_type,
        pool_internal: None,
        pool_adopted: false,
        transfer_pool: None,
        transfer_pool_size: 0,
        transfer_pool_lock: Mutex::new(()),
        source_frames: None,
        source_allocation_map_flags: 0,
        id,
    };

    if hw_type.frames_hwctx_size != 0 {
        ctx.hwctx = Some(av_mallocz(hw_type.frames_hwctx_size)?);
    }

    ctx.device_ref = Some(av_buffer_ref(device_ref_in)?);

    // The registry owns the context; the AVBufferRef is a handle carrying the
    // id (C owns the struct through the buffer's data allocation).
    frames_map().insert(id, ctx);
    let buf = av_buffer_create(
        encode_id(id),
        Some(hwframe_ctx_free),
        None,
        AV_BUFFER_FLAG_READONLY,
    );
    if buf.is_none() {
        frames_map().remove(&id);
    }
    buf
}

/// C `hwframe_pool_prealloc()` (static).
fn hwframe_pool_prealloc(r#ref: &AVBufferRef) -> i32 {
    let id = match decode_id(r#ref.data()) {
        Some(id) => id,
        None => return EINVAL,
    };
    let initial_pool_size = {
        let map = frames_map();
        match map.get(&id) {
            Some(ctx) => ctx.initial_pool_size,
            None => return EINVAL,
        }
    };
    if initial_pool_size <= 0 {
        return 0;
    }
    let n = initial_pool_size as usize;
    // C: frames = av_calloc(ctx->initial_pool_size, sizeof(*frames));
    if av_calloc(n, core::mem::size_of::<Option<AVFrame>>()).is_none() {
        return ENOMEM;
    }
    let mut frames: Vec<Option<AVFrame>> = Vec::with_capacity(n);
    frames.resize_with(n, || None);

    let mut ret = 0;
    'outer: for i in 0..n {
        // C: frames[i] = av_frame_alloc(); if (!frames[i]) goto fail;
        // av_frame_alloc() is infallible in this crate.
        let mut frame = av_frame_alloc();
        ret = av_hwframe_get_buffer(r#ref, &mut frame, 0);
        frames[i] = Some(frame);
        if ret < 0 {
            break 'outer;
        }
    }

    for frame in frames.iter_mut() {
        av_frame_free(frame);
    }
    ret
}

/// `av_hwframe_ctx_init()`.
pub fn av_hwframe_ctx_init(r#ref: &AVBufferRef) -> i32 {
    let id = match decode_id(r#ref.data()) {
        Some(id) => id,
        None => return EINVAL,
    };
    let initial_pool_size;
    {
        let mut map = frames_map();
        let Some(ctx) = map.get_mut(&id) else {
            return EINVAL;
        };
        // A derived frame context is already initialised.
        if ctx.source_frames.is_some() {
            return 0;
        }

        // validate the pixel format
        let mut supported = false;
        for &pix_fmt in ctx
            .hw_type
            .pix_fmts
            .iter()
            .take_while(|&&f| f != AV_PIX_FMT_NONE)
        {
            if pix_fmt == ctx.format {
                supported = true;
                break;
            }
        }
        if !supported {
            let pix_name = av_pix_fmt_name(ctx.format).unwrap_or("(null)");
            av_log(
                Some(&ctx.opts),
                AV_LOG_ERROR,
                &format!(
                    "The hardware pixel format '{pix_name}' is not supported by the device type '{}'\n",
                    ctx.hw_type.name
                ),
            );
            return ENOSYS;
        }

        // validate the dimensions
        let ret = av_image_check_size(ctx.width as u32, ctx.height as u32, Some(&ctx.opts));
        if ret < 0 {
            return ret;
        }

        // format-specific init
        if let Some(frames_init) = ctx.hw_type.frames_init {
            let ret = frames_init(ctx);
            if ret < 0 {
                return ret;
            }
        }

        // if (ctxi->pool_internal && !ctx->pool) ctx->pool = ctxi->pool_internal;
        // (C aliases the pointer; AVBufferPool is not Clone, so move it and
        // record the ownership in pool_adopted.)
        if ctx.pool_internal.is_some() && ctx.pool.is_none() {
            ctx.pool = ctx.pool_internal.take();
            ctx.pool_adopted = true;
        }
        initial_pool_size = ctx.initial_pool_size;
    }

    // preallocate the frames in the pool, if requested (lock dropped first:
    // av_hwframe_get_buffer re-enters the registry)
    if initial_pool_size > 0 {
        let ret = hwframe_pool_prealloc(r#ref);
        if ret < 0 {
            return ret;
        }
    }
    0
}

/// `av_hwframe_transfer_get_formats()`.
pub fn av_hwframe_transfer_get_formats(
    hwframe_ref: &AVBufferRef,
    dir: i32,
    formats: &mut Option<Vec<i32>>,
    flags: i32,
) -> i32 {
    let _ = flags;
    let id = match decode_id(hwframe_ref.data()) {
        Some(id) => id,
        None => return EINVAL,
    };
    let mut map = frames_map();
    let Some(ctx) = map.get_mut(&id) else {
        return EINVAL;
    };
    let Some(transfer_get_formats) = ctx.hw_type.transfer_get_formats else {
        return ENOSYS;
    };
    transfer_get_formats(ctx, dir, formats)
}

// ------------------------------------------------------------------ transfer pool

/// Opaque of the transfer `AVBufferPool` (C: the `device_ref` `AVBufferRef *`
/// plus the backend allocator, which the C pool calls as
/// `transfer_buffer_alloc(device_ref, size)`).
struct TransferPoolOpaque {
    device_ref: AVBufferRef,
    backend: TransferBufferAllocFn,
}

/// C `transfer_pool_free()` (static): the pool release callback.
fn transfer_pool_free(_opaque: Option<&mut (dyn Any + Send + Sync)>) {
    // C: AVBufferRef *device_ref = opaque; av_buffer_unref(&device_ref);
    // The opaque Box (and thus the AVBufferRef) is dropped by the pool right
    // after this callback returns, which releases the reference.
}

/// `av_buffer_pool_init2` allocator adapter: recover the typed
/// [`TransferPoolOpaque`] and call the backend.
fn transfer_pool_alloc2(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let p = opaque.downcast_mut::<TransferPoolOpaque>()?;
    (p.backend)(&p.device_ref, size)
}

/// C `transfer_buffer_alloc()` (static).
fn transfer_buffer_alloc(ctxi: &mut AVHWFramesContext, size: usize) -> Option<AVBufferRef> {
    let mut buf = None;
    {
        let _guard = ctxi
            .transfer_pool_lock
            .lock()
            .expect("transfer pool lock");
        if ctxi.transfer_pool_size != size {
            // buffers of the hardware context type need the device to be freed
            let device_ref = if ctxi.hw_type.transfer_buffer_alloc.is_some() {
                ctxi.device_ref.as_ref().and_then(av_buffer_ref)
            } else {
                None
            };

            av_buffer_pool_uninit(&mut ctxi.transfer_pool);
            ctxi.transfer_pool = if let Some(device_ref) = device_ref {
                let backend = ctxi
                    .hw_type
                    .transfer_buffer_alloc
                    .expect("checked above");
                av_buffer_pool_init2(
                    size,
                    Some(Box::new(TransferPoolOpaque { device_ref, backend })),
                    transfer_pool_alloc2,
                    Some(transfer_pool_free),
                )
            } else {
                av_buffer_pool_init(size, None)
            };
            ctxi.transfer_pool_size = if ctxi.transfer_pool.is_some() {
                size
            } else {
                0
            };
            // C: if (!ctxi->transfer_pool) av_buffer_unref(&device_ref);
            // device_ref was moved into the pool opaque on success; on
            // failure it is dropped here.
        }
        if let Some(pool) = &ctxi.transfer_pool {
            buf = av_buffer_pool_get(pool);
        }
    }
    buf.or_else(|| av_buffer_alloc(size))
}

/// `av_hwframe_get_transfer_buffer()`.
pub fn av_hwframe_get_transfer_buffer(hwframe_ctx: &AVBufferRef, frame: &mut AVFrame) -> i32 {
    let id = match decode_id(hwframe_ctx.data()) {
        Some(id) => id,
        None => return EINVAL,
    };
    let mut map = frames_map();
    let Some(ctx) = map.get_mut(&id) else {
        return EINVAL;
    };
    ff_frame_get_video_buffer_pool(frame, 0, ctx)
}

// ------------------------------------------------------------------ transfer data

/// C `transfer_data_alloc()` (static).
fn transfer_data_alloc(dst: &mut AVFrame, src: &AVFrame, flags: i32) -> i32 {
    let Some(src_ctx_buf) = &src.hw_frames_ctx else {
        return EINVAL;
    };
    let Some(id) = decode_id(src_ctx_buf.as_slice()) else {
        return EINVAL;
    };
    // Read the fields we need, then drop the lock: the steps below call back
    // into public functions (which re-enter the registry).
    let (width, height, transfer_get_formats) = {
        let map = frames_map();
        let Some(ctx) = map.get(&id) else {
            return EINVAL;
        };
        (ctx.width, ctx.height, ctx.hw_type.transfer_get_formats)
    };

    let mut frame_tmp = av_frame_alloc();
    let mut ret;

    // if the format is set, use that; otherwise pick the first supported one
    if dst.format >= 0 {
        frame_tmp.format = dst.format;
    } else {
        let mut formats: Option<Vec<i32>> = None;
        {
            let mut map = frames_map();
            let Some(ctx) = map.get_mut(&id) else {
                av_frame_free(&mut Some(frame_tmp));
                return EINVAL;
            };
            ret = match transfer_get_formats {
                Some(f) => f(ctx, AV_HWFRAME_TRANSFER_DIRECTION_FROM, &mut formats),
                None => ENOSYS,
            };
        }
        if ret < 0 {
            av_frame_free(&mut Some(frame_tmp));
            return ret;
        }
        let Some(formats) = formats else {
            av_frame_free(&mut Some(frame_tmp));
            return ENOSYS;
        };
        let Some(&first) = formats.first() else {
            av_frame_free(&mut Some(frame_tmp));
            return EINVAL;
        };
        frame_tmp.format = first;
    }
    frame_tmp.width = width;
    frame_tmp.height = height;

    // ret = av_hwframe_get_transfer_buffer(src->hw_frames_ctx, frame_tmp);
    ret = av_hwframe_get_transfer_buffer_id(id, &mut frame_tmp);
    if ret < 0 {
        av_frame_free(&mut Some(frame_tmp));
        return ret;
    }

    // ret = av_hwframe_transfer_data(frame_tmp, src, flags);
    ret = av_hwframe_transfer_data(&mut frame_tmp, src, flags);
    if ret < 0 {
        av_frame_free(&mut Some(frame_tmp));
        return ret;
    }

    frame_tmp.width = src.width;
    frame_tmp.height = src.height;

    av_frame_move_ref(dst, &mut frame_tmp);
    av_frame_free(&mut Some(frame_tmp));
    0
}

/// `av_hwframe_get_transfer_buffer()` by registry id (internal, so
/// `transfer_data_alloc` can call it without holding the lock).
fn av_hwframe_get_transfer_buffer_id(id: u64, frame: &mut AVFrame) -> i32 {
    let mut map = frames_map();
    let Some(ctx) = map.get_mut(&id) else {
        return EINVAL;
    };
    ff_frame_get_video_buffer_pool(frame, 0, ctx)
}

/// `av_hwframe_transfer_data()`.
pub fn av_hwframe_transfer_data(dst: &mut AVFrame, src: &AVFrame, flags: i32) -> i32 {
    if dst.buf[0].is_none() {
        return transfer_data_alloc(dst, src, flags);
    }

    // Hardware -> Hardware Transfer.
    if let (Some(src_ctx_buf), Some(dst_ctx_buf)) = (&src.hw_frames_ctx, &dst.hw_frames_ctx) {
        let src_id = match decode_id(src_ctx_buf.as_slice()) {
            Some(id) => id,
            None => return EINVAL,
        };
        let dst_id = match decode_id(dst_ctx_buf.as_slice()) {
            Some(id) => id,
            None => return EINVAL,
        };
        let mut map = frames_map();
        let (src_derived, dst_derived) = match (map.get(&src_id), map.get(&dst_id)) {
            (Some(s), Some(d)) => (s.source_frames.is_some(), d.source_frames.is_some()),
            _ => return EINVAL,
        };
        if src_derived {
            av_log(
                None,
                AV_LOG_ERROR,
                "A device with a derived frame context cannot be used as the source of a HW -> HW transfer.\n",
            );
            return ENOSYS;
        }
        if dst_derived {
            av_log(
                None,
                AV_LOG_ERROR,
                "A device with a derived frame context cannot be used as the destination of a HW -> HW transfer.\n",
            );
            return ENOSYS;
        }
        let mut ret = ENOSYS;
        {
            let src_ctx = map.get_mut(&src_id).expect("checked");
            if let Some(transfer_data_from) = src_ctx.hw_type.transfer_data_from {
                ret = transfer_data_from(src_ctx, dst, src);
            }
        }
        if ret == ENOSYS {
            let dst_ctx = map.get_mut(&dst_id).expect("checked");
            if let Some(transfer_data_to) = dst_ctx.hw_type.transfer_data_to {
                ret = transfer_data_to(dst_ctx, dst, src);
            }
        }
        if ret < 0 {
            return ret;
        }
    } else if let Some(src_ctx_buf) = &src.hw_frames_ctx {
        let src_id = match decode_id(src_ctx_buf.as_slice()) {
            Some(id) => id,
            None => return EINVAL,
        };
        let mut map = frames_map();
        let Some(src_ctx) = map.get_mut(&src_id) else {
            return EINVAL;
        };
        let Some(transfer_data_from) = src_ctx.hw_type.transfer_data_from else {
            return ENOSYS;
        };
        let ret = transfer_data_from(src_ctx, dst, src);
        if ret < 0 {
            return ret;
        }
    } else if let Some(dst_ctx_buf) = &dst.hw_frames_ctx {
        let dst_id = match decode_id(dst_ctx_buf.as_slice()) {
            Some(id) => id,
            None => return EINVAL,
        };
        let mut map = frames_map();
        let Some(dst_ctx) = map.get_mut(&dst_id) else {
            return EINVAL;
        };
        let Some(transfer_data_to) = dst_ctx.hw_type.transfer_data_to else {
            return ENOSYS;
        };
        let ret = transfer_data_to(dst_ctx, dst, src);
        if ret < 0 {
            return ret;
        }
    } else {
        return ENOSYS;
    }
    0
}

/// `av_hwframe_get_buffer()`.
pub fn av_hwframe_get_buffer(hwframe_ref: &AVBufferRef, frame: &mut AVFrame, flags: i32) -> i32 {
    let id = match decode_id(hwframe_ref.data()) {
        Some(id) => id,
        None => return EINVAL,
    };

    // Derived frame context: allocate in the source and map immediately.
    // Snapshot what is needed and drop the lock before the recursive calls.
    let derived = {
        let map = frames_map();
        match map.get(&id) {
            Some(ctx) => ctx
                .source_frames
                .as_ref()
                .map(|s| (s.clone(), ctx.source_allocation_map_flags, ctx.format, ctx.id)),
            None => return EINVAL,
        }
    };
    if let Some((source_frames, source_allocation_map_flags, format, ctx_id)) = derived {
        frame.format = format;
        frame.hw_frames_ctx = Some(FrameBuffer::from_bytes(&encode_id(ctx_id)));

        let mut src_frame = av_frame_alloc();
        let mut ret = av_hwframe_get_buffer(&source_frames, &mut src_frame, 0);
        if ret < 0 {
            av_frame_free(&mut Some(src_frame));
            return ret;
        }

        ret = av_hwframe_map(frame, &src_frame, source_allocation_map_flags);
        if ret != 0 {
            // C logs with the frames context; the registry lock is not held
            // here (the recursive calls above re-enter it).
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Failed to map frame into derived frame context: {ret}.\n"),
            );
            av_frame_free(&mut Some(src_frame));
            return ret;
        }

        // Free the source frame immediately - the mapped frame still
        // contains a reference to it.
        av_frame_free(&mut Some(src_frame));
        return 0;
    }

    let mut map = frames_map();
    let Some(ctx) = map.get_mut(&id) else {
        return EINVAL;
    };
    let Some(frames_get_buffer) = ctx.hw_type.frames_get_buffer else {
        return ENOSYS;
    };
    if ctx.pool.is_none() {
        return EINVAL;
    }

    frame.hw_frames_ctx = Some(FrameBuffer::from_bytes(&encode_id(ctx.id)));
    let ret = frames_get_buffer(ctx, frame);
    if ret < 0 {
        frame.hw_frames_ctx = None;
        return ret;
    }

    // frame->extended_data = frame->data;  — no-op in the crate's AVFrame model.
    let _ = flags;
    0
}

// ======================================================================
// hwcontext.c — mapping
// ======================================================================

/// C `ff_hwframe_unmap()` (static).  Not invoked automatically (see module
/// docs); exposed for backends/tests that drive the unmap explicitly.
pub fn ff_hwframe_unmap(ctx: &mut AVHWFramesContext, hwmap: &mut HWMapDescriptor) {
    if let Some(unmap) = hwmap.unmap {
        unmap(ctx, hwmap);
    }
    av_frame_free(&mut hwmap.source);
    av_buffer_unref(&mut hwmap.hw_frames_ctx);
}

/// `ff_hwframe_map_create()`.
pub fn ff_hwframe_map_create(
    hwframe_ref: &AVBufferRef,
    dst: &mut AVFrame,
    src: &AVFrame,
    unmap: Option<fn(&mut AVHWFramesContext, &mut HWMapDescriptor)>,
    r#priv: Option<Box<dyn Any + Send + Sync>>,
) -> i32 {
    let _ctx_id = decode_id(hwframe_ref.data());
    if !alloc_ok(core::mem::size_of::<HWMapDescriptor>()) {
        return ENOMEM;
    }
    let id = next_id();
    let mut hwmap = HWMapDescriptor {
        source: None,
        hw_frames_ctx: None,
        unmap,
        r#priv,
    };
    let mut source = av_frame_alloc();
    let ret = av_frame_ref(&mut source, src);
    if ret < 0 {
        av_frame_free(&mut Some(source));
        return ret;
    }
    hwmap.source = Some(source);

    hwmap.hw_frames_ctx = av_buffer_ref(hwframe_ref);
    if hwmap.hw_frames_ctx.is_none() {
        av_frame_free(&mut hwmap.source);
        return ENOMEM;
    };

    // dst->buf[0] = av_buffer_create((uint8_t*)hwmap, sizeof(*hwmap),
    //                                &ff_hwframe_unmap, ctx, 0);
    maps_map().insert(id, hwmap);
    dst.buf[0] = Some(FrameBuffer::from_bytes(&encode_id(id)));
    0
}

/// `av_hwframe_map()`.
pub fn av_hwframe_map(dst: &mut AVFrame, src: &AVFrame, flags: i32) -> i32 {
    let orig_dst_frames = dst.hw_frames_ctx.clone();
    let orig_dst_fmt = dst.format;

    if let (Some(src_ctx_buf), Some(dst_ctx_buf)) = (&src.hw_frames_ctx, &dst.hw_frames_ctx) {
        let src_id = match decode_id(src_ctx_buf.as_slice()) {
            Some(id) => id,
            None => return EINVAL,
        };
        let dst_id = match decode_id(dst_ctx_buf.as_slice()) {
            Some(id) => id,
            None => return EINVAL,
        };
        // unmap operation?
        let is_unmap = {
            let map = frames_map();
            match (map.get(&src_id), map.get(&dst_id)) {
                (Some(src_frames), Some(dst_frames)) => {
                    let direct = src_id == dst_id
                        && src.format == dst_frames.sw_format
                        && dst.format == dst_frames.format;
                    let indirect = match (&src_frames.source_frames, src_frames.source_frames.as_ref().and_then(|r| decode_id(r.data()))) {
                        (Some(_), Some(src_source_id)) => src_source_id == dst_id,
                        _ => false,
                    };
                    direct || indirect
                }
                _ => return EINVAL,
            }
        };
        if is_unmap {
            if src.buf[0].is_none() {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    "Invalid mapping found when attempting unmap.\n",
                );
                return EINVAL;
            }
            let map_id = match src.buf[0].as_ref().and_then(|b| decode_id(b.as_slice())) {
                Some(id) => id,
                None => return EINVAL,
            };
            let source = {
                let mut mmap = maps_map();
                match mmap.get_mut(&map_id) {
                    Some(hwmap) => hwmap.source.clone(),
                    None => return EINVAL,
                }
            };
            let Some(source) = source else {
                return EINVAL;
            };
            return av_frame_replace(dst, &source);
        }
    }

    if let Some(src_ctx_buf) = &src.hw_frames_ctx {
        let src_id = match decode_id(src_ctx_buf.as_slice()) {
            Some(id) => id,
            None => return EINVAL,
        };
        let mut map = frames_map();
        let Some(src_ctx) = map.get_mut(&src_id) else {
            return EINVAL;
        };
        let map_from = src_ctx.hw_type.map_from;
        if src_ctx.format == src.format {
            if let Some(map_from) = map_from {
                let ret = map_from(src_ctx, dst, src, flags);
                if ret >= 0 {
                    return ret;
                } else if ret != ENOSYS {
                    return av_hwframe_map_fail(dst, orig_dst_frames, orig_dst_fmt, ret);
                }
            }
        }
    }

    if let Some(dst_ctx_buf) = &dst.hw_frames_ctx {
        let dst_id = match decode_id(dst_ctx_buf.as_slice()) {
            Some(id) => id,
            None => return EINVAL,
        };
        let mut map = frames_map();
        let Some(dst_ctx) = map.get_mut(&dst_id) else {
            return EINVAL;
        };
        let map_to = dst_ctx.hw_type.map_to;
        if dst_ctx.format == dst.format {
            if let Some(map_to) = map_to {
                let ret = map_to(dst_ctx, dst, src, flags);
                if ret >= 0 {
                    return ret;
                } else if ret != ENOSYS {
                    return av_hwframe_map_fail(dst, orig_dst_frames, orig_dst_fmt, ret);
                }
            }
        }
    }

    ENOSYS
}

/// The `fail:` tail of `av_hwframe_map()` (static in C).
fn av_hwframe_map_fail(
    dst: &mut AVFrame,
    orig_dst_frames: Option<FrameBuffer>,
    orig_dst_fmt: i32,
    ret: i32,
) -> i32 {
    // if the caller provided dst frames context, it should be preserved
    // by this function (C compares the AVBufferRef pointers; the crate's
    // frame::AVBuffer has no PartialEq, so compare the backing data ptr).
    debug_assert!(
        orig_dst_frames.is_none()
            || orig_dst_frames
                .as_ref()
                .zip(dst.hw_frames_ctx.as_ref())
                .is_some_and(|(a, b)| a.data_ptr() == b.data_ptr())
    );

    // preserve user-provided dst frame fields, but clean anything we might have set
    dst.hw_frames_ctx = None;
    av_frame_unref(dst);

    dst.hw_frames_ctx = orig_dst_frames;
    dst.format = orig_dst_fmt;
    ret
}

/// `av_hwframe_ctx_create_derived()`.
pub fn av_hwframe_ctx_create_derived(
    derived_frame_ctx: &mut Option<AVBufferRef>,
    format: i32,
    derived_device_ctx: &AVBufferRef,
    source_frame_ctx: &AVBufferRef,
    flags: i32,
) -> i32 {
    let src_id = match decode_id(source_frame_ctx.data()) {
        Some(id) => id,
        None => return EINVAL,
    };
    let (src_derived, src_source_id, src_sw_format, src_width, src_height, src_hw_type) = {
        let map = frames_map();
        let Some(srci) = map.get(&src_id) else {
            return EINVAL;
        };
        (
            srci.source_frames.is_some(),
            srci.source_frames.as_ref().and_then(|r| decode_id(r.data())),
            srci.sw_format,
            srci.width,
            srci.height,
            srci.hw_type,
        )
    };

    if src_derived {
        let dst_dev_id = decode_id(derived_device_ctx.data()).unwrap_or(0);
        let src_src_dev = {
            let map = frames_map();
            src_source_id.and_then(|ssid| map.get(&ssid).map(|src_src| src_src.device_ctx))
        };
        let dst_dev = devices_map().get(&dst_dev_id).map(|d| d.id).unwrap_or(0);
        if src_src_dev == Some(dst_dev) && dst_dev != 0 {
            // This is actually an unmapping, so we just return a
            // reference to the source frame context.
            let src_source = {
                let map = frames_map();
                map.get(&src_id).and_then(|s| s.source_frames.clone())
            };
            let Some(src_source) = src_source else {
                *derived_frame_ctx = None;
                return ENOMEM;
            };
            *derived_frame_ctx = av_buffer_ref(&src_source);
            if derived_frame_ctx.is_none() {
                return ENOMEM;
            }
            return 0;
        }
    }

    let derived_dev_id = decode_id(derived_device_ctx.data()).unwrap_or(0);
    let derived_hw_type = devices_map()
        .get(&derived_dev_id)
        .map(|d| d.hw_type)
        .unwrap_or(src_hw_type);
    if !alloc_ok(core::mem::size_of::<AVHWFramesContext>()) {
        *derived_frame_ctx = None;
        return ENOMEM;
    }
    let id = next_id();
    let mut dst = AVHWFramesContext {
        opts: OptObject::fake(Arc::clone(hwframe_ctx_class())),
        device_ref: None,
        device_ctx: derived_dev_id,
        hwctx: None,
        free: None,
        user_opaque: None,
        pool: None,
        initial_pool_size: 0,
        format,
        sw_format: src_sw_format,
        width: src_width,
        height: src_height,
        hw_type: derived_hw_type,
        pool_internal: None,
        pool_adopted: false,
        transfer_pool: None,
        transfer_pool_size: 0,
        transfer_pool_lock: Mutex::new(()),
        source_frames: None,
        source_allocation_map_flags: 0,
        id,
    };

    if derived_hw_type.frames_hwctx_size != 0 {
        match av_mallocz(derived_hw_type.frames_hwctx_size) {
            Some(v) => dst.hwctx = Some(v),
            None => {
                *derived_frame_ctx = None;
                return ENOMEM;
            }
        }
    }
    match av_buffer_ref(derived_device_ctx) {
        Some(r) => dst.device_ref = Some(r),
        None => {
            *derived_frame_ctx = None;
            return ENOMEM;
        }
    }
    match av_buffer_ref(source_frame_ctx) {
        Some(r) => dst.source_frames = Some(r),
        None => {
            *derived_frame_ctx = None;
            return ENOMEM;
        }
    }
    dst.source_allocation_map_flags = flags & AV_HWFRAME_MAP_MASK;

    // ret = AVERROR(ENOSYS);
    let mut ret = ENOSYS;
    {
        let mut map = frames_map();
        let src_ctx = match map.get_mut(&src_id) {
            Some(c) => c,
            None => {
                *derived_frame_ctx = None;
                return EINVAL;
            }
        };
        if let Some(frames_derive_from) = src_ctx.hw_type.frames_derive_from {
            ret = frames_derive_from(&mut dst, src_ctx, flags);
        }
        if ret == ENOSYS {
            if let Some(frames_derive_to) = dst.hw_type.frames_derive_to {
                ret = frames_derive_to(&mut dst, src_ctx, flags);
            }
        }
    }
    if ret == ENOSYS {
        ret = 0;
    }
    if ret != 0 {
        *derived_frame_ctx = None;
        return ret;
    }

    frames_map().insert(id, dst);
    *derived_frame_ctx = av_buffer_create(
        encode_id(id),
        Some(hwframe_ctx_free),
        None,
        AV_BUFFER_FLAG_READONLY,
    );
    if derived_frame_ctx.is_none() {
        frames_map().remove(&id);
        return ENOMEM;
    }
    0
}

/// `ff_hwframe_map_replace()`.
pub fn ff_hwframe_map_replace(dst: &mut AVFrame, src: &AVFrame) -> i32 {
    let Some(buf) = &dst.buf[0] else {
        return EINVAL;
    };
    let map_id = match decode_id(buf.as_slice()) {
        Some(id) => id,
        None => return EINVAL,
    };
    let mut mmap = maps_map();
    let Some(hwmap) = mmap.get_mut(&map_id) else {
        return EINVAL;
    };
    let Some(source) = hwmap.source.as_mut() else {
        return EINVAL;
    };
    av_frame_replace(source, src)
}

// ======================================================================
// Local ports of frame.c / imgutils.c helpers used above
// ======================================================================

/// `av_image_check_size2()` (imgutils.c) with `max_pixels = INT64_MAX` and
/// `pix_fmt = AV_PIX_FMT_NONE`, i.e. `av_image_check_size()`.  The C builds
/// `ImgUtils { class = &imgutils_class, log_offset, log_ctx }` and logs with
/// it; the crate's `av_log` does not walk parent contexts, so `log_ctx` (the
/// C parent, here the frames/device context) is not displayed and the prefix
/// is the imgutils class name.
fn av_image_check_size(w: u32, h: u32, log_ctx: Option<&OptObject>) -> i32 {
    let mut stride = 8i64 * i64::from(w);
    stride += 128 * 8;

    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i64::from(INT_MAX)
        || stride.wrapping_mul(i64::from(h) + 128) >= i64::from(INT_MAX)
    {
        let imgutils = OptObject::fake(Arc::clone(imgutils_class()));
        let _ = log_ctx;
        av_log(
            Some(&imgutils),
            AV_LOG_ERROR,
            &format!("Picture size {w}x{h} is invalid\n"),
        );
        return EINVAL;
    }
    0
}

/// `ff_frame_get_video_buffer()` (frame.c) with a non-NULL `alloc` callback:
/// the pool variant used by `av_hwframe_get_transfer_buffer()`.  Mirrors the
/// crate's `frame::ff_frame_get_video_buffer` but obtains `buf[0]` from the
/// transfer pool instead of `AVBuffer::new`.
fn ff_frame_get_video_buffer_pool(
    frame: &mut AVFrame,
    align: i32,
    ctxi: &mut AVHWFramesContext,
) -> i32 {
    let Some(_desc) = av_pix_fmt_desc_get(frame.format) else {
        return EINVAL;
    };
    let ret = av_image_check_size(frame.width as u32, frame.height as u32, None);
    if ret < 0 {
        return ret;
    }

    let align = if align <= 0 { FRAME_ALIGN } else { align };
    let plane_padding = FRAME_ALIGN.max(align);

    if frame.linesize[0] == 0 {
        let mut i = 1i32;
        loop {
            let w = ffalign(i64::from(frame.width), i64::from(i)) as i32;
            match av_image_fill_linesizes(frame.format, w) {
                Ok(ls) => {
                    for (d, s) in frame.linesize.iter_mut().zip(ls.iter()) {
                        *d = *s;
                    }
                }
                Err(e) => return e.0,
            }
            if frame.linesize[0] & (align - 1) == 0 {
                break;
            }
            i += i;
            if i <= 0 {
                break;
            }
        }
        for i in 0..4 {
            if frame.linesize[i] != 0 {
                frame.linesize[i] = ffalign(i64::from(frame.linesize[i]), i64::from(align)) as i32;
            }
        }
    }

    let mut linesizes = [0i32; 4];
    linesizes.copy_from_slice(&frame.linesize[..4]);
    let padded_height = ffalign(i64::from(frame.height), 32) as i32;
    let sizes = match av_image_fill_plane_sizes(frame.format, padded_height, &linesizes) {
        Ok(s) => s,
        Err(e) => return e.0,
    };

    let mut total_size: usize = 4 * plane_padding as usize + 4 * align as usize;
    for s in sizes {
        let s = s.max(0) as usize;
        if s > usize::MAX - total_size {
            return EINVAL;
        }
        total_size += s;
    }

    // frame->buf[0] = alloc(opaque, total_size);
    let pool_buf = transfer_buffer_alloc(ctxi, total_size);
    let Some(pool_buf) = pool_buf else {
        av_frame_unref(frame);
        return ENOMEM;
    };
    // C shares the AVBufferRef; the crate's frame::AVBuffer cannot wrap it,
    // so copy the bytes (documented limit).
    frame.buf[0] = Some(FrameBuffer::from_bytes(pool_buf.data()));
    frame.data_offset = [0; crate::frame::AV_NUM_DATA_POINTERS];

    let mut offsets = [0usize; 4];
    let mut present = [false; 4];
    present[0] = true;
    for i in 1..4 {
        if sizes[i] == 0 {
            break;
        }
        offsets[i] = offsets[i - 1] + sizes[i - 1] as usize;
        present[i] = true;
    }
    for i in 1..4 {
        if present[i] {
            offsets[i] += i * plane_padding as usize;
        }
        offsets[i] = align_offset(offsets[i], align);
    }
    for i in 0..4 {
        frame.data_offset[i] = if present[i] { offsets[i] } else { 0 };
    }
    frame.extended_data_offset.clear();
    0
}

/// `FFALIGN(offset, align)` for a byte offset (frame.c local helper).
fn align_offset(off: usize, align: i32) -> usize {
    let align = align as usize;
    (off + align - 1) & !(align - 1)
}

// ======================================================================
// Public context-access helpers (safe replacement for the C `ref->data` cast)
// ======================================================================

/// Run `f` with the `AVHWDeviceContext` referred to by `r#ref`
/// (the C `AVHWDeviceContext *ctx = (AVHWDeviceContext*)ref->data;`).
pub fn av_hwdevice_ctx_with<T>(
    r#ref: &AVBufferRef,
    f: impl FnOnce(&mut AVHWDeviceContext) -> T,
) -> Option<T> {
    let id = decode_id(r#ref.data())?;
    let mut map = devices_map();
    let ctx = map.get_mut(&id)?;
    Some(f(ctx))
}

/// Run `f` with the `AVHWFramesContext` referred to by `r#ref`
/// (the C `AVHWFramesContext *ctx = (AVHWFramesContext*)ref->data;`).
pub fn av_hwframe_ctx_with<T>(
    r#ref: &AVBufferRef,
    f: impl FnOnce(&mut AVHWFramesContext) -> T,
) -> Option<T> {
    let id = decode_id(r#ref.data())?;
    let mut map = frames_map();
    let ctx = map.get_mut(&id)?;
    Some(f(ctx))
}

// `ffhwframesctx()` (hwcontext_internal.h) is unnecessary in this port: the
// `FFHWFramesContext` trailing fields are flattened into `AVHWFramesContext`,
// so backends read them directly.

// ======================================================================
// #[cfg(test)] stub backend
// ======================================================================

/// Test-only backend: a "software-as-hardware" device that allocates normal
/// software frames, so the whole lifecycle can be exercised without a real
/// GPU.  Registered in `HW_TABLE` only under `cfg(test)`; a non-test build
/// never sees it.  `TEST_TYPE` is a private `enum AVHWDeviceType` value
/// (upstream has no `_NB` sentinel).
#[cfg(test)]
mod test_backend {
    use super::*;
    use crate::frame::av_frame_get_buffer;
    use crate::pixfmt::AV_PIX_FMT_GRAY8;
    use std::sync::atomic::{AtomicU32, Ordering};

    pub const TEST_TYPE: i32 = 0x100;
    /// Second stub type used to exercise the cross-type `device_derive` path.
    pub const TEST_DERIVE_TYPE: i32 = 0x101;

    pub static DEVICE_INIT_COUNT: AtomicU32 = AtomicU32::new(0);
    pub static DEVICE_UNINIT_COUNT: AtomicU32 = AtomicU32::new(0);
    pub static DEVICE_FREE_COUNT: AtomicU32 = AtomicU32::new(0);
    pub static FRAMES_INIT_COUNT: AtomicU32 = AtomicU32::new(0);
    pub static FRAMES_UNINIT_COUNT: AtomicU32 = AtomicU32::new(0);
    pub static FRAMES_FREE_COUNT: AtomicU32 = AtomicU32::new(0);
    pub static DERIVE_COUNT: AtomicU32 = AtomicU32::new(0);
    pub static GET_BUFFER_COUNT: AtomicU32 = AtomicU32::new(0);

    pub fn device_init(ctx: &mut AVHWDeviceContext) -> i32 {
        DEVICE_INIT_COUNT.fetch_add(1, Ordering::Relaxed);
        if let Some(hwctx) = ctx.hwctx.as_mut() {
            hwctx[0] = 1;
        }
        0
    }
    pub fn device_uninit(_ctx: &mut AVHWDeviceContext) {
        DEVICE_UNINIT_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    pub fn device_free(_ctx: &mut AVHWDeviceContext) {
        DEVICE_FREE_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    pub fn frames_init(ctx: &mut AVHWFramesContext) -> i32 {
        FRAMES_INIT_COUNT.fetch_add(1, Ordering::Relaxed);
        // Real backends create an internal frame pool in frames_init; the
        // stub allocates software frames, so the pool is only a presence gate
        // (av_hwframe_get_buffer rejects a context with no pool).
        ctx.pool_internal = crate::buffer::av_buffer_pool_init(4096, None);
        if ctx.pool_internal.is_none() {
            return ENOMEM;
        }
        0
    }
    pub fn frames_uninit(_ctx: &mut AVHWFramesContext) {
        FRAMES_UNINIT_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    pub fn frames_free(_ctx: &mut AVHWFramesContext) {
        FRAMES_FREE_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    pub fn frames_get_buffer(ctx: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
        GET_BUFFER_COUNT.fetch_add(1, Ordering::Relaxed);
        frame.format = ctx.format;
        frame.width = ctx.width;
        frame.height = ctx.height;
        av_frame_get_buffer(frame, 0)
    }

    pub fn transfer_get_formats(
        _ctx: &mut AVHWFramesContext,
        _dir: i32,
        formats: &mut Option<Vec<i32>>,
    ) -> i32 {
        *formats = Some(vec![AV_PIX_FMT_GRAY8]);
        0
    }

    pub fn transfer_data_from(_ctx: &mut AVHWFramesContext, dst: &mut AVFrame, src: &AVFrame) -> i32 {
        copy_gray8(dst, src)
    }
    pub fn transfer_data_to(_ctx: &mut AVHWFramesContext, dst: &mut AVFrame, src: &AVFrame) -> i32 {
        copy_gray8(dst, src)
    }

    /// Copy a GRAY8 frame (single plane, no chroma) row by row.
    fn copy_gray8(dst: &mut AVFrame, src: &AVFrame) -> i32 {
        if dst.format != src.format || dst.width < src.width || dst.height < src.height {
            return EINVAL;
        }
        let rows = src.height as usize;
        let w = src.width as usize;
        let s_step = src.linesize[0] as usize;
        let d_step = dst.linesize[0] as usize;
        let s = src.plane(0);
        let d = dst.plane_mut(0);
        for row in 0..rows {
            let s_off = row * s_step;
            let d_off = row * d_step;
            if s_off + w > s.len() || d_off + w > d.len() {
                return EINVAL;
            }
            d[d_off..d_off + w].copy_from_slice(&s[s_off..s_off + w]);
        }
        0
    }

    pub fn frames_get_constraints(
        _ctx: &mut AVHWDeviceContext,
        _hwconfig: Option<&[u8]>,
        constraints: &mut AVHWFramesConstraints,
    ) -> i32 {
        constraints.valid_hw_formats = Some(vec![AV_PIX_FMT_GRAY8]);
        constraints.valid_sw_formats = Some(vec![AV_PIX_FMT_GRAY8]);
        constraints.min_width = 1;
        constraints.min_height = 1;
        constraints.max_width = 4096;
        constraints.max_height = 4096;
        0
    }

    pub fn test_device_create(
        _ctx: &mut AVHWDeviceContext,
        device: Option<&str>,
        _opts: Option<&AVDictionary>,
        _flags: i32,
    ) -> i32 {
        // Mirror the C backends: a NULL/empty device selects the default.
        if let Some(d) = device {
            if !d.is_empty() {
                return crate::error::AVERROR_UNKNOWN;
            }
        }
        0
    }

    pub static TEST_HW_CONTEXT_TYPE: HWContextType = HWContextType {
        type_: TEST_TYPE,
        name: "rustmpeg_test",
        pix_fmts: &[AV_PIX_FMT_GRAY8],
        device_hwctx_size: 4,
        device_hwconfig_size: 8,
        frames_hwctx_size: 0,
        device_create: Some(test_device_create),
        device_derive: None,
        device_init: Some(device_init),
        device_uninit: Some(device_uninit),
        frames_get_constraints: Some(frames_get_constraints),
        frames_init: Some(frames_init),
        frames_uninit: Some(frames_uninit),
        frames_get_buffer: Some(frames_get_buffer),
        transfer_buffer_alloc: None,
        transfer_get_formats: Some(transfer_get_formats),
        transfer_data_to: Some(transfer_data_to),
        transfer_data_from: Some(transfer_data_from),
        map_to: None,
        map_from: None,
        frames_derive_to: None,
        frames_derive_from: None,
    };

    /// `device_derive` for the second stub type: succeeds and records the
    /// call, so the cross-type derivation path is exercised.
    pub fn test_device_derive(
        dst: &mut AVHWDeviceContext,
        src: &mut AVHWDeviceContext,
        _opts: Option<&AVDictionary>,
        _flags: i32,
    ) -> i32 {
        DERIVE_COUNT.fetch_add(1, Ordering::Relaxed);
        // A real derive callback fills the pre-allocated hwctx.  Mark byte 1
        // (byte 0 is written by device_init, which runs afterwards).
        let _ = src;
        if let Some(hwctx) = dst.hwctx.as_mut() {
            hwctx[1] = 0xAB;
        }
        0
    }

    pub static TEST_DERIVE_HW_CONTEXT_TYPE: HWContextType = HWContextType {
        type_: TEST_DERIVE_TYPE,
        name: "rustmpeg_test_derive",
        pix_fmts: &[AV_PIX_FMT_GRAY8],
        device_hwctx_size: 4,
        device_hwconfig_size: 0,
        frames_hwctx_size: 0,
        device_create: None,
        device_derive: Some(test_device_derive),
        device_init: Some(device_init),
        device_uninit: Some(device_uninit),
        frames_get_constraints: None,
        frames_init: None,
        frames_uninit: None,
        frames_get_buffer: None,
        transfer_buffer_alloc: None,
        transfer_get_formats: None,
        transfer_data_to: None,
        transfer_data_from: None,
        map_to: None,
        map_from: None,
        frames_derive_to: None,
        frames_derive_from: None,
    };
}

// ======================================================================
// #[cfg(test)] unit tests
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::av_buffer_get_ref_count;
    use crate::frame::{av_frame_alloc, av_frame_free, av_frame_get_buffer, AVFrame};
    use crate::pixfmt::{AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV420P};
    use test_backend::*;

    /// Serialize the unit tests: the registries and the counters are global.
    /// Poison-tolerant so one failing test does not cascade into the rest.
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    fn guard() -> MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reset_counters() {
        DEVICE_INIT_COUNT.store(0, Ordering::Relaxed);
        DEVICE_UNINIT_COUNT.store(0, Ordering::Relaxed);
        DEVICE_FREE_COUNT.store(0, Ordering::Relaxed);
        FRAMES_INIT_COUNT.store(0, Ordering::Relaxed);
        FRAMES_UNINIT_COUNT.store(0, Ordering::Relaxed);
        FRAMES_FREE_COUNT.store(0, Ordering::Relaxed);
        DERIVE_COUNT.store(0, Ordering::Relaxed);
        GET_BUFFER_COUNT.store(0, Ordering::Relaxed);
    }

    /// Allocate + initialise a GRAY8 8x4 frames context on the stub device.
    fn make_frames_ctx() -> (AVBufferRef, AVBufferRef) {
        let dev = av_hwdevice_ctx_alloc(TEST_TYPE).expect("device alloc");
        let fc = av_hwframe_ctx_alloc(&dev).expect("frames alloc");
        av_hwframe_ctx_with(&fc, |ctx| {
            ctx.format = AV_PIX_FMT_GRAY8;
            ctx.sw_format = AV_PIX_FMT_GRAY8;
            ctx.width = 8;
            ctx.height = 4;
        });
        assert_eq!(av_hwframe_ctx_init(&fc), 0);
        (dev, fc)
    }

    fn make_hw_frame(fc: &AVBufferRef) -> AVFrame {
        let mut f = av_frame_alloc();
        f.format = AV_PIX_FMT_GRAY8;
        f.width = 8;
        f.height = 4;
        assert_eq!(av_hwframe_get_buffer(fc, &mut f, 0), 0);
        f
    }

    #[test]
    fn type_names_round_trip() {
        let _g = guard();
        let all = [
            (AV_HWDEVICE_TYPE_VDPAU, "vdpau"),
            (AV_HWDEVICE_TYPE_CUDA, "cuda"),
            (AV_HWDEVICE_TYPE_VAAPI, "vaapi"),
            (AV_HWDEVICE_TYPE_DXVA2, "dxva2"),
            (AV_HWDEVICE_TYPE_QSV, "qsv"),
            (AV_HWDEVICE_TYPE_VIDEOTOOLBOX, "videotoolbox"),
            (AV_HWDEVICE_TYPE_D3D11VA, "d3d11va"),
            (AV_HWDEVICE_TYPE_DRM, "drm"),
            (AV_HWDEVICE_TYPE_OPENCL, "opencl"),
            (AV_HWDEVICE_TYPE_MEDIACODEC, "mediacodec"),
            (AV_HWDEVICE_TYPE_VULKAN, "vulkan"),
            (AV_HWDEVICE_TYPE_D3D12VA, "d3d12va"),
            (AV_HWDEVICE_TYPE_AMF, "amf"),
            (AV_HWDEVICE_TYPE_OHCODEC, "ohcodec"),
        ];
        for (id, name) in all {
            assert_eq!(av_hwdevice_find_type_by_name(name), id, "find {name}");
            assert_eq!(av_hwdevice_get_type_name(id), Some(name), "name {id}");
        }
        // Unknown / out of range / case sensitivity (upstream uses strcmp).
        assert_eq!(av_hwdevice_find_type_by_name("nope"), AV_HWDEVICE_TYPE_NONE);
        assert_eq!(av_hwdevice_find_type_by_name("CUDA"), AV_HWDEVICE_TYPE_NONE);
        assert_eq!(av_hwdevice_find_type_by_name(""), AV_HWDEVICE_TYPE_NONE);
        assert_eq!(av_hwdevice_get_type_name(AV_HWDEVICE_TYPE_NONE), None);
        assert_eq!(av_hwdevice_get_type_name(100), None);
        assert_eq!(av_hwdevice_get_type_name(-1), None);
    }

    #[test]
    fn iterate_types_walks_the_table() {
        let _g = guard();
        // Under cfg(test) the two stub backends are the only entries, visited
        // in ascending type order.
        assert_eq!(
            av_hwdevice_iterate_types(AV_HWDEVICE_TYPE_NONE),
            TEST_TYPE
        );
        assert_eq!(av_hwdevice_iterate_types(TEST_TYPE), TEST_DERIVE_TYPE);
        assert_eq!(
            av_hwdevice_iterate_types(TEST_DERIVE_TYPE),
            AV_HWDEVICE_TYPE_NONE
        );
        assert_eq!(
            av_hwdevice_iterate_types(TEST_DERIVE_TYPE + 1),
            AV_HWDEVICE_TYPE_NONE
        );
    }

    #[test]
    fn device_alloc_rejects_unregistered_types() {
        let _g = guard();
        assert!(av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA).is_none());
        assert!(av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_VAAPI).is_none());
        assert!(av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_NONE).is_none());
        assert!(av_hwdevice_ctx_alloc(0x1234).is_none());
        assert!(av_hwdevice_ctx_alloc(TEST_TYPE).is_some());
    }

    #[test]
    fn device_lifecycle_init_uninit_free() {
        let _g = guard();
        reset_counters();
        let dev = av_hwdevice_ctx_alloc(TEST_TYPE).expect("alloc");
        av_hwdevice_ctx_with(&dev, |ctx| {
            assert_eq!(ctx.type_, TEST_TYPE);
            assert_eq!(ctx.hwctx.as_ref().map(Vec::len), Some(4));
            assert_eq!(ctx.hw_type.name, "rustmpeg_test");
            assert!(ctx.source_device.is_none());
            ctx.free = Some(device_free);
        });
        assert_eq!(DEVICE_INIT_COUNT.load(Ordering::Relaxed), 0);
        assert_eq!(av_hwdevice_ctx_init(&dev), 0);
        assert_eq!(DEVICE_INIT_COUNT.load(Ordering::Relaxed), 1);
        av_hwdevice_ctx_with(&dev, |ctx| {
            assert_eq!(ctx.hwctx.as_ref().unwrap()[0], 1);
        });
        drop(dev);
        assert_eq!(DEVICE_UNINIT_COUNT.load(Ordering::Relaxed), 1);
        assert_eq!(DEVICE_FREE_COUNT.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn device_create_paths() {
        let _g = guard();
        reset_counters();
        let mut dev: Option<AVBufferRef> = None;
        assert_eq!(
            av_hwdevice_ctx_create(&mut dev, TEST_TYPE, None, None, 0),
            0
        );
        let dev = dev.expect("created");
        assert_eq!(DEVICE_INIT_COUNT.load(Ordering::Relaxed), 1);

        // A non-empty device name is rejected by the stub backend.
        let mut dev2: Option<AVBufferRef> = None;
        assert_eq!(
            av_hwdevice_ctx_create(&mut dev2, TEST_TYPE, Some("0"), None, 0),
            crate::error::AVERROR_UNKNOWN
        );
        assert!(dev2.is_none());

        // Unregistered type -> av_hwdevice_ctx_alloc fails -> ENOMEM.
        let mut dev3: Option<AVBufferRef> = None;
        assert_eq!(
            av_hwdevice_ctx_create(&mut dev3, AV_HWDEVICE_TYPE_CUDA, None, None, 0),
            ENOMEM
        );
        assert!(dev3.is_none());
        drop(dev);
    }

    #[test]
    fn device_derive_same_type_returns_ref() {
        let _g = guard();
        let src = av_hwdevice_ctx_alloc(TEST_TYPE).expect("alloc");
        let mut dst: Option<AVBufferRef> = None;
        assert_eq!(
            av_hwdevice_ctx_create_derived(&mut dst, TEST_TYPE, &src, 0),
            0
        );
        let dst = dst.expect("derived");
        // The derived handle references the same device buffer.
        assert_eq!(av_buffer_get_ref_count(&src), 2);
        drop(dst);
        assert_eq!(av_buffer_get_ref_count(&src), 1);

        // Deriving to an unregistered type: no ancestor matches, and
        // av_hwdevice_ctx_alloc(CUDA) fails -> ENOMEM (C behaviour).
        let mut dst2: Option<AVBufferRef> = None;
        assert_eq!(
            av_hwdevice_ctx_create_derived(&mut dst2, AV_HWDEVICE_TYPE_CUDA, &src, 0),
            ENOMEM
        );
        assert!(dst2.is_none());
    }

    #[test]
    fn frames_ctx_init_validation() {
        let _g = guard();
        reset_counters();
        let dev = av_hwdevice_ctx_alloc(TEST_TYPE).expect("device");
        let device_id = av_hwdevice_ctx_with(&dev, |c| c.id).unwrap();
        let fc = av_hwframe_ctx_alloc(&dev).expect("frames");
        av_hwframe_ctx_with(&fc, |ctx| {
            assert_eq!(ctx.format, AV_PIX_FMT_NONE);
            assert_eq!(ctx.sw_format, AV_PIX_FMT_NONE);
            assert_eq!(ctx.device_ctx, device_id);
            assert!(ctx.device_ref.is_some());
            assert_eq!(ctx.width, 0);
            assert_eq!(ctx.height, 0);
        });

        // Unsupported pixel format -> ENOSYS.
        av_hwframe_ctx_with(&fc, |ctx| {
            ctx.format = AV_PIX_FMT_YUV420P;
            ctx.sw_format = AV_PIX_FMT_GRAY8;
            ctx.width = 8;
            ctx.height = 4;
        });
        assert_eq!(av_hwframe_ctx_init(&fc), ENOSYS);

        // Zero dimensions -> EINVAL (av_image_check_size).
        av_hwframe_ctx_with(&fc, |ctx| {
            ctx.format = AV_PIX_FMT_GRAY8;
            ctx.width = 0;
            ctx.height = 0;
        });
        assert_eq!(av_hwframe_ctx_init(&fc), EINVAL);

        // Valid -> 0, frames_init ran.
        av_hwframe_ctx_with(&fc, |ctx| {
            ctx.width = 8;
            ctx.height = 4;
            ctx.free = Some(frames_free);
        });
        assert_eq!(av_hwframe_ctx_init(&fc), 0);
        assert_eq!(FRAMES_INIT_COUNT.load(Ordering::Relaxed), 1);

        drop(fc);
        assert_eq!(FRAMES_UNINIT_COUNT.load(Ordering::Relaxed), 1);
        assert_eq!(FRAMES_FREE_COUNT.load(Ordering::Relaxed), 1);
        drop(dev);
    }

    #[test]
    fn frames_get_buffer_and_hw_to_sw_transfer() {
        let _g = guard();
        let (dev, fc) = make_frames_ctx();
        let hw = make_hw_frame(&fc);
        assert!(hw.hw_frames_ctx.is_some());
        assert!(hw.buf[0].is_some());

        // Fill the "hardware" frame with a pattern.
        let mut hw = hw;
        for (i, b) in hw.plane_mut(0).iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        // HW -> SW: dst is clean, format picked from transfer_get_formats.
        let mut sw = av_frame_alloc();
        sw.format = AV_PIX_FMT_NONE;
        assert_eq!(av_hwframe_transfer_data(&mut sw, &hw, 0), 0);
        assert!(sw.buf[0].is_some());
        assert_eq!(sw.format, AV_PIX_FMT_GRAY8);
        assert_eq!(sw.width, 8);
        assert_eq!(sw.height, 4);
        let hwp = hw.plane(0);
        let swp = sw.plane(0);
        for row in 0..4usize {
            for col in 0..8usize {
                let s = swp[row * sw.linesize[0] as usize + col];
                let h = hwp[row * hw.linesize[0] as usize + col];
                assert_eq!(s, h, "pixel {row},{col}");
            }
        }

        // SW -> HW: dst must already own buffers.
        let mut hw2 = make_hw_frame(&fc);
        for b in hw2.plane_mut(0).iter_mut() {
            *b = 0;
        }
        assert_eq!(av_hwframe_transfer_data(&mut hw2, &sw, 0), 0);
        let h2p = hw2.plane(0);
        for row in 0..4usize {
            for col in 0..8usize {
                assert_eq!(
                    h2p[row * hw2.linesize[0] as usize + col],
                    swp[row * sw.linesize[0] as usize + col]
                );
            }
        }

        // Transfer with no hw_frames_ctx on either side -> ENOSYS.
        let mut a = av_frame_alloc();
        a.format = AV_PIX_FMT_GRAY8;
        a.width = 8;
        a.height = 4;
        assert_eq!(av_frame_get_buffer(&mut a, 0), 0);
        let mut b = av_frame_alloc();
        b.format = AV_PIX_FMT_GRAY8;
        b.width = 8;
        b.height = 4;
        assert_eq!(av_frame_get_buffer(&mut b, 0), 0);
        assert_eq!(av_hwframe_transfer_data(&mut a, &b, 0), ENOSYS);

        av_frame_free(&mut Some(hw));
        av_frame_free(&mut Some(sw));
        av_frame_free(&mut Some(hw2));
        av_frame_free(&mut Some(a));
        av_frame_free(&mut Some(b));
        drop(fc);
        drop(dev);
    }

    #[test]
    fn hw_to_hw_transfer_and_dst_format_set() {
        let _g = guard();
        let (dev, fc) = make_frames_ctx();
        // A second frames context to exercise the HW -> HW branch (both src
        // and dst carry a hw_frames_ctx).
        let fc2 = av_hwframe_ctx_alloc(&dev).expect("frames2");
        av_hwframe_ctx_with(&fc2, |ctx| {
            ctx.format = AV_PIX_FMT_GRAY8;
            ctx.sw_format = AV_PIX_FMT_GRAY8;
            ctx.width = 8;
            ctx.height = 4;
        });
        assert_eq!(av_hwframe_ctx_init(&fc2), 0);

        let mut hw1 = make_hw_frame(&fc);
        for (i, b) in hw1.plane_mut(0).iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let mut hw2 = make_hw_frame(&fc2);
        for b in hw2.plane_mut(0).iter_mut() {
            *b = 0;
        }

        // HW -> HW: transfer_data_from on the source context.
        assert_eq!(av_hwframe_transfer_data(&mut hw2, &hw1, 0), 0);
        let p1 = hw1.plane(0);
        let p2 = hw2.plane(0);
        for row in 0..4usize {
            for col in 0..8usize {
                assert_eq!(
                    p2[row * hw2.linesize[0] as usize + col],
                    p1[row * hw1.linesize[0] as usize + col]
                );
            }
        }

        // HW -> SW with dst.format explicitly set (skips transfer_get_formats).
        let mut sw = av_frame_alloc();
        sw.format = AV_PIX_FMT_GRAY8;
        assert_eq!(av_hwframe_transfer_data(&mut sw, &hw1, 0), 0);
        assert_eq!(sw.format, AV_PIX_FMT_GRAY8);
        assert!(sw.buf[0].is_some());

        av_frame_free(&mut Some(hw1));
        av_frame_free(&mut Some(hw2));
        av_frame_free(&mut Some(sw));
        drop(fc2);
        drop(fc);
        drop(dev);
    }

    #[test]
    fn transfer_get_formats_and_transfer_buffer() {
        let _g = guard();
        let (dev, fc) = make_frames_ctx();
        let mut formats: Option<Vec<i32>> = None;
        assert_eq!(
            av_hwframe_transfer_get_formats(
                &fc,
                AV_HWFRAME_TRANSFER_DIRECTION_FROM,
                &mut formats,
                0
            ),
            0
        );
        assert_eq!(formats, Some(vec![AV_PIX_FMT_GRAY8]));

        let mut frame = av_frame_alloc();
        frame.format = AV_PIX_FMT_GRAY8;
        frame.width = 8;
        frame.height = 4;
        assert_eq!(av_hwframe_get_transfer_buffer(&fc, &mut frame), 0);
        assert!(frame.buf[0].is_some());
        assert!(frame.linesize[0] >= 8);
        av_frame_free(&mut Some(frame));
        drop(fc);
        drop(dev);
    }

    #[test]
    fn constraints_and_hwconfig() {
        let _g = guard();
        let dev = av_hwdevice_ctx_alloc(TEST_TYPE).expect("device");
        let hwconfig = av_hwdevice_hwconfig_alloc(&dev).expect("hwconfig");
        assert_eq!(hwconfig.len(), 8);
        assert!(hwconfig.iter().all(|&b| b == 0));

        let c = av_hwdevice_get_hwframe_constraints(&dev, Some(&hwconfig)).expect("constraints");
        assert_eq!(c.valid_hw_formats, Some(vec![AV_PIX_FMT_GRAY8]));
        assert_eq!(c.valid_sw_formats, Some(vec![AV_PIX_FMT_GRAY8]));
        assert_eq!(c.min_width, 1);
        assert_eq!(c.min_height, 1);
        assert_eq!(c.max_width, 4096);
        assert_eq!(c.max_height, 4096);

        let c2 = av_hwdevice_get_hwframe_constraints(&dev, None).expect("constraints null");
        assert_eq!(c2.max_width, 4096);
        let mut c3 = Some(c2);
        av_hwframe_constraints_free(&mut c3);
        assert!(c3.is_none());
    }

    #[test]
    fn map_create_replace_and_unmap_path() {
        let _g = guard();
        let (dev, fc) = make_frames_ctx();
        let hw = make_hw_frame(&fc);
        let mut hw = hw;
        for (i, b) in hw.plane_mut(0).iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        // Create a mapping: mapped.buf[0] becomes the descriptor handle.
        let mut mapped = av_frame_alloc();
        mapped.format = AV_PIX_FMT_GRAY8;
        mapped.hw_frames_ctx = Some(FrameBuffer::from_bytes(fc.data()));
        assert_eq!(ff_hwframe_map_create(&fc, &mut mapped, &hw, None, None), 0);
        assert!(mapped.buf[0].is_some());

        // ff_hwframe_map_replace swaps the descriptor's source frame.
        let src2 = make_hw_frame(&fc);
        assert_eq!(ff_hwframe_map_replace(&mut mapped, &src2), 0);

        // av_hwframe_map unmap path: dst is a clean frame carrying the same
        // frames context; src is the mapped frame.  dst is replaced by a
        // reference to the descriptor's source (src2).
        let mut dst = av_frame_alloc();
        dst.format = AV_PIX_FMT_GRAY8;
        dst.hw_frames_ctx = Some(FrameBuffer::from_bytes(fc.data()));
        assert_eq!(av_hwframe_map(&mut dst, &mapped, AV_HWFRAME_MAP_READ), 0);
        assert!(dst.buf[0].is_some());
        let dp = dst.plane(0);
        let s2p = src2.plane(0);
        for row in 0..4usize {
            for col in 0..8usize {
                assert_eq!(
                    dp[row * dst.linesize[0] as usize + col],
                    s2p[row * src2.linesize[0] as usize + col]
                );
            }
        }

        av_frame_free(&mut Some(hw));
        av_frame_free(&mut Some(mapped));
        av_frame_free(&mut Some(src2));
        av_frame_free(&mut Some(dst));
        drop(fc);
        drop(dev);
    }

    #[test]
    fn frames_ctx_create_derived() {
        let _g = guard();
        let (dev, fc) = make_frames_ctx();
        let mut derived: Option<AVBufferRef> = None;
        assert_eq!(
            av_hwframe_ctx_create_derived(
                &mut derived,
                AV_PIX_FMT_GRAY8,
                &dev,
                &fc,
                AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE
            ),
            0
        );
        let derived = derived.expect("derived frames ctx");
        av_hwframe_ctx_with(&derived, |ctx| {
            assert!(ctx.source_frames.is_some());
            assert_eq!(ctx.source_allocation_map_flags, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE);
            assert_eq!(ctx.format, AV_PIX_FMT_GRAY8);
            assert_eq!(ctx.sw_format, AV_PIX_FMT_GRAY8);
            assert_eq!(ctx.width, 8);
            assert_eq!(ctx.height, 4);
        });
        // A derived context is already initialised.
        assert_eq!(av_hwframe_ctx_init(&derived), 0);

        // Allocating in the derived context maps from the source; the stub
        // has no map_from/map_to, so the map step returns ENOSYS.
        let mut frame = av_frame_alloc();
        frame.format = AV_PIX_FMT_GRAY8;
        frame.width = 8;
        frame.height = 4;
        assert_eq!(av_hwframe_get_buffer(&derived, &mut frame, 0), ENOSYS);
        av_frame_free(&mut Some(frame));
        drop(derived);
        drop(fc);
        drop(dev);
    }

    #[test]
    fn device_derive_cross_type() {
        let _g = guard();
        reset_counters();
        let src = av_hwdevice_ctx_alloc(TEST_TYPE).expect("src");
        let mut dst: Option<AVBufferRef> = None;
        // Derive TEST_DERIVE_TYPE from TEST_TYPE: no ancestor matches, so the
        // destination's device_derive callback is invoked.
        assert_eq!(
            av_hwdevice_ctx_create_derived(&mut dst, TEST_DERIVE_TYPE, &src, 0),
            0
        );
        let dst = dst.expect("derived");
        assert_eq!(DERIVE_COUNT.load(Ordering::Relaxed), 1);
        av_hwdevice_ctx_with(&dst, |ctx| {
            assert_eq!(ctx.type_, TEST_DERIVE_TYPE);
            assert!(ctx.source_device.is_some());
            assert_eq!(ctx.hwctx.as_ref().unwrap()[1], 0xAB);
        });

        // Deriving TEST_TYPE back from `dst` walks the source_device chain:
        // dst (0x101) does not match, its source (src, 0x100) does -> a
        // reference to the original device is returned.
        let mut back: Option<AVBufferRef> = None;
        assert_eq!(
            av_hwdevice_ctx_create_derived(&mut back, TEST_TYPE, &dst, 0),
            0
        );
        let back = back.expect("back");
        assert_eq!(av_buffer_get_ref_count(&src), 3); // src + dst.source_device + back
        drop(back);
        drop(dst);
        drop(src);
    }

    #[test]
    fn frames_ctx_initial_pool_prealloc() {
        let _g = guard();
        reset_counters();
        let dev = av_hwdevice_ctx_alloc(TEST_TYPE).expect("device");
        let fc = av_hwframe_ctx_alloc(&dev).expect("frames");
        av_hwframe_ctx_with(&fc, |ctx| {
            ctx.format = AV_PIX_FMT_GRAY8;
            ctx.sw_format = AV_PIX_FMT_GRAY8;
            ctx.width = 8;
            ctx.height = 4;
            ctx.initial_pool_size = 3;
        });
        // av_hwframe_ctx_init preallocates initial_pool_size frames (each a
        // frames_get_buffer call) and frees them again.
        assert_eq!(av_hwframe_ctx_init(&fc), 0);
        assert_eq!(GET_BUFFER_COUNT.load(Ordering::Relaxed), 3);
        // A normal allocation still works afterwards.
        let mut f = av_frame_alloc();
        f.format = AV_PIX_FMT_GRAY8;
        f.width = 8;
        f.height = 4;
        assert_eq!(av_hwframe_get_buffer(&fc, &mut f, 0), 0);
        assert_eq!(GET_BUFFER_COUNT.load(Ordering::Relaxed), 4);
        av_frame_free(&mut Some(f));
        drop(fc);
        drop(dev);
    }

    #[test]
    fn invalid_handles_return_errors() {
        let _g = guard();
        // A buffer whose data is not an 8-byte id is rejected.
        let bogus = av_buffer_create(vec![1u8, 2, 3], None, None, 0).expect("buf");
        assert_eq!(av_hwdevice_ctx_init(&bogus), EINVAL);
        assert_eq!(av_hwframe_ctx_init(&bogus), EINVAL);
        assert!(av_hwdevice_hwconfig_alloc(&bogus).is_none());
        assert!(av_hwdevice_get_hwframe_constraints(&bogus, None).is_none());
        assert!(av_hwframe_ctx_alloc(&bogus).is_none());
        assert_eq!(av_hwframe_get_buffer(&bogus, &mut av_frame_alloc(), 0), EINVAL);
        let mut no_formats: Option<Vec<i32>> = None;
        assert_eq!(
            av_hwframe_transfer_get_formats(
                &bogus,
                AV_HWFRAME_TRANSFER_DIRECTION_FROM,
                &mut no_formats,
                0
            ),
            EINVAL
        );
        // A bogus source handle: the chain walk bails out, the destination
        // allocates, no derive callback applies -> ENOSYS (safe degradation
        // of the C undefined behaviour on a garbage src_ref->data).
        let mut none: Option<AVBufferRef> = None;
        assert_eq!(
            av_hwdevice_ctx_create_derived(&mut none, TEST_TYPE, &bogus, 0),
            ENOSYS
        );
        assert!(none.is_none());
    }
}
