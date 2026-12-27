//! `libavutil/hwcontext_cuda.c` (FFmpeg release/9.1) — CUDA hardware
//! context: the device/frames contexts, the CUDA<->AVPixelFormat translation
//! tables, the CUarray surface pool, the software<->hardware transfer
//! callbacks and the `ff_hwcontext_type_cuda` descriptor.
//!
//! # Source fidelity
//!
//! Every function is a literal port of the corresponding `static` function in
//! `libavutil/hwcontext_cuda.c` (release/9.1, commit
//! `6f15ff604593a812df10eb506960fe870557fc76`), including the exact
//! `AVERROR`/`CUresult` return values, the `CHECK_CU` logging (the `func`
//! argument is the exact C source expression text, as the C `#x` stringize
//! macro produces) and the plane-loop arithmetic.  The CUDA driver API types
//! and constants come from `compat/cuda/dynlink_loader.h` +
//! `ffnvcodec/dynlink_cuda.h` (nv-codec-headers); the public
//! `AVCUDADeviceContext` / `AVCUDAFramesContext` / `AVCUDAArrayFrameDescriptor`
//! / `AVCUDAHWConfig` come from `libavutil/hwcontext_cuda.h`;
//! `ff_cuda_cuarray_elem_size` from `hwcontext_cuda_internal.h`;
//! `ff_cuda_check` from `cuda_check.h`; the `AVHWDeviceContext` /
//! `AVHWFramesContext` / `AVHWFramesConstraints` / `HWContextType` shells
//! from `libavutil/hwcontext.h` + `hwcontext_internal.h`.
//!
//! | C                                                        | Rust |
//! |----------------------------------------------------------|------|
//! | `CUdeviceptr`, `CUarray`, `CUcontext`, `CUstream`        | `u64` / `usize` (the C typedefs are pointer-sized integers) |
//! | `CUdevice`, `CUresult`, `CUarray_format`, `CUmemorytype` | `i32` (C `int` / `enum`; constants keep the upstream values) |
//! | `CudaFunctions *` (the dynlink vtable)                   | [`CudaFunctions`] trait object behind `Arc` (deviation 1/2) |
//! | `CHECK_CU(cu->fn(args))`                                 | [`check_cu`] with the exact C expression text |
//! | `enum AVPixelFormat`                                     | `i32` (crate convention, `pixfmt.rs`) |
//! | `uint8_t *data[8]` (CUDA handles)                        | `AVFrame.data_offset[8]` numeric mirror (deviation 3) |
//! | `AVBufferRef *buf[8]` (pool buffers)                     | [`crate::buffer::AVBufferRef`] in `frame.opaque` (deviation 4) |
//! | `AVBufferRef *hw_frames_ctx`                             | `Arc<AVHWFramesContext>` in `frame.opaque` (deviation 5) |
//! | `av_buffer_pool_init2(size, ctx, cuda_pool_alloc, NULL)` | [`crate::buffer::av_buffer_pool_init2`] with a snapshotted [`CudaPoolOpaque`] |
//! | `ffhwframesctx(ctx)->pool_internal`                      | [`AVHWFramesContext::pool_internal`] |
//! | `priv->cuarray_num_surfaces_used` (plain `int`)          | `Arc<AtomicI32>` shared with the pool allocator (deviation 6) |
//! | `transfer_pool` / `transfer_pool_size` / lock            | `Mutex<TransferPoolState>` (deviation 7) |
//!
//! # Build-time configuration (C `#if`s)
//!
//! The C file is compiled with `CONFIG_VULKAN`, `HAVE_FFNVCODEC_CUARRAY` and
//! `HAVE_CUDAFUNCTIONS_CUMEMHOSTALLOC` from `config.h`.  This crate has no
//! configure step, so they are constants with the values of a default
//! `--enable-cuda --enable-cuvid --enable-nvenc --enable-vulkan` build with
//! modern nv-codec-headers (the only configuration release/9.1 supports for
//! `AV_PIX_FMT_CUARRAY`):
//!
//! * [`CONFIG_VULKAN`] = 1 — the Vulkan source-device derive branch is compiled in.
//! * [`HAVE_FFNVCODEC_CUARRAY`] = 1 — `AV_PIX_FMT_CUARRAY`, `cuArrayGetPlane`,
//!   `cuArray3DGetDescriptor` and the planar CUarray formats are compiled in.
//! * [`HAVE_CUDAFUNCTIONS_CUMEMHOSTALLOC`] = 1 — `cuda_transfer_buffer_alloc` /
//!   `cuda_transfer_buffer_free` (page-locked host memory) are compiled in.
//!
//! # Safe-Rust adaptations (documented deviations)
//!
//! The crate is `#![forbid(unsafe_code)]`, so a few C idioms that are
//! undefined-behaviour-free in C but require `unsafe` in Rust are modelled
//! differently.  Observable behaviour is unchanged:
//!
//! 1. **No dynamic loader.**  C `cuda_load_functions()` `dlopen`s
//!    `nvcuda.dll` / `libcuda.so.1` and resolves ~100 symbols.  Rust cannot
//!    `dlopen` without `unsafe`, so [`cuda_load_functions`] always fails with
//!    `-1` (the C loader's failure return) after logging `Cannot load <lib>`.
//!    A real driver is injected by pre-filling
//!    `AVCUDADeviceContextInternal.cuda_dl` with an [`Arc<dyn CudaFunctions>`]
//!    (the future `rustmpeg-ffi` crate's job); [`cuda_device_init`] then
//!    skips the loader exactly like C skips it when `cuda_dl` is already set.
//! 2. **`CudaFunctions` is a trait, not a struct of function pointers.**  The
//!    C vtable is a plain struct; the trait is object-safe, takes `&self`
//!    (no CU entry point mutates the vtable) and is `Send + Sync` so it can
//!    ride in `AVBufferOpaque`.  Mocks record calls through interior
//!    mutability.  `cuArrayGetPlane` is `LOAD_SYMBOL_OPT` in C (may be NULL
//!    on old drivers); [`CudaFunctions::cu_array_get_plane_available`]
//!    models the `!cu->cuArrayGetPlane` check (default `true`).
//! 3. **CUDA handles are integers.**  C stores `CUdeviceptr` / `CUarray` /
//!    the cuarray surface index *as pointer values* in `AVFrame.data[8]`.
//!    Safe Rust cannot manufacture a `Vec<u8>` whose data pointer is an
//!    arbitrary integer, so the numeric value is mirrored in
//!    `AVFrame.data_offset[8]` (the same trick `hwcontext_vdpau.rs` uses for
//!    `data[3]`).  For software frames `data_offset[i]` is the real plane
//!    offset, which is information-preserving.  `AVFrame.buf[8]` is left
//!    unset (the crate's `frame::AVBuffer` is a host byte buffer, not a CUDA
//!    pool buffer).
//! 4. **Pool buffer lifetime.**  C's `frame->buf[0]` *is* the pool
//!    `AVBufferRef`, so dropping the last frame reference runs
//!    `cuda_buffer_free` (cuMemFree / cuArrayDestroy).  The crate's
//!    `AVFrame.buf[0]` is the simplified `frame::AVBuffer` (an
//!    `Arc<Vec<u8>>` with no free callback), so the owning
//!    [`crate::buffer::AVBufferRef`] is moved into `frame.opaque`
//!    (`AVOpaque::new(CudaFrameOwner { .. })`).  `frame.rs` propagates
//!    `opaque` through `av_frame_ref` / `av_frame_replace` /
//!    `av_frame_clone` / `av_frame_move_ref` and drops it in `av_frame_unref`
//!    (via `get_frame_defaults`), so the device allocation lifetime matches
//!    C.  `frame.buf[0]` is a size-correct placeholder copy of the pool
//!    buffer bytes (C shares the buffer; the CUDA backend never reads it as
//!    pixels).  **Limit:** CUDA frames must not have their `opaque` field
//!    overwritten by user code (in C, `opaque` is a free user field).
//! 5. **`hw_frames_ctx`.**  C's `frame->hw_frames_ctx` is an `AVBufferRef`
//!    keeping the frames context alive.  The crate's `AVFrame.hw_frames_ctx`
//!    is a `frame::AVBuffer` byte buffer, so the refcounted
//!    `Arc<AVHWFramesContext>` is carried in the same `CudaFrameOwner`
//!    (deviation 4).  [`cuda_frame_hw_frames_ctx`] /
//!    [`cuda_frame_set_hw_frames_ctx`] / [`cuda_hwframe_get_buffer`] are the
//!    provisional core glue (hwcontext.c is not ported).
//! 6. **`cuarray_num_surfaces_used`.**  C's plain `int` is incremented by
//!    the pool allocator and read by `cuda_frames_uninit`; the pool opaque
//!    is a snapshot (deviation 8), so the counter is an `Arc<AtomicI32>`
//!    shared between the live frames context and every pool opaque.
//! 7. **Transfer pool locking.**  C keeps `transfer_pool` /
//!    `transfer_pool_size` as plain fields guarded by `transfer_pool_lock`.
//!    The frames context is `Arc`-shared with frames (deviation 5), so the
//!    pair is merged into one `Mutex<TransferPoolState>`; the C lock is the
//!    Mutex.  Behaviour (including the size-change pool recreation) is
//!    identical.
//! 8. **Pool opaque snapshot.**  C passes the `AVHWFramesContext *` itself
//!    as the pool opaque and re-derives `format` / `cuarray_desc` /
//!    `cuarray_num_surfaces` / `cuarray_surfaces` / the device state from it
//!    in the alloc/free callbacks.  Rust cannot store a non-owning reference
//!    to the context inside the pool (self-referential cycle), so
//!    [`cuda_frames_init`] snapshots those fields into [`CudaPoolOpaque`].
//!    The C contract forbids mutating the frames context after init, so the
//!    snapshot is behaviourally identical — and strictly safer (a C buffer
//!    outliving its frames context would read freed memory).
//! 9. **Device state sharing.**  C's `CudaFunctions *` is a raw pointer
//!    freed by `cuda_free_functions` at device uninit.  Rust shares it with
//!    the pool/buffer opaques through `Arc<dyn CudaFunctions>`; the Arc drop
//!    is the C free.  `AVCUDADeviceContextInternal` is `Option<..>` to model
//!    the C `p.internal` NULL/non-NULL pointer (the C struct embeds the
//!    internal state and points `p.internal` at it).
//! 10. **Log context.**  `av_log(ctx, ...)` is emitted as `av_log(None, ...)`:
//!     the `AVClass`-based item name / log-level offset of the hwdevice /
//!     hwframe contexts (defined in hwcontext.c, not ported here) is not
//!     modelled.  Message text, level and order are preserved.
//! 11. **Core lifecycle.**  `libavutil/hwcontext.c` is not part of this file
//!     (it is a separate registry entry).  The backend callbacks are exposed
//!     with their C names and take the context explicitly;
//!     [`cuda_frames_ctx_adopt_pool`], [`cuda_hwframe_get_buffer`],
//!     [`cuda_hwframe_get_transfer_buffer`] and
//!     [`cuda_ff_frame_get_video_buffer`] are the small pieces of the generic
//!     core the CUDA callbacks need, ported locally.
//! 12. **`Vulkan` derive.**  The C code fetches `vkGetPhysicalDeviceProperties2`
//!     through `get_proc_addr` and calls the untyped function pointer.  Rust
//!     cannot call an untyped pointer without `unsafe`, so
//!     [`AVVulkanDeviceContext`] carries a typed
//!     `get_physical_device_properties2` callback (the one Vulkan entry point
//!     the derive uses) and the `VkPhysicalDevice*` structs are the POD
//!     subsets the call touches (`pNext` becomes a typed `Option<Box<..>>`).
//! 13. **Local helpers.**  `av_image_fill_arrays` / `av_image_fill_pointers`
//!     / `av_image_copy2` / `av_image_check_size` (imgutils.c),
//!     `av_pix_fmt_get_chroma_sub_sample` (pixdesc.c), `ff_frame_get_video_buffer`
//!     (frame.c) and `strtol` (C library) are ported locally because the
//!     crate's `imgutils.rs` / `pixdesc_data.rs` do not export them.
//! 14. **Read-only contexts.**  `cuda_get_buffer` never mutates the frames
//!     context in C (it only reads `pool` / `format` / `sw_format` /
//!     `width` / `height`); the port splits it into a `&mut` vtable entry
//!     ([`cuda_get_buffer`]) and a `&` body ([`cuda_get_buffer_ref`]) so the
//!     core glue can call it through an `Arc` (deviation 5).
//!
//! # Limits
//!
//! * No real CUDA driver is linked: all entry points go through the injected
//!   [`CudaFunctions`] trait object.  The oracle tests drive the code with a
//!   mock backend.
//! * `sizeof(CUDADeviceContext)` / `sizeof(CUDAFramesContext)` in the
//!   descriptor are the Rust struct sizes, not the C ABI sizes.
//! * Allocation failure is a Rust allocation abort (the C `AVERROR(ENOMEM)`
//!   paths are modelled where the crate's `av_max_alloc` gate applies, see
//!   [`av_malloc_array_i32`]).
//! * C UB (NULL `hwctx` casts, out-of-bounds plane data) is a Rust panic.
//! * `av_frame_is_writable` on a CUDA frame reports the `buf[0]` Arc count;
//!   the C `AV_BUFFER_FLAG_READONLY` flag lives on the hidden `AVBufferRef`
//!   in `opaque`, so the C `false` result is not reproduced.
//! * The CUDA pool buffer for `AV_PIX_FMT_CUDA` carries a zeroed host
//!   placeholder of the allocation size (C's buffer data *is* the device
//!   pointer); the real handle lives in the buffer opaque.  Tests use small
//!   frames.

// The C-faithful type/field names (CUDA_ARRAY3D_DESCRIPTOR, CUarray_format,
// ...) trip the non_camel_case_types lint; they are kept verbatim for
// source fidelity.
#![allow(non_camel_case_types)]

use std::any::Any;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};

use crate::buffer::{
    av_buffer_alloc, av_buffer_create, av_buffer_get_opaque, av_buffer_pool_buffer_get_opaque,
    av_buffer_pool_get, av_buffer_pool_init, av_buffer_pool_init2, AVBufferPool,
    AVBufferPoolAlloc2, AVBufferRef,
};
use crate::error::{averror, AVERROR_BUG, AVERROR_EXTERNAL};
use crate::frame::{
    av_frame_alloc, av_frame_unref, AVBuffer as FrameBuffer, AVFrame, AVOpaque, AV_NUM_DATA_POINTERS,
};
use crate::imgutils::{
    av_image_fill_linesizes, av_image_fill_plane_sizes, av_image_get_linesize, ceil_rshift, ffalign,
};
use crate::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_INFO, AV_LOG_TRACE, AV_LOG_VERBOSE};
use crate::opt::{av_dict_get, AVClass, AVDictionary, OptObject};
use crate::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use crate::pixfmt::{
    AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_NB, AV_PIX_FMT_NONE,
    AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P,
};

// POSIX errno via AVERROR(e) = -(e) (errno.h).  Kept local: error.rs only
// carries the FFERRTAG family.
/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOSYS)`.
pub const AVERROR_ENOSYS: i32 = averror(38);
/// `AVERROR(ENOTSUP)`.
pub const AVERROR_ENOTSUP: i32 = averror(95);
/// `AVERROR(ENODEV)`.
pub const AVERROR_ENODEV: i32 = averror(19);

/// `INT_MAX`.
const INT_MAX: i32 = i32::MAX;
/// `FRAME_ALIGN` (frame.c, `HAVE_SIMD_ALIGN_64 ? 64 : 32`).
const FRAME_ALIGN: i32 = 64;

// ======================================================================
// hwcontext.h — enums & flags (crate convention: C enums are i32)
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

// ======================================================================
// pixfmt.h — pixel formats the C source references that pixfmt.rs does not
// export yet.  Exact upstream enum values, native-endian aliases resolved on
// this little-endian host (cross-checked against `av_pix_fmt_from_name` by
// the oracle test).
// ======================================================================

/// `AV_PIX_FMT_CUDA` (117).
pub const AV_PIX_FMT_CUDA: i32 = 117;
/// `AV_PIX_FMT_CUARRAY` (267).
pub const AV_PIX_FMT_CUARRAY: i32 = 267;
/// `AV_PIX_FMT_VULKAN` (190).
pub const AV_PIX_FMT_VULKAN: i32 = 190;
/// `AV_PIX_FMT_NV16` (101).
pub const AV_PIX_FMT_NV16: i32 = 101;
/// `AV_PIX_FMT_NV24` (188).
pub const AV_PIX_FMT_NV24: i32 = 188;
/// `AV_PIX_FMT_P010` = `AV_PIX_FMT_P010LE` (158).
pub const AV_PIX_FMT_P010: i32 = 158;
/// `AV_PIX_FMT_P012` = `AV_PIX_FMT_P012LE` (209).
pub const AV_PIX_FMT_P012: i32 = 209;
/// `AV_PIX_FMT_P016` = `AV_PIX_FMT_P016LE` (169).
pub const AV_PIX_FMT_P016: i32 = 169;
/// `AV_PIX_FMT_P210` = `AV_PIX_FMT_P210LE` (198).
pub const AV_PIX_FMT_P210: i32 = 198;
/// `AV_PIX_FMT_P212` = `AV_PIX_FMT_P212LE` (222).
pub const AV_PIX_FMT_P212: i32 = 222;
/// `AV_PIX_FMT_P216` = `AV_PIX_FMT_P216LE` (202).
pub const AV_PIX_FMT_P216: i32 = 202;
/// `AV_PIX_FMT_P410` = `AV_PIX_FMT_P410LE` (200).
pub const AV_PIX_FMT_P410: i32 = 200;
/// `AV_PIX_FMT_P412` = `AV_PIX_FMT_P412LE` (224).
pub const AV_PIX_FMT_P412: i32 = 224;
/// `AV_PIX_FMT_P416` = `AV_PIX_FMT_P416LE` (204).
pub const AV_PIX_FMT_P416: i32 = 204;
/// `AV_PIX_FMT_YUV420P10` = `AV_PIX_FMT_YUV420P10LE` (62).
pub const AV_PIX_FMT_YUV420P10: i32 = 62;
/// `AV_PIX_FMT_YUV422P10` = `AV_PIX_FMT_YUV422P10LE` (64).
pub const AV_PIX_FMT_YUV422P10: i32 = 64;
/// `AV_PIX_FMT_YUV444P10` = `AV_PIX_FMT_YUV444P10LE` (68).
pub const AV_PIX_FMT_YUV444P10: i32 = 68;
/// `AV_PIX_FMT_YUV444P10MSB` = `AV_PIX_FMT_YUV444P10MSBLE` (259).
pub const AV_PIX_FMT_YUV444P10MSB: i32 = 259;
/// `AV_PIX_FMT_YUV444P12MSB` = `AV_PIX_FMT_YUV444P12MSBLE` (261).
pub const AV_PIX_FMT_YUV444P12MSB: i32 = 261;
/// `AV_PIX_FMT_YUV444P16` = `AV_PIX_FMT_YUV444P16LE` (49).
pub const AV_PIX_FMT_YUV444P16: i32 = 49;
/// `AV_PIX_FMT_0RGB32` = `AV_PIX_FMT_BGR0` (121).
pub const AV_PIX_FMT_0RGB32: i32 = 121;
/// `AV_PIX_FMT_0BGR32` = `AV_PIX_FMT_RGB0` (119).
pub const AV_PIX_FMT_0BGR32: i32 = 119;
/// `AV_PIX_FMT_RGB32` = `AV_PIX_FMT_BGRA` (28).
pub const AV_PIX_FMT_RGB32: i32 = 28;
/// `AV_PIX_FMT_BGR32` = `AV_PIX_FMT_RGBA` (26).
pub const AV_PIX_FMT_BGR32: i32 = 26;

// ======================================================================
// hwcontext_cuda.h — device context creation flags
// ======================================================================

/// `AV_CUDA_USE_PRIMARY_CONTEXT` (1 << 0).
pub const AV_CUDA_USE_PRIMARY_CONTEXT: i32 = 1 << 0;
/// `AV_CUDA_USE_CURRENT_CONTEXT` (1 << 1).
pub const AV_CUDA_USE_CURRENT_CONTEXT: i32 = 1 << 1;

// ======================================================================
// Build-time configuration (config.h #if values; see module docs)
// ======================================================================

/// `CONFIG_VULKAN` — the Vulkan source-device derive branch is compiled in.
pub const CONFIG_VULKAN: i32 = 1;
/// `HAVE_FFNVCODEC_CUARRAY` — `AV_PIX_FMT_CUARRAY` / `cuArrayGetPlane` /
/// `cuArray3DGetDescriptor` support is compiled in.
pub const HAVE_FFNVCODEC_CUARRAY: i32 = 1;
/// `HAVE_CUDAFUNCTIONS_CUMEMHOSTALLOC` — `cuMemHostAlloc` / `cuMemFreeHost`
/// (page-locked transfer buffers) are compiled in.
pub const HAVE_CUDAFUNCTIONS_CUMEMHOSTALLOC: i32 = 1;

// ======================================================================
// compat/cuda/dynlink_loader.h + ffnvcodec/dynlink_cuda.h — driver model
// ======================================================================

/// `CUdevice` (C `int`).
pub type CUdevice = i32;
/// `CUdeviceptr` (C `unsigned long long` on 64-bit hosts).
pub type CUdeviceptr = u64;
/// `CUarray` (C `struct CUarray_st *`).
pub type CUarray = usize;
/// `CUcontext` (C `struct CUctx_st *`).
pub type CUcontext = usize;
/// `CUstream` (C `struct CUstream_st *`).
pub type CUstream = usize;
/// `CUresult` (C `enum cudaError_enum`).
pub type CUresult = i32;
/// `CUarray_format` (C `enum CUarray_format_enum`).
pub type CUarray_format = i32;
/// `CUmemorytype` (C `enum CUmemorytype_enum`).
pub type CUmemorytype = i32;
/// `CUdevice_attribute` (C `enum CUdevice_attribute_enum`).
pub type CUdevice_attribute = i32;

/// `CUDA_SUCCESS` (0).
pub const CUDA_SUCCESS: CUresult = 0;
/// `CUDA_ERROR_INVALID_VALUE` (1).
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;

/// `CU_CTX_SCHED_BLOCKING_SYNC` (4).
pub const CU_CTX_SCHED_BLOCKING_SYNC: u32 = 4;
/// `CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT` (14).
pub const CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT: CUdevice_attribute = 14;

/// `CU_AD_FORMAT_UNSIGNED_INT8` (0x01).
pub const CU_AD_FORMAT_UNSIGNED_INT8: CUarray_format = 0x01;
/// `CU_AD_FORMAT_UNSIGNED_INT16` (0x02).
pub const CU_AD_FORMAT_UNSIGNED_INT16: CUarray_format = 0x02;
/// `CU_AD_FORMAT_UNSIGNED_INT32` (0x03).
pub const CU_AD_FORMAT_UNSIGNED_INT32: CUarray_format = 0x03;
/// `CU_AD_FORMAT_SIGNED_INT8` (0x08).
pub const CU_AD_FORMAT_SIGNED_INT8: CUarray_format = 0x08;
/// `CU_AD_FORMAT_SIGNED_INT16` (0x09).
pub const CU_AD_FORMAT_SIGNED_INT16: CUarray_format = 0x09;
/// `CU_AD_FORMAT_SIGNED_INT32` (0x0a).
pub const CU_AD_FORMAT_SIGNED_INT32: CUarray_format = 0x0a;
/// `CU_AD_FORMAT_HALF` (0x10).
pub const CU_AD_FORMAT_HALF: CUarray_format = 0x10;
/// `CU_AD_FORMAT_FLOAT` (0x20).
pub const CU_AD_FORMAT_FLOAT: CUarray_format = 0x20;
/// `CU_AD_FORMAT_NV12` (0xb0).
pub const CU_AD_FORMAT_NV12: CUarray_format = 0xb0;
/// `CU_AD_FORMAT_P016` (0xa1).
pub const CU_AD_FORMAT_P016: CUarray_format = 0xa1;
/// `CU_AD_FORMAT_NV16` (0xa2).
pub const CU_AD_FORMAT_NV16: CUarray_format = 0xa2;
/// `CU_AD_FORMAT_P216` (0xa4).
pub const CU_AD_FORMAT_P216: CUarray_format = 0xa4;
/// `CU_AD_FORMAT_YUV444_8BIT_SEMIPLANAR` (0xb4).
pub const CU_AD_FORMAT_YUV444_8BIT_SEMIPLANAR: CUarray_format = 0xb4;
/// `CU_AD_FORMAT_YUV444_16BIT_SEMIPLANAR` (0xb5).
pub const CU_AD_FORMAT_YUV444_16BIT_SEMIPLANAR: CUarray_format = 0xb5;
/// `CU_AD_FORMAT_UINT8_PLANAR_420` (0x59).
pub const CU_AD_FORMAT_UINT8_PLANAR_420: CUarray_format = 0x59;
/// `CU_AD_FORMAT_UINT16_PLANAR_420` (0x5a).
pub const CU_AD_FORMAT_UINT16_PLANAR_420: CUarray_format = 0x5a;
/// `CU_AD_FORMAT_UINT8_PLANAR_422` (0x5b).
pub const CU_AD_FORMAT_UINT8_PLANAR_422: CUarray_format = 0x5b;
/// `CU_AD_FORMAT_UINT16_PLANAR_422` (0x5c).
pub const CU_AD_FORMAT_UINT16_PLANAR_422: CUarray_format = 0x5c;
/// `CU_AD_FORMAT_UINT8_PLANAR_444` (0x5d).
pub const CU_AD_FORMAT_UINT8_PLANAR_444: CUarray_format = 0x5d;
/// `CU_AD_FORMAT_UINT16_PLANAR_444` (0x5e).
pub const CU_AD_FORMAT_UINT16_PLANAR_444: CUarray_format = 0x5e;

/// `CU_MEMORYTYPE_HOST` (1).
pub const CU_MEMORYTYPE_HOST: CUmemorytype = 1;
/// `CU_MEMORYTYPE_DEVICE` (2).
pub const CU_MEMORYTYPE_DEVICE: CUmemorytype = 2;
/// `CU_MEMORYTYPE_ARRAY` (3).
pub const CU_MEMORYTYPE_ARRAY: CUmemorytype = 3;

/// `CUDA_ARRAY3D_SURFACE_LDST` (0x02).
pub const CUDA_ARRAY3D_SURFACE_LDST: u32 = 0x02;
/// `CUDA_ARRAY3D_VIDEO_ENCODE_DECODE` (0x100).
pub const CUDA_ARRAY3D_VIDEO_ENCODE_DECODE: u32 = 0x100;

/// `CUuuid` (dynlink_cuda.h): `char bytes[16]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CUuuid {
    /// `char bytes[16]`.
    pub bytes: [u8; 16],
}

/// `CUDA_ARRAY3D_DESCRIPTOR` (dynlink_cuda.h).
///
/// C field order: `size_t Width, Height, Depth; CUarray_format Format;
/// unsigned int NumChannels; unsigned int Flags;`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CUDA_ARRAY3D_DESCRIPTOR {
    /// `size_t Width`.
    pub width: usize,
    /// `size_t Height`.
    pub height: usize,
    /// `size_t Depth`.
    pub depth: usize,
    /// `CUarray_format Format`.
    pub format: CUarray_format,
    /// `unsigned int NumChannels`.
    pub num_channels: u32,
    /// `unsigned int Flags`.
    pub flags: u32,
}

/// `CUDA_MEMCPY2D` (dynlink_cuda.h), field-for-field.
///
/// The C `const void *srcHost` / `void *dstHost` are modelled as `usize`
/// integer handles (deviation 3): for software planes the value is the
/// plane's byte offset, for CUDA planes the device/array handle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CUDA_MEMCPY2D {
    /// `size_t srcXInBytes`.
    pub src_x_in_bytes: usize,
    /// `size_t srcY`.
    pub src_y: usize,
    /// `CUmemorytype srcMemoryType`.
    pub src_memory_type: CUmemorytype,
    /// `const void *srcHost`.
    pub src_host: usize,
    /// `CUdeviceptr srcDevice`.
    pub src_device: CUdeviceptr,
    /// `CUarray srcArray`.
    pub src_array: CUarray,
    /// `size_t srcPitch`.
    pub src_pitch: usize,
    /// `size_t dstXInBytes`.
    pub dst_x_in_bytes: usize,
    /// `size_t dstY`.
    pub dst_y: usize,
    /// `CUmemorytype dstMemoryType`.
    pub dst_memory_type: CUmemorytype,
    /// `void *dstHost`.
    pub dst_host: usize,
    /// `CUdeviceptr dstDevice`.
    pub dst_device: CUdeviceptr,
    /// `CUarray dstArray`.
    pub dst_array: CUarray,
    /// `size_t dstPitch`.
    pub dst_pitch: usize,
    /// `size_t WidthInBytes`.
    pub width_in_bytes: usize,
    /// `size_t Height`.
    pub height: usize,
}

/// The CUDA driver entry points `hwcontext_cuda.c` uses, modelled as a safe
/// trait (deviation 2).  Every method takes `&self`: no CU entry point
/// mutates the vtable, and the trait object must be `Send + Sync` to ride in
/// `AVBufferOpaque`.  Implementations record calls through interior
/// mutability (a `Mutex`, not a `RefCell`, for `Sync`).
///
/// The C signatures are reproduced one-for-one; output pointer parameters
/// become `&mut ..` and `void *` host memory becomes `Option<Vec<u8>>` /
/// `Vec<u8>` (the allocation is owned by the caller's buffer).
pub trait CudaFunctions: Send + Sync {
    /// `CUresult cuInit(unsigned int Flags)`.
    fn cu_init(&self, flags: u32) -> CUresult;
    /// `CUresult cuDeviceGetCount(int *count)`.
    fn cu_device_get_count(&self, count: &mut i32) -> CUresult;
    /// `CUresult cuDeviceGet(CUdevice *device, int ordinal)`.
    fn cu_device_get(&self, device: &mut CUdevice, ordinal: i32) -> CUresult;
    /// `CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev)`.
    fn cu_device_get_attribute(
        &self,
        pi: &mut i32,
        attrib: CUdevice_attribute,
        dev: CUdevice,
    ) -> CUresult;
    /// `CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev)`.
    fn cu_device_get_uuid(&self, uuid: &mut CUuuid, dev: CUdevice) -> CUresult;
    /// `CUresult cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev)`.
    fn cu_ctx_create(&self, pctx: &mut CUcontext, flags: u32, dev: CUdevice) -> CUresult;
    /// `CUresult cuCtxDestroy(CUcontext ctx)`.
    fn cu_ctx_destroy(&self, ctx: CUcontext) -> CUresult;
    /// `CUresult cuCtxGetCurrent(CUcontext *pctx)`.
    fn cu_ctx_get_current(&self, pctx: &mut CUcontext) -> CUresult;
    /// `CUresult cuCtxPushCurrent(CUcontext ctx)`.
    fn cu_ctx_push_current(&self, ctx: CUcontext) -> CUresult;
    /// `CUresult cuCtxPopCurrent(CUcontext *pctx)`.
    fn cu_ctx_pop_current(&self, pctx: &mut CUcontext) -> CUresult;
    /// `CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev)`.
    fn cu_device_primary_ctx_retain(&self, pctx: &mut CUcontext, dev: CUdevice) -> CUresult;
    /// `CUresult cuDevicePrimaryCtxRelease(CUdevice dev)`.
    fn cu_device_primary_ctx_release(&self, dev: CUdevice) -> CUresult;
    /// `CUresult cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags)`.
    fn cu_device_primary_ctx_set_flags(&self, dev: CUdevice, flags: u32) -> CUresult;
    /// `CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active)`.
    fn cu_device_primary_ctx_get_state(
        &self,
        dev: CUdevice,
        flags: &mut u32,
        active: &mut i32,
    ) -> CUresult;
    /// `CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize)`.
    fn cu_mem_alloc(&self, dptr: &mut CUdeviceptr, bytesize: usize) -> CUresult;
    /// `CUresult cuMemFree(CUdeviceptr dptr)`.
    fn cu_mem_free(&self, dptr: CUdeviceptr) -> CUresult;
    /// `CUresult cuMemHostAlloc(void **pp, size_t bytesize, unsigned int flags)`.
    ///
    /// The C `void **pp` becomes `&mut Option<Vec<u8>>`: the implementation
    /// allocates the page-locked block (a zeroed `Vec` of `bytesize` bytes
    /// in the mock).
    fn cu_mem_host_alloc(&self, pp: &mut Option<Vec<u8>>, bytesize: usize, flags: u32) -> CUresult;
    /// `CUresult cuMemFreeHost(void *p)`.
    ///
    /// The C `void *p` becomes the owned `Vec<u8>` (the block is released by
    /// dropping it).
    fn cu_mem_free_host(&self, p: Vec<u8>) -> CUresult;
    /// `CUresult cuArray3DCreate(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray)`.
    fn cu_array_3d_create(
        &self,
        p_handle: &mut CUarray,
        p_allocate_array: &CUDA_ARRAY3D_DESCRIPTOR,
    ) -> CUresult;
    /// `CUresult cuArrayDestroy(CUarray hArray)`.
    fn cu_array_destroy(&self, h_array: CUarray) -> CUresult;
    /// `CUresult cuArrayGetPlane(CUarray *pPlaneArray, CUarray hArray, unsigned int planeIdx)`.
    fn cu_array_get_plane(
        &self,
        p_plane_array: &mut CUarray,
        h_array: CUarray,
        plane_idx: u32,
    ) -> CUresult;
    /// `CUresult cuArray3DGetDescriptor(CUDA_ARRAY3D_DESCRIPTOR *pArrayDescriptor, CUarray hArray)`.
    fn cu_array_3d_get_descriptor(
        &self,
        p_array_descriptor: &mut CUDA_ARRAY3D_DESCRIPTOR,
        h_array: CUarray,
    ) -> CUresult;
    /// `CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D *pCopy, CUstream hStream)`.
    fn cu_memcpy_2d_async(&self, p_copy: &CUDA_MEMCPY2D, h_stream: CUstream) -> CUresult;
    /// `CUresult cuStreamSynchronize(CUstream hStream)`.
    fn cu_stream_synchronize(&self, h_stream: CUstream) -> CUresult;
    /// `CUresult cuGetErrorName(CUresult error, const char **pstr)`.
    ///
    /// The C out-parameter becomes the return value (`None` = NULL).
    fn cu_get_error_name(&self, error: CUresult) -> Option<&'static str>;
    /// `CUresult cuGetErrorString(CUresult error, const char **pstr)`.
    fn cu_get_error_string(&self, error: CUresult) -> Option<&'static str>;
    /// Whether `cuArrayGetPlane` is available (C: `!cu->cuArrayGetPlane`).
    ///
    /// `cuArrayGetPlane` is loaded with `LOAD_SYMBOL_OPT` in the C dynlink
    /// loader, so old drivers may not have it; [`cuda_frames_init`] checks
    /// this before accepting `AV_PIX_FMT_CUARRAY`.  Default `true`.
    fn cu_array_get_plane_available(&self) -> bool {
        true
    }
}

// ======================================================================
// hwcontext_cuda.h — public structs
// ======================================================================

/// `AVCUDADeviceContext` (hwcontext_cuda.h): the public, user-filled device
/// context.  `AVHWDeviceContext.hwctx` points at a [`CUDADeviceContext`]
/// whose first member is this struct.
///
/// C also has an `AVCUDADeviceContextInternal *internal` pointer; it is
/// modelled by [`CUDADeviceContext::internal`] (deviation 9).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVCUDADeviceContext {
    /// `CUcontext cuda_ctx`.
    pub cuda_ctx: CUcontext,
    /// `CUstream stream`.
    pub stream: CUstream,
}

/// `AVCUDADeviceContextInternal` (hwcontext_cuda_internal.h).
#[derive(Default)]
pub struct AVCUDADeviceContextInternal {
    /// `CudaFunctions *cuda_dl` — the injected driver (deviation 1/9).
    pub cuda_dl: Option<Arc<dyn CudaFunctions>>,
    /// `int is_allocated`.
    pub is_allocated: i32,
    /// `CUdevice cuda_device`.
    pub cuda_device: CUdevice,
    /// `int flags`.
    pub flags: i32,
}

/// `CUDADeviceContext` (hwcontext_cuda.c): `AVCUDADeviceContext p` plus the
/// embedded internal state.
#[derive(Default)]
pub struct CUDADeviceContext {
    /// `AVCUDADeviceContext p`.
    pub p: AVCUDADeviceContext,
    /// C `AVCUDADeviceContextInternal internal` + `p.internal = &internal`.
    ///
    /// `None` models the C NULL `p.internal` (before [`cuda_device_init`] /
    /// after [`cuda_device_uninit`]); the C code only dereferences
    /// `p.internal` after checking it is non-NULL.
    pub internal: Option<AVCUDADeviceContextInternal>,
}

impl std::fmt::Debug for AVCUDADeviceContextInternal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVCUDADeviceContextInternal")
            .field("cuda_dl", &self.cuda_dl.is_some())
            .field("is_allocated", &self.is_allocated)
            .field("cuda_device", &self.cuda_device)
            .field("flags", &self.flags)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for CUDADeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CUDADeviceContext")
            .field("p", &self.p)
            .field("internal", &self.internal)
            .finish_non_exhaustive()
    }
}

/// `AVCUDAArrayFrameDescriptor` (hwcontext_cuda.h): the pool buffer payload
/// for `AV_PIX_FMT_CUARRAY` frames.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVCUDAArrayFrameDescriptor {
    /// `CUarray array`.
    pub array: CUarray,
    /// `intptr_t index`.
    pub index: isize,
}

/// `AVCUDAFramesContext` (hwcontext_cuda.h): the public frame context.
#[derive(Debug, Default)]
pub struct AVCUDAFramesContext {
    /// `CUDA_ARRAY3D_DESCRIPTOR cuarray_desc`.
    pub cuarray_desc: CUDA_ARRAY3D_DESCRIPTOR,
    /// `int cuarray_num_surfaces`.
    pub cuarray_num_surfaces: i32,
    /// `CUarray *cuarray_surfaces` (C NULL when unused = empty `Vec`).
    pub cuarray_surfaces: Vec<CUarray>,
}

/// `CUDAFramesContext` (hwcontext_cuda.c): `AVCUDAFramesContext p` plus the
/// private fields.
#[derive(Debug, Default)]
pub struct CUDAFramesContext {
    /// `AVCUDAFramesContext p`.
    pub p: AVCUDAFramesContext,
    /// `int shift_width`.
    pub shift_width: i32,
    /// `int shift_height`.
    pub shift_height: i32,
    /// `int tex_alignment`.
    pub tex_alignment: i32,
    /// `int cuarray_num_surfaces_used` — `Arc<AtomicI32>` because the pool
    /// allocator increments it (deviation 6).
    pub cuarray_num_surfaces_used: Arc<AtomicI32>,
}

/// `AVCUDAHWConfig` (hwcontext_cuda.h): the HW-specific configuration for
/// [`cuda_frames_get_constraints`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVCUDAHWConfig {
    /// `enum AVPixelFormat hw_format`.
    pub hw_format: i32,
}

// ======================================================================
// hwcontext.h / hwcontext_internal.h — context shells
// ======================================================================

/// `AVHWDeviceContext` (hwcontext.h).
///
/// The C struct is reference-counted through an `AVBufferRef`; this port
/// hands out the plain struct and the caller shares it with
/// `Arc<AVHWDeviceContext>` (the device is immutable after
/// [`cuda_device_init`], matching the C contract).  `av_class` is set by
/// `av_hwdevice_ctx_alloc` in C (the `hwdevice_ctx_class` of hwcontext.c);
/// it is `None` here (deviation 10).
pub struct AVHWDeviceContext {
    /// `const AVClass *av_class`.
    pub av_class: Option<Arc<AVClass>>,
    /// `enum AVHWDeviceType type`.
    pub type_: AVHWDeviceType,
    /// `void *hwctx` — the format-specific context ([`CUDADeviceContext`]).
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

/// The transfer-pool cache (C `FFHWFramesContext::transfer_pool` +
/// `transfer_pool_size` guarded by `transfer_pool_lock`; merged into one
/// Mutex, deviation 7).
#[derive(Debug, Default)]
pub struct TransferPoolState {
    /// C `transfer_pool`.
    pub pool: Option<AVBufferPool>,
    /// C `transfer_pool_size`.
    pub size: usize,
}

/// `AVHWFramesContext` (hwcontext.h) plus the `FFHWFramesContext` fields
/// that the C core keeps in the prefixed struct (`pool_internal`,
/// `transfer_pool`), exposed here because hwcontext.c is not ported.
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
    /// `void *hwctx` — the format-specific context ([`CUDAFramesContext`]).
    pub hwctx: Option<Box<dyn Any + Send + Sync>>,
    /// `void (*free)(struct AVHWFramesContext *ctx)`.
    pub free: Option<fn(&mut AVHWFramesContext)>,
    /// `void *user_opaque`.
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
    /// `AVBufferPool *pool` (user-provided or adopted from `pool_internal`).
    pub pool: Option<Arc<AVBufferPool>>,
    /// `FFHWFramesContext::pool_internal` (backend-created pool).
    pub pool_internal: Option<Arc<AVBufferPool>>,
    /// C `transfer_pool` + `transfer_pool_size` + `transfer_pool_lock`
    /// (deviation 7).
    pub transfer_pool: Mutex<TransferPoolState>,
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
            transfer_pool: Mutex::new(TransferPoolState::default()),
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

/// `HWContextType` (hwcontext_internal.h) — the backend descriptor.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::type_complexity)] // the C function-pointer fields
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
    /// `int (*device_derive)(AVHWDeviceContext *, AVHWDeviceContext *, AVDictionary *, int)`.
    pub device_derive: Option<fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32>,
    /// `int (*device_init)(AVHWDeviceContext *)`.
    pub device_init: Option<fn(&mut AVHWDeviceContext) -> i32>,
    /// `void (*device_uninit)(AVHWDeviceContext *)`.
    pub device_uninit: Option<fn(&mut AVHWDeviceContext)>,
    /// `int (*frames_get_constraints)(AVHWDeviceContext *, const void *, AVHWFramesConstraints *)`.
    pub frames_get_constraints: Option<
        fn(&mut AVHWDeviceContext, Option<&AVCUDAHWConfig>, &mut AVHWFramesConstraints) -> i32,
    >,
    /// `int (*frames_init)(AVHWFramesContext *)`.
    pub frames_init: Option<fn(&mut AVHWFramesContext) -> i32>,
    /// `void (*frames_uninit)(AVHWFramesContext *)`.
    pub frames_uninit: Option<fn(&mut AVHWFramesContext)>,
    /// `int (*frames_get_buffer)(AVHWFramesContext *, AVFrame *)`.
    pub frames_get_buffer: Option<fn(&mut AVHWFramesContext, &mut AVFrame) -> i32>,
    /// `AVBufferRef *(*transfer_buffer_alloc)(void *device_ref, size_t size)`.
    ///
    /// The C `void *device_ref` is the device `AVBufferRef *`; modelled as
    /// the typed `&Arc<AVHWDeviceContext>` (a `*mut c_void` could not be
    /// cast back without `unsafe` in this crate).
    pub transfer_buffer_alloc: Option<fn(&Arc<AVHWDeviceContext>, usize) -> Option<AVBufferRef>>,
    /// `int (*transfer_get_formats)(AVHWFramesContext *, enum AVHWFrameTransferDirection, enum AVPixelFormat **)`.
    pub transfer_get_formats: Option<
        fn(&mut AVHWFramesContext, AVHWFrameTransferDirection, &mut Option<Vec<i32>>) -> i32,
    >,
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

// ======================================================================
// Vulkan subset for cuda_device_derive (hwcontext_vulkan.h / vulkan_core.h)
// ======================================================================

/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES` (1000071004).
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: i32 = 1000071004;
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2` (1000059001).
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: i32 = 1000059001;

/// `VkPhysicalDeviceIDProperties` (vulkan_core.h) — the POD subset the CUDA
/// derive reads.  C zero-initialises the whole struct except `sType`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceIDProperties {
    /// `VkStructureType sType`.
    pub s_type: i32,
    /// `uint8_t deviceUUID[VK_UUID_SIZE]`.
    pub device_uuid: [u8; 16],
    /// `uint8_t deviceLUID[LUID_SIZE]`.
    pub device_luid: [u8; 8],
    /// `uint32_t deviceNodeMask`.
    pub device_node_mask: u32,
    /// `VkBool32 deviceLUIDValid`.
    pub device_luid_valid: u32,
}

/// `VkPhysicalDeviceProperties2` (vulkan_core.h) — the POD subset.  C
/// `void *pNext` points at a [`VkPhysicalDeviceIDProperties`]; modelled as a
/// typed `Option<Box<..>>` (deviation 12).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkPhysicalDeviceProperties2 {
    /// `VkStructureType sType`.
    pub s_type: i32,
    /// C `const void *pNext` -> `VkPhysicalDeviceIDProperties`.
    pub id_properties: Option<Box<VkPhysicalDeviceIDProperties>>,
}

/// `AVVulkanDeviceContext` (hwcontext_vulkan.h) — the subset
/// [`cuda_device_derive`] reads from a Vulkan source device.
///
/// C fetches `vkGetPhysicalDeviceProperties2` through
/// `get_proc_addr(inst, name)` and calls the untyped pointer; Rust models
/// the one entry point as a typed callback (deviation 12).
#[derive(Debug, Clone, Copy, Default)]
pub struct AVVulkanDeviceContext {
    /// `void *inst` (VkInstance).
    pub inst: usize,
    /// `void *phys_dev` (VkPhysicalDevice).
    pub phys_dev: usize,
    /// Typed stand-in for
    /// `get_proc_addr(inst, "vkGetPhysicalDeviceProperties2")`.
    pub get_physical_device_properties2: Option<fn(usize, &mut VkPhysicalDeviceProperties2)>,
}

// ======================================================================
// Pool / buffer opaques (C passes the context pointers directly; see
// deviations 4, 6, 8)
// ======================================================================

/// Shared, immutable-after-init device state needed by pool/buffer
/// destructors (C: the raw `AVHWDeviceContext *` / `AVCUDADeviceContext *`
/// pointers the C free callbacks reach through `ctx->device_ctx->hwctx`).
#[derive(Clone)]
pub struct CudaDeviceRef {
    /// `hwctx->cuda_ctx`.
    pub cuda_ctx: CUcontext,
    /// `hwctx->internal->cuda_dl`.
    pub cuda_dl: Arc<dyn CudaFunctions>,
}

/// Pool opaque snapshot (deviation 8): the fields [`cuda_pool_alloc`] reads
/// through the C `AVHWFramesContext *` / `CUDAFramesContext *` opaque.
#[derive(Clone)]
pub struct CudaPoolOpaque {
    /// `ctx->format`.
    pub format: i32,
    /// The device state (`ctx->device_ctx->hwctx`).
    pub device: CudaDeviceRef,
    /// `priv->p.cuarray_desc`.
    pub cuarray_desc: CUDA_ARRAY3D_DESCRIPTOR,
    /// `priv->p.cuarray_num_surfaces`.
    pub cuarray_num_surfaces: i32,
    /// `priv->p.cuarray_surfaces`.
    pub cuarray_surfaces: Vec<CUarray>,
    /// `priv->cuarray_num_surfaces_used` (shared counter, deviation 6).
    pub cuarray_num_surfaces_used: Arc<AtomicI32>,
}

/// Buffer opaque: what [`cuda_buffer_free`] needs to release a pool buffer.
struct CudaBufferOpaque {
    /// `ctx->format`.
    format: i32,
    /// The device state.
    device: CudaDeviceRef,
    /// C: the buffer data pointer value (`(CUdeviceptr)data`).
    device_ptr: CUdeviceptr,
}

/// Transfer-pool opaque: the device reference plus the backend allocator
/// (C: `av_buffer_pool_init2(size, device_ref, hw_type->transfer_buffer_alloc,
/// transfer_pool_free)`).
struct CudaTransferPoolOpaque {
    device_ref: Arc<AVHWDeviceContext>,
    backend: fn(&Arc<AVHWDeviceContext>, usize) -> Option<AVBufferRef>,
}

/// `av_hwframe_get_transfer_buffer` opaque: an `Arc` clone of the frames
/// context (C: `hwframe_ctx->data`, the `FFHWFramesContext *`).
struct CudaTransferBufferOpaque {
    ctx: Arc<AVHWFramesContext>,
}

/// Owner of a CUDA frame's device allocation (deviations 4/5), carried in
/// `AVFrame.opaque`.
#[derive(Debug, Clone, Default)]
pub struct CudaFrameOwner {
    /// The pool buffer owning the device allocation (C: `frame->buf[0]`).
    pub pool_buf: Option<AVBufferRef>,
    /// The frames context the frame was allocated from (C:
    /// `frame->hw_frames_ctx`).
    pub hw_frames_ctx: Option<Arc<AVHWFramesContext>>,
}

/// Downcast helpers for the `void *hwctx` fields (C casts without checking;
/// a mismatch is UB there and a panic here).
fn device_priv(ctx: &AVHWDeviceContext) -> &CUDADeviceContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_ref::<CUDADeviceContext>()
        .expect("hwctx must be a CUDADeviceContext")
}

fn device_priv_mut(ctx: &mut AVHWDeviceContext) -> &mut CUDADeviceContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_mut::<CUDADeviceContext>()
        .expect("hwctx must be a CUDADeviceContext")
}

fn frames_priv(ctx: &AVHWFramesContext) -> &CUDAFramesContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_ref::<CUDAFramesContext>()
        .expect("hwctx must be a CUDAFramesContext")
}

fn frames_priv_mut(ctx: &mut AVHWFramesContext) -> &mut CUDAFramesContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_mut::<CUDAFramesContext>()
        .expect("hwctx must be a CUDAFramesContext")
}

/// The device context of a frames context (C: `ctx->device_ctx->hwctx`).
fn frames_device_priv(ctx: &AVHWFramesContext) -> &CUDADeviceContext {
    let device = ctx
        .device_ctx
        .as_ref()
        .expect("AVHWFramesContext.device_ctx must be set");
    device_priv(device)
}

// ======================================================================
// Small helpers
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

/// C `strtol(s, NULL, base)` (64-bit `long`; the callers truncate the result
/// to `int`).  Returns `i64::MAX` / `i64::MIN` on overflow like `strtol`
/// with `errno = ERANGE`.  `base == 0` auto-detects `0x` / `0` prefixes.
fn strtol(s: &str, base: u32) -> i64 {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut radix = base;
    if radix == 0 {
        if i + 1 < b.len() && b[i] == b'0' && (b[i + 1] == b'x' || b[i + 1] == b'X') {
            radix = 16;
            i += 2;
        } else if i < b.len() && b[i] == b'0' {
            radix = 8;
            i += 1;
        } else {
            radix = 10;
        }
    }
    let mut val: i64 = 0;
    let mut overflow = false;
    let mut any = false;
    while i < b.len() {
        let d = match b[i] {
            c @ b'0'..=b'9' => u32::from(c - b'0'),
            c @ b'a'..=b'z' => u32::from(c - b'a') + 10,
            c @ b'A'..=b'Z' => u32::from(c - b'A') + 10,
            _ => break,
        };
        if d >= radix {
            break;
        }
        any = true;
        match val
            .checked_mul(i64::from(radix))
            .and_then(|v| v.checked_add(i64::from(d)))
        {
            Some(v) => val = v,
            None => overflow = true,
        }
        i += 1;
    }
    if !any {
        return 0;
    }
    if overflow {
        return if neg { i64::MIN } else { i64::MAX };
    }
    if neg { -val } else { val }
}

/// `ff_cuda_cuarray_elem_size` (hwcontext_cuda_internal.h): the element
/// size in bytes for a `CUarray_format`, or 0 for unknown.
pub fn ff_cuda_cuarray_elem_size(fmt: CUarray_format) -> i32 {
    match fmt {
        CU_AD_FORMAT_UNSIGNED_INT8 | CU_AD_FORMAT_SIGNED_INT8 => 1,
        CU_AD_FORMAT_UNSIGNED_INT16 | CU_AD_FORMAT_SIGNED_INT16 | CU_AD_FORMAT_HALF => 2,
        CU_AD_FORMAT_UNSIGNED_INT32 | CU_AD_FORMAT_SIGNED_INT32 | CU_AD_FORMAT_FLOAT => 4,
        _ => 0,
    }
}

/// `ff_cuda_check` (cuda_check.h) + the `CHECK_CU` / `FF_CUDA_CHECK_DL`
/// macros.  `func` is the exact C source expression text (the C `#x`
/// stringize of the macro argument), so the log output is bit-identical.
///
/// Returns 0 on `CUDA_SUCCESS`, `AVERROR_EXTERNAL` otherwise (after logging
/// `Calling <func>`, `<func> failed`, ` -> <name>: <string>`, `\n`).
fn check_cu(cu: &dyn CudaFunctions, err: CUresult, func: &str) -> i32 {
    av_log(None, AV_LOG_TRACE, &format!("Calling {func}\n"));
    if err == CUDA_SUCCESS {
        return 0;
    }
    let err_name = cu.cu_get_error_name(err);
    let err_string = cu.cu_get_error_string(err);
    av_log(None, AV_LOG_ERROR, &format!("{func} failed"));
    if let (Some(name), Some(string)) = (err_name, err_string) {
        av_log(None, AV_LOG_ERROR, &format!(" -> {name}: {string}"));
    }
    av_log(None, AV_LOG_ERROR, "\n");
    AVERROR_EXTERNAL
}

/// `cuda_load_functions` (ffnvcodec/dynlink_loader.h).
///
/// The C loader `dlopen`s the CUDA driver library and resolves ~100 symbols
/// with `LOAD_SYMBOL` / `LOAD_SYMBOL_OPT`.  This crate forbids `unsafe`, so
/// the dynamic loader cannot be ported: the function always fails with `-1`
/// (the C `GENERIC_LOAD_FUNC_FINALE` failure return) after logging the
/// library-load failure.  Inject a driver by pre-filling
/// `AVCUDADeviceContextInternal.cuda_dl` (deviation 1).
pub fn cuda_load_functions(
    cuda_dl: &mut Option<Arc<dyn CudaFunctions>>,
    _log_ctx: Option<&OptObject>,
) -> i32 {
    let lib = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
    av_log(None, AV_LOG_ERROR, &format!("Cannot load {lib}\n"));
    *cuda_dl = None;
    -1
}

/// `cuda_free_functions` (ffnvcodec/dynlink_loader.h): the C `GENERIC_FREE_FUNC`
/// drops the `CudaFunctions` allocation; the `Arc` drop is the equivalent.
pub fn cuda_free_functions(cuda_dl: &mut Option<Arc<dyn CudaFunctions>>) {
    *cuda_dl = None;
}

// ======================================================================
// imgutils.c — local ports (not exported by crate::imgutils)
// ======================================================================

/// `av_image_check_size2(w, h, INT64_MAX, AV_PIX_FMT_NONE, 0, NULL)`
/// (imgutils.c), i.e. `av_image_check_size`.
fn av_image_check_size(w: u32, h: u32) -> i32 {
    let mut stride: i64 = match av_image_get_linesize(AV_PIX_FMT_NONE, w as i32, 0) {
        Ok(s) => i64::from(s),
        Err(_) => 0,
    };
    if stride <= 0 {
        stride = 8 * i64::from(w);
    }
    stride += 128 * 8;
    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i64::from(i32::MAX)
        || stride * (i64::from(h) + 128) >= i64::from(i32::MAX)
    {
        av_log(None, AV_LOG_ERROR, &format!("Picture size {w}x{h} is invalid\n"));
        return AVERROR_EINVAL;
    }
    0
}

/// `av_image_fill_pointers(data[4], pix_fmt, height, ptr, linesizes[4])`
/// (imgutils.c).  `ptr` is the buffer base as an integer handle (0 = NULL,
/// deviation 3); the returned data offsets are relative to it.
fn av_image_fill_pointers(
    data: &mut [usize; 4],
    pix_fmt: i32,
    height: i32,
    ptr: usize,
    linesizes: &[i32; 4],
) -> i32 {
    *data = [0usize; 4];
    let sizes = match av_image_fill_plane_sizes(pix_fmt, height, linesizes) {
        Ok(s) => s,
        Err(e) => return e.0,
    };
    let mut ret: i64 = 0;
    for s in sizes {
        if s > i64::from(INT_MAX) - ret {
            return AVERROR_EINVAL;
        }
        ret += s;
    }
    if ptr == 0 {
        return ret as i32;
    }
    data[0] = ptr;
    let mut i = 1usize;
    while i < 4 && sizes[i] != 0 {
        data[i] = data[i - 1].wrapping_add(sizes[i - 1] as usize);
        i += 1;
    }
    ret as i32
}

/// `av_image_fill_arrays(dst_data[4], dst_linesize[4], src, pix_fmt, width,
/// height, align)` (imgutils.c).
fn av_image_fill_arrays(
    dst_data: &mut [usize; 4],
    dst_linesize: &mut [i32; 4],
    src: usize,
    pix_fmt: i32,
    width: i32,
    height: i32,
    align: i32,
) -> i32 {
    let ret = av_image_check_size(width as u32, height as u32);
    if ret < 0 {
        return ret;
    }
    let linesizes = match av_image_fill_linesizes(pix_fmt, width) {
        Ok(l) => l,
        Err(e) => return e.0,
    };
    for i in 0..4 {
        dst_linesize[i] = ffalign(i64::from(linesizes[i]), i64::from(align)) as i32;
    }
    av_image_fill_pointers(dst_data, pix_fmt, height, src, dst_linesize)
}

/// `image_copy_plane` (imgutils.c, static): copy `bytewidth` bytes per row,
/// walking `src_linesize` / `dst_linesize` (negative = bottom-up).  The
/// slices are the whole backing buffers; `src_base` / `dst_base` are the
/// plane offsets.
#[allow(clippy::too_many_arguments)] // the C signature
fn image_copy_plane(
    dst: &mut [u8],
    dst_base: usize,
    dst_linesize: i64,
    src: &[u8],
    src_base: usize,
    src_linesize: i64,
    bytewidth: i64,
    height: i32,
) {
    if dst.is_empty() || src.is_empty() {
        return;
    }
    // av_assert0(FFABS(src_linesize) >= bytewidth);
    assert!(
        src_linesize.unsigned_abs() >= bytewidth.unsigned_abs(),
        "image_copy_plane: |src_linesize| < bytewidth"
    );
    // av_assert0(FFABS(dst_linesize) >= bytewidth);
    assert!(
        dst_linesize.unsigned_abs() >= bytewidth.unsigned_abs(),
        "image_copy_plane: |dst_linesize| < bytewidth"
    );
    for r in 0..i64::from(height) {
        let s = src_base as i64 + r * src_linesize;
        let d = dst_base as i64 + r * dst_linesize;
        let s = usize::try_from(s).expect("image_copy_plane: src offset out of range");
        let d = usize::try_from(d).expect("image_copy_plane: dst offset out of range");
        let bw = usize::try_from(bytewidth).expect("image_copy_plane: negative bytewidth");
        dst[d..d + bw].copy_from_slice(&src[s..s + bw]);
    }
}

/// Plane backing store: `(whole buffer bytes, plane i's first-row offset)`.
/// Mirrors `AVFrame::plane` / `plane_exists` for the two layouts (per-plane
/// `buf[i]` and the single-allocation `buf[0]`).
fn plane_backing(frame: &AVFrame, i: usize) -> Option<(&[u8], usize)> {
    if let Some(b) = frame.buf[i].as_ref() {
        return Some((b.as_slice(), frame.data_offset[i].min(b.len())));
    }
    if frame.nb_samples != 0 {
        return None;
    }
    let b = frame.buf[0].as_ref()?;
    if i == 0 || frame.data_offset[i] != 0 {
        return Some((b.as_slice(), frame.data_offset[i].min(b.len())));
    }
    None
}

fn plane_backing_mut(frame: &mut AVFrame, i: usize) -> Option<(&mut [u8], usize)> {
    if frame.buf[i].is_some() {
        let off = frame.data_offset[i];
        let b = frame.buf[i].as_mut().expect("checked above");
        let s = b.make_mut();
        let len = s.len();
        return Some((s, off.min(len)));
    }
    if frame.nb_samples != 0 || frame.buf[0].is_none() {
        return None;
    }
    if i != 0 && frame.data_offset[i] == 0 {
        return None;
    }
    let off = frame.data_offset[i];
    let b = frame.buf[0].as_mut().expect("checked above");
    let s = b.make_mut();
    let len = s.len();
    Some((s, off.min(len)))
}

/// `av_image_copy2` (imgutils.h static inline -> `av_image_copy` ->
/// `image_copy`), over the crate's `AVFrame` byte model.  `pix_fmt` is
/// `ctx->sw_format`; the planes come from `plane_backing`.
fn av_image_copy2(dst: &mut AVFrame, src: &AVFrame, pix_fmt: i32, width: i32, height: i32) {
    let desc: &PixDesc = match av_pix_fmt_desc_get(pix_fmt) {
        Some(d) => d,
        None => return,
    };
    if desc.flags & AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return;
    }
    if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
        // copy_plane(dst_data[0], ..., width, height)
        let dst_ls = i64::from(dst.linesize[0]);
        let src_ls = i64::from(src.linesize[0]);
        if let (Some((dst_b, dst_off)), Some((src_b, src_off))) =
            (plane_backing_mut(dst, 0), plane_backing(src, 0))
        {
            image_copy_plane(
                dst_b,
                dst_off,
                dst_ls,
                src_b,
                src_off,
                src_ls,
                i64::from(width),
                height,
            );
        }
        // memcpy(dst_data[1], src_data[1], 4*256)
        if let (Some((dst_b, dst_off)), Some((src_b, src_off))) =
            (plane_backing_mut(dst, 1), plane_backing(src, 1))
        {
            let n = 4 * 256;
            let d = dst_off.min(dst_b.len());
            let s = src_off.min(src_b.len());
            let dn = n.min(dst_b.len() - d);
            let sn = n.min(src_b.len() - s);
            dst_b[d..d + dn].copy_from_slice(&src_b[s..s + sn]);
        }
    } else {
        let mut planes_nb = 0i32;
        for comp in desc.comp.iter().take(desc.nb_components.max(0) as usize) {
            planes_nb = planes_nb.max(comp.plane + 1);
        }
        for i in 0..planes_nb.max(0) as usize {
            let mut h = height;
            let bwidth = match av_image_get_linesize(pix_fmt, width, i) {
                Ok(b) => b,
                Err(_) => {
                    av_log(None, AV_LOG_ERROR, "av_image_get_linesize failed\n");
                    return;
                }
            };
            if i == 1 || i == 2 {
                h = ceil_rshift(i64::from(height), desc.log2_chroma_h) as i32;
            }
            let dst_ls = i64::from(dst.linesize[i]);
            let src_ls = i64::from(src.linesize[i]);
            if let (Some((dst_b, dst_off)), Some((src_b, src_off))) =
                (plane_backing_mut(dst, i), plane_backing(src, i))
            {
                image_copy_plane(
                    dst_b,
                    dst_off,
                    dst_ls,
                    src_b,
                    src_off,
                    src_ls,
                    i64::from(bwidth),
                    h,
                );
            }
        }
    }
}

/// `av_pix_fmt_get_chroma_sub_sample` (pixdesc.c): returns
/// `AVERROR(ENOSYS)` (not EINVAL) for an unknown format.
fn av_pix_fmt_get_chroma_sub_sample(pix_fmt: i32) -> Result<(i32, i32), i32> {
    match av_pix_fmt_desc_get(pix_fmt) {
        Some(desc) => Ok((desc.log2_chroma_w, desc.log2_chroma_h)),
        None => Err(AVERROR_ENOSYS),
    }
}

// ======================================================================
// frame.c — ff_frame_get_video_buffer with an allocator callback
// (the generic core's av_hwframe_get_transfer_buffer path)
// ======================================================================

/// `ff_frame_get_video_buffer(frame, align, alloc, opaque)` (frame.c) with
/// the C `AVBufferRef *(*alloc)(void *opaque, size_t size)` allocator.
///
/// The C `frame->buf[0]` is the `AVBufferRef`; this port copies its bytes
/// into `frame.buf[0]` (the crate's `frame::AVBuffer`) and keeps the owning
/// `AVBufferRef` in `frame.opaque` (deviation 4).  `frame->data[8]` becomes
/// `data_offset[8]` (deviation 3).  `frame->extended_data = frame->data` is
/// a no-op (the crate's AVFrame has no extended_data pointer).
fn cuda_ff_frame_get_video_buffer(
    frame: &mut AVFrame,
    align: i32,
    alloc: Option<AVBufferPoolAlloc2>,
    opaque: Option<&mut (dyn Any + Send + Sync)>,
) -> i32 {
    if av_pix_fmt_desc_get(frame.format).is_none() {
        return AVERROR_EINVAL;
    }
    let ret = av_image_check_size(frame.width as u32, frame.height as u32);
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
                Ok(ls) => frame.linesize[..4].copy_from_slice(&ls),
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
        for (i, ls) in frame.linesize.iter_mut().take(4).enumerate() {
            if *ls != 0 {
                *ls = ffalign(i64::from(*ls), i64::from(align)) as i32;
            }
            let _ = i;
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
        if s < 0 || s as usize > usize::MAX - total_size {
            return AVERROR_EINVAL;
        }
        total_size += s as usize;
    }

    let buf = match alloc {
        Some(a) => a(opaque, total_size),
        None => av_buffer_alloc(total_size),
    };
    let Some(buf) = buf else {
        av_frame_unref(frame);
        return AVERROR_ENOMEM;
    };

    // av_image_fill_pointers(frame->data, frame->format, padded_height,
    //                        frame->buf[0]->data, frame->linesize)
    let mut data = [0usize; 4];
    let ret = av_image_fill_pointers(&mut data, frame.format, padded_height, 0, &linesizes);
    if ret < 0 {
        av_frame_unref(frame);
        return ret;
    }
    // for (i = 1; i < 4; i++) { if (data[i]) data[i] += i * plane_padding;
    //                            data[i] = FFALIGN((uintptr_t)data[i], align); }
    for (i, d) in data.iter_mut().enumerate().take(4).skip(1) {
        if *d != 0 {
            *d = d.wrapping_add(i * plane_padding as usize);
        }
        *d = ffalign(*d as i64, i64::from(align)) as usize;
    }
    frame.data_offset[..4].copy_from_slice(&data);
    frame.buf[0] = Some(FrameBuffer::from_bytes(buf.data()));
    frame.opaque = AVOpaque::new(CudaFrameOwner {
        pool_buf: Some(buf),
        hw_frames_ctx: None,
    });
    0
}

/// C `transfer_pool_free` (hwcontext.c, static): the pool release callback.
/// The C `av_buffer_unref(&device_ref)` is the `Arc` drop of the opaque.
fn cuda_transfer_pool_free(_opaque: Option<&mut (dyn Any + Send + Sync)>) {
    // Nothing to do: dropping the Box< CudaTransferPoolOpaque > drops the
    // device Arc (the C av_buffer_unref).
}

/// `av_buffer_pool_init2` allocator adapter: recover the typed
/// [`CudaTransferPoolOpaque`] and call the backend.
fn cuda_transfer_pool_alloc2(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let p = opaque.downcast_mut::<CudaTransferPoolOpaque>()?;
    (p.backend)(&p.device_ref, size)
}

/// C `transfer_buffer_alloc` (hwcontext.c, static): the transfer pool.
fn cuda_transfer_buffer_alloc_pool(
    ctxi: &AVHWFramesContext,
    size: usize,
) -> Option<AVBufferRef> {
    let mut state = ctxi
        .transfer_pool
        .lock()
        .expect("transfer pool lock");
    let mut buf = None;
    if state.size != size {
        // buffers of the hardware context type need the device to be freed
        // (C: ctxi->hw_type->transfer_buffer_alloc; this backend's type is
        // always ff_hwcontext_type_cuda)
        let device_ref = if FF_HWCONTEXT_TYPE_CUDA.transfer_buffer_alloc.is_some() {
            ctxi.device_ref.clone()
        } else {
            None
        };

        // av_buffer_pool_uninit(&ctxi->transfer_pool);
        state.pool = None;
        state.pool = if let Some(device_ref) = device_ref {
            let backend = FF_HWCONTEXT_TYPE_CUDA
                .transfer_buffer_alloc
                .expect("checked above");
            let opaque: Box<dyn Any + Send + Sync> =
                Box::new(CudaTransferPoolOpaque { device_ref, backend });
            av_buffer_pool_init2(
                size,
                Some(opaque),
                cuda_transfer_pool_alloc2,
                Some(cuda_transfer_pool_free),
            )
        } else {
            av_buffer_pool_init(size, None)
        };
        state.size = if state.pool.is_some() { size } else { 0 };
        // C: if (!ctxi->transfer_pool) av_buffer_unref(&device_ref);
        // device_ref was moved into the pool opaque on success; on failure
        // it is dropped here.
    }
    if let Some(pool) = &state.pool {
        buf = av_buffer_pool_get(pool);
    }
    drop(state);
    buf.or_else(|| av_buffer_alloc(size))
}

/// `av_buffer_pool_init2` allocator adapter for the transfer buffer: the
/// opaque is a [`CudaTransferBufferOpaque`] (C: `hwframe_ctx->data`).
fn cuda_transfer_buffer_alloc_adapter(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let o = opaque.downcast_ref::<CudaTransferBufferOpaque>()?;
    cuda_transfer_buffer_alloc_pool(&o.ctx, size)
}

/// `av_hwframe_get_transfer_buffer` (hwcontext.c) — the provisional core
/// glue the CUDA bottom-up transfer path needs (deviation 11).
pub fn cuda_hwframe_get_transfer_buffer(
    hwframe_ctx: &Arc<AVHWFramesContext>,
    frame: &mut AVFrame,
) -> i32 {
    // C: ff_frame_get_video_buffer(frame, 0, transfer_buffer_alloc, hwframe_ctx->data)
    let mut opaque = CudaTransferBufferOpaque {
        ctx: hwframe_ctx.clone(),
    };
    let opaque_ref: Option<&mut (dyn Any + Send + Sync)> = Some(&mut opaque);
    cuda_ff_frame_get_video_buffer(
        frame,
        0,
        Some(cuda_transfer_buffer_alloc_adapter),
        opaque_ref,
    )
}

// ======================================================================
// hwcontext_cuda.c — functions
// ======================================================================

/// `static int cuda_frames_get_constraints(AVHWDeviceContext *ctx, const void *hwconfig, AVHWFramesConstraints *constraints)`.
pub fn cuda_frames_get_constraints(
    _ctx: &mut AVHWDeviceContext,
    hwconfig: Option<&AVCUDAHWConfig>,
    constraints: &mut AVHWFramesConstraints,
) -> i32 {
    let req_fmt = hwconfig.map_or(AV_PIX_FMT_NONE, |c| c.hw_format);

    if req_fmt == AV_PIX_FMT_CUDA || req_fmt == AV_PIX_FMT_CUARRAY {
        // constraints->valid_hw_formats = av_malloc_array(2, ...);
        let mut valid_hw_formats = match av_malloc_array_i32(2) {
            Some(v) => v,
            None => return AVERROR_ENOMEM,
        };
        valid_hw_formats[0] = req_fmt;
        valid_hw_formats[1] = AV_PIX_FMT_NONE;
        constraints.valid_hw_formats = Some(valid_hw_formats);
    } else {
        // constraints->valid_hw_formats = av_malloc_array(2 + HAVE_FFNVCODEC_CUARRAY, ...);
        let n = if HAVE_FFNVCODEC_CUARRAY != 0 { 3 } else { 2 };
        let mut valid_hw_formats = match av_malloc_array_i32(n) {
            Some(v) => v,
            None => return AVERROR_ENOMEM,
        };
        valid_hw_formats[0] = AV_PIX_FMT_CUDA;
        if HAVE_FFNVCODEC_CUARRAY != 0 {
            valid_hw_formats[1] = AV_PIX_FMT_CUARRAY;
            valid_hw_formats[2] = AV_PIX_FMT_NONE;
        } else {
            valid_hw_formats[1] = AV_PIX_FMT_NONE;
        }
        constraints.valid_hw_formats = Some(valid_hw_formats);
    }

    // constraints->valid_sw_formats = av_malloc_array(AV_PIX_FMT_NB + 1, ...);
    let mut valid_sw_formats = match av_malloc_array_i32(AV_PIX_FMT_NB as usize + 1) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };

    let mut n = 0usize;
    for i in 0..AV_PIX_FMT_NB {
        if req_fmt == AV_PIX_FMT_CUARRAY {
            if cuda_array_format_for_pix_fmt(i) != 0 {
                valid_sw_formats[n] = i;
                n += 1;
            }
        } else {
            // Palette formats carry their palette in a separate zero-linesize
            // data[1] plane that the transfer path does not handle, so exclude
            // them along with the hwaccel formats.
            let include = av_pix_fmt_desc_get(i).is_some_and(|desc| {
                desc.flags & (AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PALETTE) == 0
            });
            if include {
                valid_sw_formats[n] = i;
                n += 1;
            }
        }
    }
    if CONFIG_VULKAN != 0 && req_fmt != AV_PIX_FMT_CUARRAY {
        valid_sw_formats[n] = AV_PIX_FMT_VULKAN;
        n += 1;
    }
    valid_sw_formats[n] = AV_PIX_FMT_NONE;
    // C allocates AV_PIX_FMT_NB + 1 slots but only the prefix up to the
    // terminator is initialised; keep exactly that prefix.
    valid_sw_formats.truncate(n + 1);
    constraints.valid_sw_formats = Some(valid_sw_formats);

    0
}

/// Encode an [`AVCUDAArrayFrameDescriptor`] into the pool buffer payload
/// (C: the buffer data *is* the struct).  Native layout, 16 bytes on 64-bit.
fn encode_cuda_array_descriptor(desc: &AVCUDAArrayFrameDescriptor) -> Vec<u8> {
    let mut v = Vec::with_capacity(core::mem::size_of::<AVCUDAArrayFrameDescriptor>());
    v.extend_from_slice(&desc.array.to_ne_bytes());
    v.extend_from_slice(&desc.index.to_ne_bytes());
    v
}

/// Decode an [`AVCUDAArrayFrameDescriptor`] from a pool buffer payload
/// (C: `(AVCUDAArrayFrameDescriptor *)data`).  `None` models the C NULL
/// data pointer (empty buffer).
fn decode_cuda_array_descriptor(data: &[u8]) -> Option<AVCUDAArrayFrameDescriptor> {
    let array_size = core::mem::size_of::<CUarray>();
    let index_size = core::mem::size_of::<isize>();
    if data.len() < array_size + index_size {
        return None;
    }
    let array = usize::from_ne_bytes(
        data[..array_size]
            .try_into()
            .expect("checked length"),
    );
    let index = isize::from_ne_bytes(
        data[array_size..array_size + index_size]
            .try_into()
            .expect("checked length"),
    );
    Some(AVCUDAArrayFrameDescriptor { array, index })
}

/// `static void cuda_buffer_free(void *opaque, uint8_t *data)`.
///
/// The C opaque is the `AVHWFramesContext *`; this port snapshots the
/// needed state into [`CudaBufferOpaque`] (deviation 8).
pub fn cuda_buffer_free(opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    let Some(opaque) = opaque else {
        return;
    };
    let Some(o) = opaque.downcast_ref::<CudaBufferOpaque>() else {
        return;
    };
    let cu = &*o.device.cuda_dl;
    let mut dummy: CUcontext = 0;
    let _ = check_cu(
        cu,
        cu.cu_ctx_push_current(o.device.cuda_ctx),
        "cu->cuCtxPushCurrent(hwctx->cuda_ctx)",
    );

    if o.format == AV_PIX_FMT_CUARRAY {
        // AVCUDAArrayFrameDescriptor *desc = (AVCUDAArrayFrameDescriptor*)data;
        if let Some(desc) = decode_cuda_array_descriptor(&data) {
            let _ = check_cu(
                cu,
                cu.cu_array_destroy(desc.array),
                "cu->cuArrayDestroy(desc->array)",
            );
        }
        // av_free(desc) — the Vec is dropped.
    } else {
        let _ = check_cu(
            cu,
            cu.cu_mem_free(o.device_ptr),
            "cu->cuMemFree((CUdeviceptr)data)",
        );
    }

    let _ = check_cu(
        cu,
        cu.cu_ctx_pop_current(&mut dummy),
        "cu->cuCtxPopCurrent(&dummy)",
    );
}

/// `static AVBufferRef *cuda_pool_alloc(void *opaque, size_t size)`.
pub fn cuda_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let o = opaque.downcast_ref::<CudaPoolOpaque>()?.clone();
    let cu = o.device.cuda_dl.clone();
    let mut dummy: CUcontext = 0;

    let err = check_cu(
        &*cu,
        cu.cu_ctx_push_current(o.device.cuda_ctx),
        "cu->cuCtxPushCurrent(hwctx->cuda_ctx)",
    );
    if err < 0 {
        return None;
    }

    let ret = cuda_pool_alloc_inner(&cu, &o, size);

    let _ = check_cu(
        &*cu,
        cu.cu_ctx_pop_current(&mut dummy),
        "cu->cuCtxPopCurrent(&dummy)",
    );
    ret
}

/// The body of [`cuda_pool_alloc`] (the C `goto done` structure).
fn cuda_pool_alloc_inner(
    cu: &Arc<dyn CudaFunctions>,
    o: &CudaPoolOpaque,
    size: usize,
) -> Option<AVBufferRef> {
    if o.format == AV_PIX_FMT_CUARRAY {
        let mut desc = AVCUDAArrayFrameDescriptor::default();
        if o.cuarray_num_surfaces > 0 {
            if o.cuarray_num_surfaces_used.load(Ordering::SeqCst) >= o.cuarray_num_surfaces {
                av_log(None, AV_LOG_ERROR, "Static surface pool size exceeded.\n");
                // av_free(desc); goto done;
                return None;
            }
            let index = o.cuarray_num_surfaces_used.fetch_add(1, Ordering::SeqCst);
            desc.index = i64::from(index) as isize;
            desc.array = o.cuarray_surfaces[index as usize];
        } else {
            let err = check_cu(
                &**cu,
                cu.cu_array_3d_create(&mut desc.array, &o.cuarray_desc),
                "cu->cuArray3DCreate(&desc->array, &priv->p.cuarray_desc)",
            );
            if err < 0 {
                // av_free(desc); goto done;
                return None;
            }
        }

        let data = encode_cuda_array_descriptor(&desc);
        let buf_opaque: Box<dyn Any + Send + Sync> = Box::new(CudaBufferOpaque {
            format: o.format,
            device: o.device.clone(),
            device_ptr: 0,
        });
        let ret = av_buffer_create(data, Some(cuda_buffer_free), Some(buf_opaque), 0);
        if ret.is_none() {
            // It is okay (and necessary) to free a pool array here,
            // since cuarray_num_surfaces_used is already incremented.
            let _ = check_cu(
                &**cu,
                cu.cu_array_destroy(desc.array),
                "cu->cuArrayDestroy(desc->array)",
            );
        }
        return ret;
    }

    let mut data: CUdeviceptr = 0;
    let err = check_cu(&**cu, cu.cu_mem_alloc(&mut data, size), "cu->cuMemAlloc(&data, size)");
    if err < 0 {
        return None;
    }
    let buf_opaque: Box<dyn Any + Send + Sync> = Box::new(CudaBufferOpaque {
        format: o.format,
        device: o.device.clone(),
        device_ptr: data,
    });
    let ret = av_buffer_create(
        vec![0u8; size],
        Some(cuda_buffer_free),
        Some(buf_opaque),
        0,
    );
    if ret.is_none() {
        let _ = check_cu(&**cu, cu.cu_mem_free(data), "cu->cuMemFree(data)");
    }
    ret
}

/// `static void cuda_transfer_buffer_free(void *opaque, uint8_t *data)`
/// (under `HAVE_CUDAFUNCTIONS_CUMEMHOSTALLOC`).
pub fn cuda_transfer_buffer_free(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    data: Vec<u8>,
) {
    let Some(opaque) = opaque else {
        return;
    };
    let Some(device_ref) = opaque.downcast_ref::<Arc<AVHWDeviceContext>>() else {
        return;
    };
    let hwctx = device_priv(device_ref);
    let internal = hwctx
        .internal
        .as_ref()
        .expect("device internal must be set");
    let cu = internal
        .cuda_dl
        .as_ref()
        .expect("cuda_dl must be set");
    let mut dummy: CUcontext = 0;
    let _ = check_cu(
        &**cu,
        cu.cu_ctx_push_current(hwctx.p.cuda_ctx),
        "cu->cuCtxPushCurrent(hwctx->cuda_ctx)",
    );
    let _ = check_cu(&**cu, cu.cu_mem_free_host(data), "cu->cuMemFreeHost(data)");
    let _ = check_cu(
        &**cu,
        cu.cu_ctx_pop_current(&mut dummy),
        "cu->cuCtxPopCurrent(&dummy)",
    );
}

/// `static AVBufferRef *cuda_transfer_buffer_alloc(void *device_ref, size_t size)`
/// (under `HAVE_CUDAFUNCTIONS_CUMEMHOSTALLOC`).
///
/// The C `void *device_ref` is the device `AVBufferRef *`; this port takes
/// the typed `&Arc<AVHWDeviceContext>` (deviation 11).
pub fn cuda_transfer_buffer_alloc(
    device_ref: &Arc<AVHWDeviceContext>,
    size: usize,
) -> Option<AVBufferRef> {
    let hwctx = device_priv(device_ref);
    let internal = hwctx
        .internal
        .as_ref()
        .expect("device internal must be set");
    let cu = internal
        .cuda_dl
        .as_ref()
        .expect("cuda_dl must be set");
    let mut dummy: CUcontext = 0;

    if check_cu(
        &**cu,
        cu.cu_ctx_push_current(hwctx.p.cuda_ctx),
        "cu->cuCtxPushCurrent(hwctx->cuda_ctx)",
    ) < 0
    {
        return av_buffer_alloc(size);
    }

    let mut host: Option<Vec<u8>> = None;
    let mut ret = None;
    if check_cu(
        &**cu,
        cu.cu_mem_host_alloc(&mut host, size, 0),
        "cu->cuMemHostAlloc(&host, size, 0)",
    ) >= 0
    {
        if let Some(host) = host.take() {
            let buf_opaque: Box<dyn Any + Send + Sync> = Box::new(device_ref.clone());
            // C passes the same host pointer to av_buffer_create and (on
            // failure) cuMemFreeHost; Rust moves the Vec into the buffer, so
            // the failure path frees a clone (documented deviation).
            ret = av_buffer_create(
                host.clone(),
                Some(cuda_transfer_buffer_free),
                Some(buf_opaque),
                0,
            );
            if ret.is_none() {
                let _ = check_cu(&**cu, cu.cu_mem_free_host(host), "cu->cuMemFreeHost(host)");
            }
        }
    }

    let _ = check_cu(
        &**cu,
        cu.cu_ctx_pop_current(&mut dummy),
        "cu->cuCtxPopCurrent(&dummy)",
    );
    ret.or_else(|| av_buffer_alloc(size))
}

/// `static void cuda_frames_uninit(AVHWFramesContext *ctx)`.
pub fn cuda_frames_uninit(ctx: &mut AVHWFramesContext) {
    // C: AVHWDeviceContext *device_ctx = ctx->device_ctx; ... read the device
    // state through a local Arc clone so the mutable frames borrow below
    // does not conflict.
    let device = ctx
        .device_ctx
        .clone()
        .expect("AVHWFramesContext.device_ctx must be set");
    let priv_ = frames_priv_mut(ctx);
    if !priv_.p.cuarray_surfaces.is_empty() {
        let hwctx = device_priv(&device);
        let internal = hwctx
            .internal
            .as_ref()
            .expect("device internal must be set");
        let cu = internal
            .cuda_dl
            .as_ref()
            .expect("cuda_dl must be set");
        let mut dummy: CUcontext = 0;
        let _ = check_cu(
            &**cu,
            cu.cu_ctx_push_current(hwctx.p.cuda_ctx),
            "cu->cuCtxPushCurrent(hwctx->cuda_ctx)",
        );

        // Make sure we don't free surfaces that have been adopted by the pool already
        let used = priv_.cuarray_num_surfaces_used.load(Ordering::SeqCst);
        let mut i = used;
        while i < priv_.p.cuarray_num_surfaces {
            let array = priv_.p.cuarray_surfaces[i as usize];
            if array != 0 {
                let _ = check_cu(
                    &**cu,
                    cu.cu_array_destroy(array),
                    "cu->cuArrayDestroy(priv->p.cuarray_surfaces[i])",
                );
            }
            i += 1;
        }

        let _ = check_cu(
            &**cu,
            cu.cu_ctx_pop_current(&mut dummy),
            "cu->cuCtxPopCurrent(&dummy)",
        );

        // av_freep(&priv->p.cuarray_surfaces);
        priv_.p.cuarray_surfaces.clear();
        priv_.p.cuarray_num_surfaces = 0;
    }
}

/// `static CUarray_format cuda_array_format_for_pix_fmt(enum AVPixelFormat fmt)`.
pub fn cuda_array_format_for_pix_fmt(fmt: i32) -> CUarray_format {
    if HAVE_FFNVCODEC_CUARRAY == 0 {
        return 0;
    }
    match fmt {
        AV_PIX_FMT_NV12 => CU_AD_FORMAT_NV12,
        AV_PIX_FMT_P010 | AV_PIX_FMT_P012 | AV_PIX_FMT_P016 => CU_AD_FORMAT_P016,
        AV_PIX_FMT_NV16 => CU_AD_FORMAT_NV16,
        AV_PIX_FMT_P210 | AV_PIX_FMT_P212 | AV_PIX_FMT_P216 => CU_AD_FORMAT_P216,
        AV_PIX_FMT_NV24 => CU_AD_FORMAT_YUV444_8BIT_SEMIPLANAR,
        AV_PIX_FMT_P410 | AV_PIX_FMT_P412 | AV_PIX_FMT_P416 => {
            CU_AD_FORMAT_YUV444_16BIT_SEMIPLANAR
        }
        AV_PIX_FMT_YUV420P => CU_AD_FORMAT_UINT8_PLANAR_420,
        AV_PIX_FMT_YUV422P => CU_AD_FORMAT_UINT8_PLANAR_422,
        AV_PIX_FMT_YUV444P => CU_AD_FORMAT_UINT8_PLANAR_444,
        AV_PIX_FMT_YUV420P10 => CU_AD_FORMAT_UINT16_PLANAR_420,
        AV_PIX_FMT_YUV422P10 => CU_AD_FORMAT_UINT16_PLANAR_422,
        AV_PIX_FMT_YUV444P10
        | AV_PIX_FMT_YUV444P10MSB
        | AV_PIX_FMT_YUV444P12MSB
        | AV_PIX_FMT_YUV444P16 => CU_AD_FORMAT_UINT16_PLANAR_444,
        AV_PIX_FMT_0RGB32 | AV_PIX_FMT_0BGR32 | AV_PIX_FMT_RGB32 | AV_PIX_FMT_BGR32 => {
            CU_AD_FORMAT_UNSIGNED_INT8
        }
        _ => 0,
    }
}

/// `static unsigned int cuda_array_numchannels_for_pix_fmt(enum AVPixelFormat fmt)`
/// (under `HAVE_FFNVCODEC_CUARRAY`).
pub fn cuda_array_numchannels_for_pix_fmt(fmt: i32) -> u32 {
    match fmt {
        AV_PIX_FMT_0RGB32 | AV_PIX_FMT_0BGR32 | AV_PIX_FMT_RGB32 | AV_PIX_FMT_BGR32 => 4,
        _ => 3,
    }
}

/// `static int cuda_frames_init(AVHWFramesContext *ctx)`.
pub fn cuda_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    let desc = match av_pix_fmt_desc_get(ctx.sw_format) {
        Some(d) => d,
        None => {
            av_log(None, AV_LOG_ERROR, "Invalid pixel format\n");
            return AVERROR_EINVAL;
        }
    };

    // Palette formats keep their palette in a separate zero-linesize plane
    // that the transfer path does not copy, so they are not supported.
    if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
        av_log(None, AV_LOG_ERROR, "Palette formats are not supported\n");
        return AVERROR_ENOSYS;
    }

    let device = ctx
        .device_ctx
        .clone()
        .expect("AVHWFramesContext.device_ctx must be set");
    let hwctx_dev = device_priv(&device);
    let internal = hwctx_dev
        .internal
        .as_ref()
        .expect("device internal must be set");
    let cu = internal
        .cuda_dl
        .as_ref()
        .expect("cuda_dl must be set");

    if ctx.format == AV_PIX_FMT_CUARRAY {
        if HAVE_FFNVCODEC_CUARRAY != 0 {
            if !cu.cu_array_get_plane_available() {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    "cuArrayGetPlane not available, update your driver\n",
                );
                return AVERROR_ENOSYS;
            }
        } else {
            av_log(
                None,
                AV_LOG_ERROR,
                "Missing support for cuarray frames. Rebuild with newer ffnvcodec headers.\n",
            );
            return AVERROR_ENOSYS;
        }
    }

    let mut tex_alignment: i32 = 0;
    let err = check_cu(
        &**cu,
        cu.cu_device_get_attribute(
            &mut tex_alignment,
            CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT,
            internal.cuda_device,
        ),
        "cu->cuDeviceGetAttribute(&priv->tex_alignment, 14 , hwctx->internal->cuda_device)",
    );
    if err < 0 {
        return err;
    }
    av_log(
        None,
        AV_LOG_DEBUG,
        &format!("CUDA texture alignment: {tex_alignment}\n"),
    );

    // YUV420P is a special case.
    // Since nvenc expects the U/V planes to have half the linesize of the Y plane
    // alignment has to be doubled to ensure the U/V planes still end up aligned.
    if ctx.sw_format == AV_PIX_FMT_YUV420P {
        tex_alignment *= 2;
    }

    let (shift_width, shift_height) = match av_pix_fmt_get_chroma_sub_sample(ctx.sw_format) {
        Ok(s) => s,
        Err(e) => return e,
    };
    {
        let priv_ = frames_priv_mut(ctx);
        priv_.tex_alignment = tex_alignment;
        priv_.shift_width = shift_width;
        priv_.shift_height = shift_height;
    }

    if HAVE_FFNVCODEC_CUARRAY != 0 && ctx.format == AV_PIX_FMT_CUARRAY {
        // Read the fields the C code reads through ctx before borrowing
        // hwctx mutably.
        let width = ctx.width;
        let height = ctx.height;
        let sw_format = ctx.sw_format;
        {
            let priv_ = frames_priv_mut(ctx);
            if priv_.p.cuarray_desc.width == 0 {
                priv_.p.cuarray_desc.width = width as usize;
            }
            if priv_.p.cuarray_desc.height == 0 {
                priv_.p.cuarray_desc.height = height as usize;
            }
            if priv_.p.cuarray_desc.num_channels == 0 {
                priv_.p.cuarray_desc.num_channels =
                    cuda_array_numchannels_for_pix_fmt(sw_format);
            }
            if priv_.p.cuarray_desc.depth != 0 {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    "CUarrays with non-zero depth are not supported.\n",
                );
                return AVERROR_EINVAL;
            }
            if priv_.p.cuarray_desc.format == 0 {
                priv_.p.cuarray_desc.format = cuda_array_format_for_pix_fmt(sw_format);
            }
            if priv_.p.cuarray_desc.format == 0 {
                av_log(None, AV_LOG_ERROR, "Invalid CUarray pixel format\n");
                return AVERROR_BUG;
            }
            priv_.p.cuarray_desc.flags |=
                CUDA_ARRAY3D_SURFACE_LDST | CUDA_ARRAY3D_VIDEO_ENCODE_DECODE;
        }

        let cuarray_num_surfaces = frames_priv(ctx).p.cuarray_num_surfaces;
        if cuarray_num_surfaces > 0 {
            let mut dummy: CUcontext = 0;
            {
                let priv_ = frames_priv_mut(ctx);
                // priv->p.cuarray_surfaces = av_calloc(num_surfaces, sizeof(CUarray));
                priv_.p.cuarray_surfaces = vec![0usize; cuarray_num_surfaces as usize];
            }
            let mut err = check_cu(
                &**cu,
                cu.cu_ctx_push_current(hwctx_dev.p.cuda_ctx),
                "cu->cuCtxPushCurrent(hwctx->cuda_ctx)",
            );
            if err < 0 {
                frames_priv_mut(ctx).p.cuarray_surfaces.clear();
                return err;
            }
            let mut i = 0i32;
            while i < cuarray_num_surfaces {
                let mut array: CUarray = 0;
                err = check_cu(
                    &**cu,
                    cu.cu_array_3d_create(&mut array, &frames_priv(ctx).p.cuarray_desc),
                    "cu->cuArray3DCreate(&priv->p.cuarray_surfaces[i], &priv->p.cuarray_desc)",
                );
                if err < 0 {
                    // for (i = i - 1; i >= 0; i--) cuArrayDestroy(...);
                    let mut j = i - 1;
                    while j >= 0 {
                        let array = frames_priv(ctx).p.cuarray_surfaces[j as usize];
                        let _ = check_cu(
                            &**cu,
                            cu.cu_array_destroy(array),
                            "cu->cuArrayDestroy(priv->p.cuarray_surfaces[i])",
                        );
                        j -= 1;
                    }
                    let _ = check_cu(
                        &**cu,
                        cu.cu_ctx_pop_current(&mut dummy),
                        "cu->cuCtxPopCurrent(&dummy)",
                    );
                    frames_priv_mut(ctx).p.cuarray_surfaces.clear();
                    return err;
                }
                frames_priv_mut(ctx).p.cuarray_surfaces[i as usize] = array;
                i += 1;
            }
            err = check_cu(
                &**cu,
                cu.cu_ctx_pop_current(&mut dummy),
                "cu->cuCtxPopCurrent(&dummy)",
            );
            if err < 0 {
                cuda_frames_uninit(ctx);
                return err;
            }
            let priv_ = frames_priv(ctx);
            av_log(
                None,
                AV_LOG_DEBUG,
                &format!(
                    "allocated {} CUarray surfaces ({}x{})\n",
                    priv_.p.cuarray_num_surfaces, priv_.p.cuarray_desc.width, priv_.p.cuarray_desc.height
                ),
            );
        }
    }

    if ctx.pool.is_none() {
        let size = match crate::imgutils::av_image_get_buffer_size(
            ctx.sw_format,
            ctx.width,
            ctx.height,
            frames_priv(ctx).tex_alignment,
        ) {
            Ok(s) => s as i32, // C: int truncation
            Err(e) => e.0,
        };
        if size < 0 {
            cuda_frames_uninit(ctx);
            return size;
        }
        // ffhwframesctx(ctx)->pool_internal =
        //     av_buffer_pool_init2(size, ctx, cuda_pool_alloc, NULL);
        let opaque = {
            let priv_ = frames_priv(ctx);
            CudaPoolOpaque {
                format: ctx.format,
                device: CudaDeviceRef {
                    cuda_ctx: hwctx_dev.p.cuda_ctx,
                    cuda_dl: cu.clone(),
                },
                cuarray_desc: priv_.p.cuarray_desc,
                cuarray_num_surfaces: priv_.p.cuarray_num_surfaces,
                cuarray_surfaces: priv_.p.cuarray_surfaces.clone(),
                cuarray_num_surfaces_used: priv_.cuarray_num_surfaces_used.clone(),
            }
        };
        let pool = match av_buffer_pool_init2(
            size as usize,
            Some(Box::new(opaque)),
            cuda_pool_alloc,
            None,
        ) {
            Some(p) => p,
            None => {
                cuda_frames_uninit(ctx);
                return AVERROR_ENOMEM;
            }
        };
        ctx.pool_internal = Some(Arc::new(pool));
    }

    0
}

/// The body of [`cuda_get_buffer`] (C never mutates the frames context;
/// deviation 14).  Public so the core glue and the oracle tests can drive it
/// through an `Arc<AVHWFramesContext>`.
pub fn cuda_get_buffer_ref(ctx: &AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    let pool = ctx
        .pool
        .as_ref()
        .expect("ctx->pool must be set (run cuda_frames_ctx_adopt_pool)");
    let Some(buf) = av_buffer_pool_get(pool) else {
        return AVERROR_ENOMEM;
    };

    if ctx.format == AV_PIX_FMT_CUARRAY {
        // AVCUDAArrayFrameDescriptor *desc = (AVCUDAArrayFrameDescriptor*)frame->buf[0]->data;
        let desc = decode_cuda_array_descriptor(buf.data());
        // C: frame->buf[0] = buf; the owning AVBufferRef rides in
        // frame.opaque (deviation 4); frame.buf[0] is a placeholder copy.
        // Preserve the hw_frames_ctx the core glue set (deviation 5).
        let hw_frames_ctx = frame
            .opaque
            .get::<CudaFrameOwner>()
            .and_then(|o| o.hw_frames_ctx.clone());
        frame.buf[0] = Some(FrameBuffer::from_bytes(buf.data()));
        frame.opaque = AVOpaque::new(CudaFrameOwner {
            pool_buf: Some(buf),
            hw_frames_ctx,
        });
        let Some(desc) = desc else {
            frame.format = ctx.format;
            frame.width = ctx.width;
            frame.height = ctx.height;
            return 0;
        };
        frame.data_offset[0] = desc.array;
        frame.data_offset[1] = desc.index as usize;

        let hwctx_dev = frames_device_priv(ctx);
        let internal = hwctx_dev
            .internal
            .as_ref()
            .expect("device internal must be set");
        let cu = internal
            .cuda_dl
            .as_ref()
            .expect("cuda_dl must be set");
        let mut dummy: CUcontext = 0;
        let mut res = check_cu(
            &**cu,
            cu.cu_ctx_push_current(hwctx_dev.p.cuda_ctx),
            "cu->cuCtxPushCurrent(hwctx->cuda_ctx)",
        );
        if res < 0 {
            return res;
        }

        let mut i = 0usize;
        let mut loop_ret: i32 = 0;
        let mut failed = false;
        while i < AV_NUM_DATA_POINTERS {
            let mut plane_desc = CUDA_ARRAY3D_DESCRIPTOR::default();
            let mut plane_array: CUarray = 0;
            let arr_plane_res = cu.cu_array_get_plane(&mut plane_array, desc.array, i as u32);

            if arr_plane_res == CUDA_ERROR_INVALID_VALUE {
                if i > 0 {
                    break;
                }
                // Non-planar format (e.g. UNSIGNED_INT8 x4 for packed RGB):
                // cuArrayGetPlane is unsupported, query the array directly.
                res = check_cu(
                    &**cu,
                    cu.cu_array_3d_get_descriptor(&mut plane_desc, desc.array),
                    "cu->cuArray3DGetDescriptor(&plane_desc, desc->array)",
                );
                if res < 0 {
                    loop_ret = res;
                    failed = true;
                    break;
                }
            } else if arr_plane_res != CUDA_SUCCESS {
                res = check_cu(&**cu, arr_plane_res, "cures");
                loop_ret = res;
                failed = true;
                break;
            } else {
                res = check_cu(
                    &**cu,
                    cu.cu_array_3d_get_descriptor(&mut plane_desc, plane_array),
                    "cu->cuArray3DGetDescriptor(&plane_desc, plane_array)",
                );
                if res < 0 {
                    loop_ret = res;
                    failed = true;
                    break;
                }
            }

            let elem_size = ff_cuda_cuarray_elem_size(plane_desc.format);
            if elem_size <= 0 {
                loop_ret = AVERROR_BUG;
                failed = true;
                break;
            }

            frame.linesize[i] = plane_desc
                .width
                .wrapping_mul(u64::from(plane_desc.num_channels) as usize)
                .wrapping_mul(elem_size as usize) as i32;

            if arr_plane_res == CUDA_ERROR_INVALID_VALUE {
                break;
            }
            i += 1;
        }

        if failed {
            // C: fail: CHECK_CU(cuCtxPopCurrent); return res;
            let _ = check_cu(
                &**cu,
                cu.cu_ctx_pop_current(&mut dummy),
                "cu->cuCtxPopCurrent(&dummy)",
            );
            return loop_ret;
        }
        res = check_cu(
            &**cu,
            cu.cu_ctx_pop_current(&mut dummy),
            "cu->cuCtxPopCurrent(&dummy)",
        );
        if res < 0 {
            return res;
        }
    } else {
        // C: av_image_fill_arrays(frame->data, frame->linesize,
        //                         frame->buf[0]->data, ...) — the buffer
        // data pointer is the device pointer (deviation 3).
        let device_ptr = cuda_buffer_device_ptr(&buf);
        // Preserve the hw_frames_ctx the core glue set (deviation 5).
        let hw_frames_ctx = frame
            .opaque
            .get::<CudaFrameOwner>()
            .and_then(|o| o.hw_frames_ctx.clone());
        frame.buf[0] = Some(FrameBuffer::from_bytes(buf.data()));
        frame.opaque = AVOpaque::new(CudaFrameOwner {
            pool_buf: Some(buf),
            hw_frames_ctx,
        });
        let priv_ = frames_priv(ctx);
        let mut data = [0usize; 4];
        let mut linesize = [0i32; 4];
        let res = av_image_fill_arrays(
            &mut data,
            &mut linesize,
            device_ptr,
            ctx.sw_format,
            ctx.width,
            ctx.height,
            priv_.tex_alignment,
        );
        if res < 0 {
            return res;
        }
        frame.data_offset[..4].copy_from_slice(&data);
        frame.linesize[..4].copy_from_slice(&linesize);

        // YUV420P is a special case.
        // Nvenc expects the U/V planes in swapped order from how ffmpeg expects them,
        // also chroma is half-aligned
        if ctx.sw_format == AV_PIX_FMT_YUV420P {
            let half = frame.linesize[0] / 2;
            frame.linesize[1] = half;
            frame.linesize[2] = half;
            frame.data_offset[2] = frame.data_offset[1];
            frame.data_offset[1] = frame.data_offset[2]
                .wrapping_add(frame.linesize[2] as usize * ceil_rshift(i64::from(ctx.height), 1) as usize);
        }
    }

    frame.format = ctx.format;
    frame.width = ctx.width;
    frame.height = ctx.height;

    0
}

/// Recover the device pointer stored in a pool buffer's opaque (deviation 3:
/// C reads it from the buffer data pointer value).
///
/// The pool wraps the allocator's opaque in its `PoolRelease`, so the
/// original [`CudaBufferOpaque`] is recovered with
/// `av_buffer_pool_buffer_get_opaque` (falling back to the direct opaque for
/// non-pool buffers).
fn cuda_buffer_device_ptr(buf: &AVBufferRef) -> usize {
    let opaque = av_buffer_pool_buffer_get_opaque(buf).or_else(|| av_buffer_get_opaque(buf));
    opaque
        .and_then(|o| o.downcast_ref::<CudaBufferOpaque>())
        .map_or(0, |o| o.device_ptr as usize)
}

/// `static int cuda_get_buffer(AVHWFramesContext *ctx, AVFrame *frame)`.
pub fn cuda_get_buffer(ctx: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    cuda_get_buffer_ref(ctx, frame)
}

/// `static enum AVPixelFormat cuda_frame_hw_format(const AVFrame *frame)`.
pub fn cuda_frame_hw_format(frame: &AVFrame) -> i32 {
    let owner = frame.opaque.get::<CudaFrameOwner>();
    match owner.and_then(|o| o.hw_frames_ctx.as_ref()) {
        Some(ctx) => ctx.format,
        None => AV_PIX_FMT_NONE,
    }
}

/// The frames context of a CUDA frame (C: `frame->hw_frames_ctx->data`),
/// from the [`CudaFrameOwner`] (deviation 5).
#[must_use]
pub fn cuda_frame_hw_frames_ctx(frame: &AVFrame) -> Option<Arc<AVHWFramesContext>> {
    frame
        .opaque
        .get::<CudaFrameOwner>()
        .and_then(|o| o.hw_frames_ctx.clone())
}

/// Set the frames context of a CUDA frame (C:
/// `frame->hw_frames_ctx = av_buffer_ref(hwframe_ref)` /
/// `av_buffer_unref(&frame->hw_frames_ctx)`), preserving the pool buffer
/// owner (deviation 5).
pub fn cuda_frame_set_hw_frames_ctx(frame: &mut AVFrame, ctx: Option<Arc<AVHWFramesContext>>) {
    let pool_buf = frame
        .opaque
        .get::<CudaFrameOwner>()
        .and_then(|o| o.pool_buf.clone());
    frame.opaque = AVOpaque::new(CudaFrameOwner {
        pool_buf,
        hw_frames_ctx: ctx,
    });
}

/// `static int cuda_transfer_get_formats(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub fn cuda_transfer_get_formats(
    ctx: &mut AVHWFramesContext,
    _dir: AVHWFrameTransferDirection,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    // fmts = av_malloc_array(2, sizeof(*fmts));
    let mut fmts = match av_malloc_array_i32(2) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };
    fmts[0] = ctx.sw_format;
    fmts[1] = AV_PIX_FMT_NONE;
    *formats = Some(fmts);
    0
}

/// The plane-loop body of [`cuda_transfer_data`] (C: the `for (i = 0; ...)`
/// loop plus the `fail:` / `exit:` labels).  `src` / `dst` are the effective
/// frames (possibly the top-down copy).
fn cuda_transfer_planes(
    cu: &dyn CudaFunctions,
    cuda_ctx: CUcontext,
    stream: CUstream,
    shift_height: i32,
    sw_format: i32,
    src: &AVFrame,
    dst: &mut AVFrame,
) -> i32 {
    let mut dummy: CUcontext = 0;
    let mut ret = check_cu(
        cu,
        cu.cu_ctx_push_current(cuda_ctx),
        "cu->cuCtxPushCurrent(hwctx->cuda_ctx)",
    );
    if ret < 0 {
        // C: goto free_top_down (the pop is skipped, the push failed)
        return ret;
    }

    let mut copy_queued = false;
    let mut i = 0usize;
    while i < AV_NUM_DATA_POINTERS && src.linesize[i] != 0 {
        let mut src_is_nonplanar_cuarray = false;
        let mut dst_is_nonplanar_cuarray = false;

        let bytewidth = match av_image_get_linesize(sw_format, src.width, i) {
            Ok(b) => b,
            Err(e) => {
                ret = e.0;
                break; // C: goto fail
            }
        };

        let mut cpy = CUDA_MEMCPY2D {
            src_pitch: src.linesize[i] as usize,
            dst_pitch: dst.linesize[i] as usize,
            width_in_bytes: bytewidth as usize,
            height: ceil_rshift(
                i64::from(src.height),
                if i == 0 || i == 3 { 0 } else { shift_height },
            ) as usize,
            ..Default::default()
        };

        if src.format == AV_PIX_FMT_CUDA {
            cpy.src_memory_type = CU_MEMORYTYPE_DEVICE;
            cpy.src_device = src.data_offset[i] as CUdeviceptr;
        } else if src.format == AV_PIX_FMT_CUARRAY {
            if HAVE_FFNVCODEC_CUARRAY != 0 {
                let mut array: CUarray = 0;
                let cures = cu.cu_array_get_plane(&mut array, src.data_offset[0], i as u32);
                if cures == CUDA_ERROR_INVALID_VALUE && i == 0 {
                    // Not a multi-planar array (packed format): the whole
                    // array is the single plane.
                    array = src.data_offset[0];
                    src_is_nonplanar_cuarray = true;
                } else if cures != CUDA_SUCCESS {
                    ret = check_cu(cu, cures, "cures");
                    break; // C: goto fail
                }
                cpy.src_memory_type = CU_MEMORYTYPE_ARRAY;
                cpy.src_array = array;
            } else {
                ret = AVERROR_ENOSYS;
                break; // C: goto exit
            }
        } else {
            cpy.src_memory_type = CU_MEMORYTYPE_HOST;
            cpy.src_host = src.data_offset[i];
        }

        if dst.format == AV_PIX_FMT_CUDA {
            cpy.dst_memory_type = CU_MEMORYTYPE_DEVICE;
            cpy.dst_device = dst.data_offset[i] as CUdeviceptr;
        } else if dst.format == AV_PIX_FMT_CUARRAY {
            if HAVE_FFNVCODEC_CUARRAY != 0 {
                let mut array: CUarray = 0;
                let cures = cu.cu_array_get_plane(&mut array, dst.data_offset[0], i as u32);
                if cures == CUDA_ERROR_INVALID_VALUE && i == 0 {
                    // Not a multi-planar array (packed format): the whole
                    // array is the single plane.
                    array = dst.data_offset[0];
                    dst_is_nonplanar_cuarray = true;
                } else if cures != CUDA_SUCCESS {
                    ret = check_cu(cu, cures, "cures");
                    break; // C: goto fail
                }
                cpy.dst_memory_type = CU_MEMORYTYPE_ARRAY;
                cpy.dst_array = array;
            } else {
                ret = AVERROR_ENOSYS;
                break; // C: goto exit
            }
        } else {
            cpy.dst_memory_type = CU_MEMORYTYPE_HOST;
            cpy.dst_host = dst.data_offset[i];
        }

        ret = check_cu(
            cu,
            cu.cu_memcpy_2d_async(&cpy, stream),
            "cu->cuMemcpy2DAsync(&cpy, hwctx->stream)",
        );
        if ret < 0 {
            break; // C: goto fail
        }
        copy_queued = true;

        if src_is_nonplanar_cuarray || dst_is_nonplanar_cuarray {
            break;
        }
        i += 1;
    }

    // The caller may reuse host memory once the transfer returns.
    let sync_needed =
        cuda_frame_hw_frames_ctx(src).is_none() || cuda_frame_hw_frames_ctx(dst).is_none();
    if ret >= 0 && sync_needed {
        ret = check_cu(
            cu,
            cu.cu_stream_synchronize(stream),
            "cu->cuStreamSynchronize(hwctx->stream)",
        );
        if ret < 0 {
            // C: goto exit
            let _ = check_cu(
                cu,
                cu.cu_ctx_pop_current(&mut dummy),
                "cu->cuCtxPopCurrent(&dummy)",
            );
            return ret;
        }
    }

    // C: fail:
    if ret < 0 && copy_queued {
        let _ = check_cu(
            cu,
            cu.cu_stream_synchronize(stream),
            "cu->cuStreamSynchronize(hwctx->stream)",
        );
    }
    // C: exit:
    let _ = check_cu(
        cu,
        cu.cu_ctx_pop_current(&mut dummy),
        "cu->cuCtxPopCurrent(&dummy)",
    );
    ret
}

/// `static int cuda_transfer_data(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub fn cuda_transfer_data(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    cuda_transfer_data_ref(ctx, dst, src)
}

/// The body of [`cuda_transfer_data`] (C never mutates the frames context;
/// deviation 14).  Public so the oracle tests can drive it through an
/// `Arc<AVHWFramesContext>`.
pub fn cuda_transfer_data_ref(
    ctx: &AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    let (shift_height, cu, stream, cuda_ctx, sw_format) = {
        let priv_ = frames_priv(ctx);
        let hwctx_dev = frames_device_priv(ctx);
        let internal = hwctx_dev
            .internal
            .as_ref()
            .expect("device internal must be set");
        let cu = internal
            .cuda_dl
            .clone()
            .expect("cuda_dl must be set");
        (
            priv_.shift_height,
            cu,
            hwctx_dev.p.stream,
            hwctx_dev.p.cuda_ctx,
            ctx.sw_format,
        )
    };

    // C: const AVFrame *sw_frame = src->hw_frames_ctx ? dst : src;
    let src_is_hw = cuda_frame_hw_frames_ctx(src).is_some();

    // The device copies rows upwards through memory, so a bottom-up frame is
    // transferred through a top-down copy of it.
    {
        let src_fmt = cuda_frame_hw_format(src);
        let dst_fmt = cuda_frame_hw_format(dst);
        if (src_fmt != AV_PIX_FMT_NONE
            && src_fmt != AV_PIX_FMT_CUDA
            && src_fmt != AV_PIX_FMT_CUARRAY)
            || (dst_fmt != AV_PIX_FMT_NONE
                && dst_fmt != AV_PIX_FMT_CUDA
                && dst_fmt != AV_PIX_FMT_CUARRAY)
        {
            return AVERROR_ENOSYS;
        }
    }

    // C: for (i = 0; i < FF_ARRAY_ELEMS(sw_frame->linesize); i++)
    //        bottom_up |= sw_frame->linesize[i] < 0;
    let sw_linesize: &[i32; AV_NUM_DATA_POINTERS] = if src_is_hw {
        &dst.linesize
    } else {
        &src.linesize
    };
    let bottom_up = sw_linesize.iter().any(|&ls| ls < 0);

    // C: AVFrame *top_down = NULL, *bottom_up_dst = NULL;
    let mut top_down: Option<AVFrame> = None;
    let mut ret;

    if bottom_up {
        // C: top_down = av_frame_alloc();
        let mut td = av_frame_alloc();
        td.format = sw_format;
        td.width = ctx.width;
        td.height = ctx.height;
        // C: av_hwframe_get_transfer_buffer((src->hw_frames_ctx ? src : dst)->hw_frames_ctx, top_down)
        let hw_ctx = if src_is_hw {
            cuda_frame_hw_frames_ctx(src)
        } else {
            cuda_frame_hw_frames_ctx(dst)
        };
        let Some(hw_ctx) = hw_ctx else {
            // C would dereference NULL; the frames context is always set for
            // a bottom-up transfer (the software frame is the other side).
            return AVERROR_EINVAL;
        };
        ret = cuda_hwframe_get_transfer_buffer(&hw_ctx, &mut td);
        if ret < 0 {
            // C: goto free_top_down
            return ret;
        }
        td.width = src.width;
        td.height = src.height;
        top_down = Some(td);

        if !src_is_hw {
            // C: sw_frame == src
            av_image_copy2(
                top_down.as_mut().expect("set above"),
                src,
                sw_format,
                src.width,
                src.height,
            );
            // C: src = top_down;
            ret = cuda_transfer_planes(
                &*cu,
                cuda_ctx,
                stream,
                shift_height,
                sw_format,
                top_down.as_ref().expect("set above"),
                dst,
            );
        } else {
            // C: bottom_up_dst = dst; dst = top_down;
            ret = cuda_transfer_planes(
                &*cu,
                cuda_ctx,
                stream,
                shift_height,
                sw_format,
                src,
                top_down.as_mut().expect("set above"),
            );
            // C: if (bottom_up_dst && ret >= 0) av_image_copy2(bottom_up_dst, top_down)
            if ret >= 0 {
                av_image_copy2(
                    dst,
                    top_down.as_ref().expect("set above"),
                    sw_format,
                    src.width,
                    src.height,
                );
            }
        }
    } else {
        ret = cuda_transfer_planes(
            &*cu,
            cuda_ctx,
            stream,
            shift_height,
            sw_format,
            src,
            dst,
        );
    }

    // C: free_top_down: av_frame_free(&top_down);
    drop(top_down);
    ret
}

/// `static void cuda_device_uninit(AVHWDeviceContext *device_ctx)`.
pub fn cuda_device_uninit(device_ctx: &mut AVHWDeviceContext) {
    let hwctx = device_priv_mut(device_ctx);
    if let Some(internal) = hwctx.internal.take() {
        let cu = internal.cuda_dl.clone();
        if internal.is_allocated != 0 && hwctx.p.cuda_ctx != 0 {
            if internal.flags & AV_CUDA_USE_PRIMARY_CONTEXT != 0 {
                let cu = cu.expect("is_allocated implies cuda_dl loaded");
                let _ = check_cu(
                    &*cu,
                    cu.cu_device_primary_ctx_release(internal.cuda_device),
                    "cu->cuDevicePrimaryCtxRelease(hwctx->internal.cuda_device)",
                );
            } else if internal.flags & AV_CUDA_USE_CURRENT_CONTEXT == 0 {
                let cu = cu.expect("is_allocated implies cuda_dl loaded");
                let _ = check_cu(
                    &*cu,
                    cu.cu_ctx_destroy(hwctx.p.cuda_ctx),
                    "cu->cuCtxDestroy(hwctx->p.cuda_ctx)",
                );
            }
            hwctx.p.cuda_ctx = 0;
        }
        // cuda_free_functions(&hwctx->internal.cuda_dl);
        // memset(&hwctx->internal, 0, sizeof(hwctx->internal));
        // hwctx->p.internal = NULL;
        drop(internal.cuda_dl);
        // `internal` is dropped here; hwctx.internal is None (p.internal NULL).
    }
}

/// `static int cuda_device_init(AVHWDeviceContext *ctx)`.
pub fn cuda_device_init(ctx: &mut AVHWDeviceContext) -> i32 {
    let hwctx = device_priv_mut(ctx);
    // hwctx->p.internal = &hwctx->internal;
    if hwctx.internal.is_none() {
        hwctx.internal = Some(AVCUDADeviceContextInternal::default());
    }

    if hwctx.internal.as_ref().expect("set above").cuda_dl.is_none() {
        let ret = cuda_load_functions(
            &mut hwctx.internal.as_mut().expect("set above").cuda_dl,
            None,
        );
        if ret < 0 {
            av_log(None, AV_LOG_ERROR, "Could not dynamically load CUDA\n");
            // C: goto error -> cuda_device_uninit(ctx)
            cuda_device_uninit(ctx);
            return ret;
        }
    }

    0
}

/// `static int cuda_context_init(AVHWDeviceContext *device_ctx, int flags)`.
pub fn cuda_context_init(device_ctx: &mut AVHWDeviceContext, flags: i32) -> i32 {
    let hwctx = device_priv_mut(device_ctx);
    let internal = hwctx
        .internal
        .as_mut()
        .expect("device internal must be set");
    let cu = internal
        .cuda_dl
        .clone()
        .expect("cuda_dl must be set");
    let mut dummy: CUcontext = 0;
    let mut dev_active: i32 = 0;
    let mut dev_flags: u32 = 0;

    let desired_flags = CU_CTX_SCHED_BLOCKING_SYNC;

    internal.flags = flags;

    if flags & AV_CUDA_USE_PRIMARY_CONTEXT != 0 {
        let ret = check_cu(
            &*cu,
            cu.cu_device_primary_ctx_get_state(
                internal.cuda_device,
                &mut dev_flags,
                &mut dev_active,
            ),
            "cu->cuDevicePrimaryCtxGetState(hwctx->internal->cuda_device, &dev_flags, &dev_active)",
        );
        if ret < 0 {
            return ret;
        }

        if dev_active != 0 && dev_flags != desired_flags {
            av_log(
                None,
                AV_LOG_ERROR,
                "Primary context already active with incompatible flags.\n",
            );
            return AVERROR_ENOTSUP;
        } else if dev_flags != desired_flags {
            let ret = check_cu(
                &*cu,
                cu.cu_device_primary_ctx_set_flags(internal.cuda_device, desired_flags),
                "cu->cuDevicePrimaryCtxSetFlags(hwctx->internal->cuda_device, desired_flags)",
            );
            if ret < 0 {
                return ret;
            }
        }

        let ret = check_cu(
            &*cu,
            cu.cu_device_primary_ctx_retain(&mut hwctx.p.cuda_ctx, internal.cuda_device),
            "cu->cuDevicePrimaryCtxRetain(&hwctx->cuda_ctx, hwctx->internal->cuda_device)",
        );
        if ret < 0 {
            return ret;
        }
    } else if flags & AV_CUDA_USE_CURRENT_CONTEXT != 0 {
        let ret = check_cu(
            &*cu,
            cu.cu_ctx_get_current(&mut hwctx.p.cuda_ctx),
            "cu->cuCtxGetCurrent(&hwctx->cuda_ctx)",
        );
        if ret < 0 {
            return ret;
        }
        av_log(None, AV_LOG_INFO, "Using current CUDA context.\n");
    } else {
        let ret = check_cu(
            &*cu,
            cu.cu_ctx_create(&mut hwctx.p.cuda_ctx, desired_flags, internal.cuda_device),
            "cu->cuCtxCreate(&hwctx->cuda_ctx, desired_flags, hwctx->internal->cuda_device)",
        );
        if ret < 0 {
            return ret;
        }

        let _ = check_cu(
            &*cu,
            cu.cu_ctx_pop_current(&mut dummy),
            "cu->cuCtxPopCurrent(&dummy)",
        );
    }

    internal.is_allocated = 1;

    // Setting stream to NULL will make functions automatically use the default CUstream
    hwctx.p.stream = 0;

    0
}

/// `static int cuda_flags_from_opts(AVHWDeviceContext *device_ctx, AVDictionary *opts, int *flags)`.
pub fn cuda_flags_from_opts(
    _device_ctx: &AVHWDeviceContext,
    opts: Option<&AVDictionary>,
    flags: &mut i32,
) -> i32 {
    let primary_ctx_opt = av_dict_get(opts, "primary_ctx", None, 0);
    let current_ctx_opt = av_dict_get(opts, "current_ctx", None, 0);

    let mut use_primary_ctx: i32 = 0;
    let mut use_current_ctx: i32 = 0;
    if let Some(e) = primary_ctx_opt {
        // C: strtol(primary_ctx_opt->value, NULL, 10) truncated to int
        use_primary_ctx = strtol(e.value.as_deref().unwrap_or(""), 10) as i32;
    }
    if let Some(e) = current_ctx_opt {
        use_current_ctx = strtol(e.value.as_deref().unwrap_or(""), 10) as i32;
    }

    if use_primary_ctx != 0 && use_current_ctx != 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            "Requested both primary and current CUDA context simultaneously.\n",
        );
        return AVERROR_EINVAL;
    }

    if primary_ctx_opt.is_some() && use_primary_ctx != 0 {
        av_log(None, AV_LOG_VERBOSE, "Using CUDA primary device context\n");
        *flags |= AV_CUDA_USE_PRIMARY_CONTEXT;
    } else if primary_ctx_opt.is_some() {
        av_log(
            None,
            AV_LOG_VERBOSE,
            "Disabling use of CUDA primary device context\n",
        );
        *flags &= !AV_CUDA_USE_PRIMARY_CONTEXT;
    }

    if current_ctx_opt.is_some() && use_current_ctx != 0 {
        av_log(None, AV_LOG_VERBOSE, "Using CUDA current device context\n");
        *flags |= AV_CUDA_USE_CURRENT_CONTEXT;
    } else if current_ctx_opt.is_some() {
        av_log(
            None,
            AV_LOG_VERBOSE,
            "Disabling use of CUDA current device context\n",
        );
        *flags &= !AV_CUDA_USE_CURRENT_CONTEXT;
    }

    0
}

/// `static int cuda_device_create(AVHWDeviceContext *device_ctx, const char *device, AVDictionary *opts, int flags)`.
pub fn cuda_device_create(
    device_ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    mut flags: i32,
) -> i32 {
    let mut ret;
    let mut device_idx: i32 = 0;

    ret = cuda_flags_from_opts(device_ctx, opts, &mut flags);
    if ret < 0 {
        cuda_device_uninit(device_ctx);
        return ret;
    }

    if let Some(device) = device {
        device_idx = strtol(device, 0) as i32;
    }

    ret = cuda_device_init(device_ctx);
    if ret < 0 {
        cuda_device_uninit(device_ctx);
        return ret;
    }

    let hwctx = device_priv_mut(device_ctx);
    let internal = hwctx
        .internal
        .as_mut()
        .expect("device internal must be set");
    let cu = internal
        .cuda_dl
        .clone()
        .expect("cuda_dl must be set");

    ret = check_cu(&*cu, cu.cu_init(0), "cu->cuInit(0)");
    if ret < 0 {
        cuda_device_uninit(device_ctx);
        return ret;
    }

    ret = check_cu(
        &*cu,
        cu.cu_device_get(&mut internal.cuda_device, device_idx),
        "cu->cuDeviceGet(&hwctx->internal->cuda_device, device_idx)",
    );
    if ret < 0 {
        cuda_device_uninit(device_ctx);
        return ret;
    }

    ret = cuda_context_init(device_ctx, flags);
    if ret < 0 {
        cuda_device_uninit(device_ctx);
        return ret;
    }

    0
}

/// `static int cuda_device_derive(AVHWDeviceContext *device_ctx, AVHWDeviceContext *src_ctx, AVDictionary *opts, int flags)`.
pub fn cuda_device_derive(
    device_ctx: &mut AVHWDeviceContext,
    src_ctx: &mut AVHWDeviceContext,
    opts: Option<&AVDictionary>,
    mut flags: i32,
) -> i32 {
    let mut ret;
    let mut src_uuid: Option<[u8; 16]> = None;

    ret = cuda_flags_from_opts(device_ctx, opts, &mut flags);
    if ret < 0 {
        cuda_device_uninit(device_ctx);
        return ret;
    }

    match src_ctx.type_ {
        AV_HWDEVICE_TYPE_VULKAN if CONFIG_VULKAN != 0 => {
            let vkctx = src_ctx
                .hwctx
                .as_ref()
                .expect("AVHWDeviceContext.hwctx must be set")
                .downcast_ref::<AVVulkanDeviceContext>()
                .expect("hwctx must be an AVVulkanDeviceContext");
            let prop_fn = vkctx
                .get_physical_device_properties2
                .expect("vkGetPhysicalDeviceProperties2 must be available");
            // C: vk_idp = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
            let vk_idp = VkPhysicalDeviceIDProperties {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
                ..Default::default()
            };
            // C: vk_dev_props = { .sType = ..., .pNext = &vk_idp };
            let mut vk_dev_props = VkPhysicalDeviceProperties2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                id_properties: Some(Box::new(vk_idp)),
            };
            prop_fn(vkctx.phys_dev, &mut vk_dev_props);
            // C: src_uuid = vk_idp.deviceUUID;
            if let Some(idp) = vk_dev_props.id_properties.as_ref() {
                src_uuid = Some(idp.device_uuid);
            }
        }
        _ => {
            ret = AVERROR_ENOSYS;
            cuda_device_uninit(device_ctx);
            return ret;
        }
    }

    let Some(src_uuid) = src_uuid else {
        av_log(
            None,
            AV_LOG_ERROR,
            "Failed to get UUID of source device.\n",
        );
        ret = AVERROR_EINVAL;
        cuda_device_uninit(device_ctx);
        return ret;
    };

    ret = cuda_device_init(device_ctx);
    if ret < 0 {
        cuda_device_uninit(device_ctx);
        return ret;
    }

    let hwctx = device_priv_mut(device_ctx);
    let internal = hwctx
        .internal
        .as_mut()
        .expect("device internal must be set");
    let cu = internal
        .cuda_dl
        .clone()
        .expect("cuda_dl must be set");

    ret = check_cu(&*cu, cu.cu_init(0), "cu->cuInit(0)");
    if ret < 0 {
        cuda_device_uninit(device_ctx);
        return ret;
    }

    let mut device_count: i32 = 0;
    ret = check_cu(
        &*cu,
        cu.cu_device_get_count(&mut device_count),
        "cu->cuDeviceGetCount(&device_count)",
    );
    if ret < 0 {
        cuda_device_uninit(device_ctx);
        return ret;
    }

    internal.cuda_device = -1;
    let mut i = 0i32;
    while i < device_count {
        let mut dev: CUdevice = 0;
        let mut uuid = CUuuid::default();

        ret = check_cu(&*cu, cu.cu_device_get(&mut dev, i), "cu->cuDeviceGet(&dev, i)");
        if ret < 0 {
            cuda_device_uninit(device_ctx);
            return ret;
        }

        ret = check_cu(
            &*cu,
            cu.cu_device_get_uuid(&mut uuid, dev),
            "cu->cuDeviceGetUuid(&uuid, dev)",
        );
        if ret < 0 {
            cuda_device_uninit(device_ctx);
            return ret;
        }

        // memcmp(src_uuid, uuid.bytes, sizeof(uuid.bytes)) == 0
        if src_uuid == uuid.bytes {
            internal.cuda_device = dev;
            break;
        }
        i += 1;
    }

    if internal.cuda_device == -1 {
        av_log(None, AV_LOG_ERROR, "Could not derive CUDA device.\n");
        ret = AVERROR_ENODEV;
        cuda_device_uninit(device_ctx);
        return ret;
    }

    ret = cuda_context_init(device_ctx, flags);
    if ret < 0 {
        cuda_device_uninit(device_ctx);
        return ret;
    }

    0
}

/// Core glue (hwcontext.c `av_hwframe_ctx_init()` tail, provisional):
/// `if (ctxi->pool_internal && !ctx->pool) ctx->pool = ctxi->pool_internal;`.
///
/// [`cuda_frames_init`] only fills `pool_internal` (exactly like C); the
/// core adopts it as the public `pool`.  Callers drive the two-step flow
/// explicitly: `cuda_frames_init(ctx)` then `cuda_frames_ctx_adopt_pool(ctx)`.
pub fn cuda_frames_ctx_adopt_pool(ctx: &mut AVHWFramesContext) {
    if ctx.pool.is_none() {
        ctx.pool = ctx.pool_internal.clone();
    }
}

/// Core glue (hwcontext.c `av_hwframe_get_buffer()`, non-derived path,
/// provisional): set `frame->hw_frames_ctx`, check the pool, then run
/// [`cuda_get_buffer`]; on failure clear `hw_frames_ctx` again.
pub fn cuda_hwframe_get_buffer(hwframe_ctx: &Arc<AVHWFramesContext>, frame: &mut AVFrame) -> i32 {
    if hwframe_ctx.pool.is_none() {
        return AVERROR_EINVAL;
    }
    cuda_frame_set_hw_frames_ctx(frame, Some(hwframe_ctx.clone()));
    let ret = cuda_get_buffer_ref(hwframe_ctx, frame);
    if ret < 0 {
        cuda_frame_set_hw_frames_ctx(frame, None);
    }
    ret
}

/// `void av_hwframe_constraints_free(AVHWFramesConstraints **constraints)`
/// (hwcontext.c; the `Vec` fields free themselves when the struct is
/// dropped, so this just releases the caller's handle).
pub fn av_hwframe_constraints_free(constraints: &mut Option<AVHWFramesConstraints>) {
    *constraints = None;
}

/// `const HWContextType ff_hwcontext_type_cuda` (hwcontext_cuda.c).
///
/// `.pix_fmts` is the C compound literal
/// `(const enum AVPixelFormat[]){ AV_PIX_FMT_CUDA, AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NONE }`
/// (with `HAVE_FFNVCODEC_CUARRAY`).
pub const FF_HWCONTEXT_TYPE_CUDA: HWContextType = HWContextType {
    type_: AV_HWDEVICE_TYPE_CUDA,
    name: "CUDA",
    pix_fmts: if HAVE_FFNVCODEC_CUARRAY != 0 {
        &[AV_PIX_FMT_CUDA, AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NONE]
    } else {
        &[AV_PIX_FMT_CUDA, AV_PIX_FMT_NONE]
    },
    device_hwctx_size: core::mem::size_of::<CUDADeviceContext>(),
    device_hwconfig_size: core::mem::size_of::<AVCUDAHWConfig>(),
    frames_hwctx_size: core::mem::size_of::<CUDAFramesContext>(),
    device_create: Some(cuda_device_create),
    device_derive: Some(cuda_device_derive),
    device_init: Some(cuda_device_init),
    device_uninit: Some(cuda_device_uninit),
    frames_get_constraints: Some(cuda_frames_get_constraints),
    frames_init: Some(cuda_frames_init),
    frames_uninit: Some(cuda_frames_uninit),
    frames_get_buffer: Some(cuda_get_buffer),
    transfer_buffer_alloc: Some(cuda_transfer_buffer_alloc),
    transfer_get_formats: Some(cuda_transfer_get_formats),
    transfer_data_to: Some(cuda_transfer_data),
    transfer_data_from: Some(cuda_transfer_data),
    map_to: None,
    map_from: None,
    frames_derive_to: None,
    frames_derive_from: None,
};

// ======================================================================
// Unit tests (the differential oracle suite is
// tests/oracle_util_hwcontext_cuda.rs)
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixfmt::{AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE};

    #[test]
    fn descriptor_fields() {
        let t = &FF_HWCONTEXT_TYPE_CUDA;
        assert_eq!(t.type_, AV_HWDEVICE_TYPE_CUDA);
        assert_eq!(t.name, "CUDA");
        assert_eq!(
            t.pix_fmts,
            &[AV_PIX_FMT_CUDA, AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NONE]
        );
        assert_eq!(t.device_hwctx_size, core::mem::size_of::<CUDADeviceContext>());
        assert_eq!(t.device_hwconfig_size, core::mem::size_of::<AVCUDAHWConfig>());
        assert_eq!(t.frames_hwctx_size, core::mem::size_of::<CUDAFramesContext>());
        assert!(t.device_create.is_some());
        assert!(t.device_derive.is_some());
        assert!(t.device_init.is_some());
        assert!(t.device_uninit.is_some());
        assert!(t.frames_get_constraints.is_some());
        assert!(t.frames_init.is_some());
        assert!(t.frames_uninit.is_some());
        assert!(t.frames_get_buffer.is_some());
        assert!(t.transfer_buffer_alloc.is_some());
        assert!(t.transfer_get_formats.is_some());
        assert!(t.transfer_data_to.is_some());
        assert!(t.transfer_data_from.is_some());
        assert!(t.map_to.is_none());
        assert!(t.map_from.is_none());
    }

    #[test]
    fn array_format_mapping() {
        assert_eq!(cuda_array_format_for_pix_fmt(AV_PIX_FMT_NV12), CU_AD_FORMAT_NV12);
        assert_eq!(cuda_array_format_for_pix_fmt(AV_PIX_FMT_YUV420P), CU_AD_FORMAT_UINT8_PLANAR_420);
        assert_eq!(cuda_array_format_for_pix_fmt(AV_PIX_FMT_YUV420P10LE), CU_AD_FORMAT_UINT16_PLANAR_420);
        assert_eq!(cuda_array_format_for_pix_fmt(AV_PIX_FMT_P010), CU_AD_FORMAT_P016);
        assert_eq!(cuda_array_format_for_pix_fmt(AV_PIX_FMT_RGB32), CU_AD_FORMAT_UNSIGNED_INT8);
        assert_eq!(cuda_array_format_for_pix_fmt(AV_PIX_FMT_CUDA), 0);
        assert_eq!(cuda_array_format_for_pix_fmt(AV_PIX_FMT_NONE), 0);
        assert_eq!(cuda_array_numchannels_for_pix_fmt(AV_PIX_FMT_RGB32), 4);
        assert_eq!(cuda_array_numchannels_for_pix_fmt(AV_PIX_FMT_NV12), 3);
    }

    #[test]
    fn elem_size() {
        assert_eq!(ff_cuda_cuarray_elem_size(CU_AD_FORMAT_UNSIGNED_INT8), 1);
        assert_eq!(ff_cuda_cuarray_elem_size(CU_AD_FORMAT_SIGNED_INT8), 1);
        assert_eq!(ff_cuda_cuarray_elem_size(CU_AD_FORMAT_UNSIGNED_INT16), 2);
        assert_eq!(ff_cuda_cuarray_elem_size(CU_AD_FORMAT_HALF), 2);
        assert_eq!(ff_cuda_cuarray_elem_size(CU_AD_FORMAT_FLOAT), 4);
        assert_eq!(ff_cuda_cuarray_elem_size(CU_AD_FORMAT_NV12), 0);
    }

    #[test]
    fn strtol_cases() {
        assert_eq!(strtol("0", 10), 0);
        assert_eq!(strtol("1", 10), 1);
        assert_eq!(strtol("-1", 10), -1);
        assert_eq!(strtol("  +42xyz", 10), 42);
        assert_eq!(strtol("0x10", 0), 16);
        assert_eq!(strtol("010", 0), 8);
        assert_eq!(strtol("0", 0), 0);
        assert_eq!(strtol("", 10), 0);
        assert_eq!(strtol("abc", 10), 0);
        assert_eq!(strtol("9999999999999999999999", 10), i64::MAX);
        assert_eq!(strtol("-9999999999999999999999", 10), i64::MIN);
    }

    #[test]
    fn constraints_basic() {
        let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_CUDA);
        let mut c = AVHWFramesConstraints::default();
        assert_eq!(cuda_frames_get_constraints(&mut dev, None, &mut c), 0);
        let hw = c.valid_hw_formats.as_ref().unwrap();
        assert_eq!(hw, &[AV_PIX_FMT_CUDA, AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NONE]);
        let sw = c.valid_sw_formats.as_ref().unwrap();
        assert_eq!(sw.last(), Some(&AV_PIX_FMT_NONE));
        assert!(sw.contains(&AV_PIX_FMT_VULKAN));
        assert!(!sw.contains(&AV_PIX_FMT_CUDA));
        assert!(!sw.contains(&AV_PIX_FMT_CUARRAY));

        let cfg = AVCUDAHWConfig { hw_format: AV_PIX_FMT_CUARRAY };
        let mut c = AVHWFramesConstraints::default();
        assert_eq!(cuda_frames_get_constraints(&mut dev, Some(&cfg), &mut c), 0);
        assert_eq!(
            c.valid_hw_formats.as_ref().unwrap(),
            &[AV_PIX_FMT_CUARRAY, AV_PIX_FMT_NONE]
        );
        let sw = c.valid_sw_formats.as_ref().unwrap();
        assert_eq!(sw.first(), Some(&AV_PIX_FMT_YUV420P));
        assert!(sw.contains(&AV_PIX_FMT_NV12));
        assert!(!sw.contains(&AV_PIX_FMT_VULKAN));
    }

    #[test]
    fn descriptor_roundtrip() {
        let d = AVCUDAArrayFrameDescriptor { array: 0x1234, index: -7 };
        let v = encode_cuda_array_descriptor(&d);
        assert_eq!(v.len(), core::mem::size_of::<AVCUDAArrayFrameDescriptor>());
        let back = decode_cuda_array_descriptor(&v).unwrap();
        assert_eq!(back, d);
        assert!(decode_cuda_array_descriptor(&[]).is_none());
        assert!(decode_cuda_array_descriptor(&[0u8; 8]).is_none());
    }
}
