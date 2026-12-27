/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software: you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

//! `libavutil/hwcontext_qsv.c` + `hwcontext_qsv.h` (FFmpeg release/9.1) —
//! the Intel QSV (Quick Sync Video) hardware context: the device/frames
//! contexts, the AVPixelFormat <-> MFX FourCC translation table, the
//! software <-> hardware transfer callbacks (upload/download through an
//! internal VPP session), the frame mapping (VAAPI / D3D11VA / DXVA2 child
//! devices), the fixed/dynamic frame pools and the `ff_hwcontext_type_qsv`
//! descriptor.
//!
//! # Source fidelity
//!
//! Every function is a literal port of the corresponding function in
//! `libavutil/hwcontext_qsv.c` (release/9.1), including the exact
//! `AVERROR`/`mfxStatus` return values, the log messages, the `goto fail`
//! cleanup order and the upstream quirks (the `MFX_IMPL_VIA_MASK` dispatch,
//! the 16-pixel realignment of upload/download frames, the
//! `qsv_fill_border` right/bottom padding, the `frame_get_hdl` conditional
//! second handle).  The MFX ABI types and constants come from the oneVPL
//! headers (`mfxvideo.h` / `mfxstructures.h` / `mfxcommon.h` / `mfxdefs.h` /
//! `mfxdispatcher.h`); the public `AVQSVDeviceContext` /
//! `AVQSVFramesContext` from `libavutil/hwcontext_qsv.h`; the child device
//! contexts from `hwcontext_vaapi.h` / `hwcontext_d3d11va.h` /
//! `hwcontext_dxva2.h`; the `AVHWDeviceContext` / `AVHWFramesContext` /
//! `AVHWFramesConstraints` / `HWContextType` / `HWMapDescriptor` shells from
//! `libavutil/hwcontext.h` + `hwcontext_internal.h`.
//!
//! | C                                                        | Rust |
//! |----------------------------------------------------------|------|
//! | `mfxSession`, `mfxLoader`, `mfxConfig`, `mfxSyncPoint`   | `u64` handles (0 = NULL) into the [`MfxApi`] state |
//! | `mfxHDL` (`void *`)                                      | [`MfxHDL`] enum (VAAPI surface-id cell / D3D token / device) |
//! | `mfxMemId` (`void *`, cast to `mfxHDLPair *`)            | [`MfxMemId`] enum (`Pair(Arc<Mutex<MfxHDLPair>>)` / `Infinite` / `Raw`) |
//! | `mfxFrameData.Y/UV/V/A` (unions of pointers)             | `usize` numeric mirrors of the C pointers |
//! | `enum AVPixelFormat`                                     | `i32` (crate convention, `pixfmt.rs`) |
//! | `enum AVHWDeviceType`                                    | [`AVHWDeviceType`] (`#[repr(i32)]` enum) |
//! | MFX entry points (`MFXQueryIMPL`, `MFXVideoVPP_*`, ...)  | [`MfxApi`] trait methods (deviation 1) |
//! | `av_buffer_pool_init2(sizeof(mfxFrameSurface1), ctx, qsv_pool_alloc, NULL)` | [`crate::buffer::av_buffer_pool_init2`] with a snapshotted [`QSVPoolOpaque`] |
//! | `ffhwframesctx(ctx)->pool_internal`                      | [`AVHWFramesContext::pool_internal`] |
//! | `ff_hwframe_map_create(...)`                             | local [`ff_hwframe_map_create`] (hwcontext.c is not part of this module) |
//! | `AVQSVFramesContext.surfaces` / `.info`                  | shared `Arc<Mutex<Vec<MfxFrameSurface1>>>` / copy of `frame_info` (deviation 5) |
//!
//! # Build-time configuration (C `#if`s)
//!
//! The C file is compiled with `CONFIG_VAAPI`, `CONFIG_D3D11VA`,
//! `CONFIG_DXVA2`, `HAVE_PTHREADS` and the oneVPL API version
//! (`MFX_VERSION_MAJOR >= 2`) from `config.h`.  This crate has no configure
//! step, so they are constants with the values of the oracle build
//! (`--enable-libvpl --enable-vaapi --enable-dxva2 --enable-d3d11va`):
//!
//! * [`CONFIG_VAAPI`] = 1 — the VAAPI child-device branches and the
//!   `UYVY422` table entry are compiled in.
//! * [`CONFIG_D3D11VA`] = 1 — the D3D11VA child-device branches are compiled in.
//! * [`CONFIG_DXVA2`] = 1 — the DXVA2 child-device branches are compiled in.
//! * [`QSV_ONEVPL`] = 1 (`MFX_VERSION_MAJOR = 2`, `MFX_VERSION_MINOR = 0`) —
//!   the oneVPL loader path (`MFXLoad`/`MFXCreateConfig`/...) is active and
//!   `QSV_HAVE_OPAQUE` is 0 (the legacy opaque-surface-allocation path is
//!   ported but dead, exactly as upstream builds it).
//! * [`HAVE_PTHREADS`] = 1 — `session_lock` is a `Mutex<()>`.
//!
//! # Safe-Rust adaptations (documented deviations)
//!
//! The crate is `#![forbid(unsafe_code)]`, so a few C idioms that are
//! undefined-behaviour-free in C but require `unsafe` in Rust are modelled
//! differently.  Observable behaviour (return codes, call sequences, surface
//! properties, pixel data) is unchanged:
//!
//! 1. **MFX boundary.**  The C file calls the oneVPL/Media-SDK entry points
//!    (`MFXQueryIMPL`, `MFXInit`, `MFXVideoVPP_RunFrameVPPAsync`, ...)
//!    directly.  Rust cannot link the Intel SDK without FFI, so every entry
//!    point is a method of the [`MfxApi`] trait.  [`SimulatedMfxApi`] is a
//!    complete in-Rust simulation of the MFX ABI surface used here (sessions,
//!    loaders, configs, sync points, VPP request recording); the oracle tests
//!    drive the code with it (or a recording mock).  A future FFI layer
//!    implements [`MfxApi`] by forwarding to the real SDK.
//! 2. **Handles.**  C `mfxSession`/`mfxLoader`/`mfxConfig`/`mfxSyncPoint`
//!    are opaque pointers; the port uses `u64` handles (0 = NULL) into the
//!    [`MfxApi`] state, preserving the NULL checks and pointer identity
//!    comparisons.  `mfxHDL` is an enum (the VAAPI `VASurfaceID *` becomes
//!    `Arc<Mutex<VASurfaceID>>`, D3D handles are tokens) and `mfxMemId` is an
//!    enum (`mfxHDLPair *` becomes `Arc<Mutex<MfxHDLPair>>`, `MFX_INFINITE`
//!    the sentinel) so the C pointer casts never need `unsafe`.
//! 3. **Surface handle encoding.**  C stores the `mfxFrameSurface1 *` *as
//!    the frame buffer data pointer* and reads it back as
//!    `(mfxFrameSurface1 *)frame->data[3]`.  Safe Rust cannot manufacture a
//!    `Vec<u8>` whose data pointer is an arbitrary address, so the surface is
//!    carried two ways, both written by [`qsv_get_buffer`]: a copy of the
//!    184-byte `mfxFrameSurface1` is the *content* of `frame.buf[0]` (this
//!    is what the transfer/map functions read back), and
//!    `frame.data_offset[3]` holds the surface *index* (the numeric mirror of
//!    C's `data[3]` pointer).  Mapped frames (`qsv_fixed_pool_map_to`,
//!    `qsv_dynamic_pool_map_to`) store the surface copy in `buf[3]` and the
//!    raw child handle value in `data_offset[3]`.
//! 4. **Surface lifetime.**  C's frame `buf[0]` is the pool `AVBufferRef`
//!    itself, so dropping the last frame reference returns the buffer to the
//!    pool (and, for dynamic pools, runs `qsv_pool_release` at pool
//!    destruction).  The crate's `AVFrame.buf[0]` is the simplified
//!    `frame::AVBuffer` (an `Arc<Vec<u8>>` with no free callback), so the
//!    owning [`crate::buffer::AVBufferRef`] is moved into `frame.opaque`
//!    (`AVOpaque::new(buf)`), the same model as the VAAPI/DXVA2 backends.
//!    `frame.rs` propagates `opaque` through `av_frame_ref`/
//!    `av_frame_replace`/`av_frame_clone`/`av_frame_move_ref` and drops it in
//!    `av_frame_unref`, so the lifetime matches C.  **Limit:** QSV frames
//!    must not have their `opaque` field overwritten by user code (in C,
//!    `opaque` is a free user field).
//! 5. **Pool opaque snapshot.**  C passes the `AVHWFramesContext *` itself as
//!    the `av_buffer_pool_init2` opaque and re-derives `surfaces_internal` /
//!    `nb_surfaces_used` / `mem_ids` through `ctx->hwctx` in the alloc
//!    callbacks.  Rust cannot store a non-owning reference to the context
//!    inside the pool (self-referential cycle), so [`qsv_init_pool`]
//!    snapshots the shared state into [`QSVPoolOpaque`]: the surface array,
//!    the handle-pair array, the `mem_ids` array and the
//!    `nb_surfaces_used` counter are `Arc`-shared with the
//!    [`QSVFramesContext`], so the allocator observes the same live state C
//!    would.  The C contract forbids mutating the frames context after init.
//! 6. **`AVQSVFramesContext.surfaces` / `.info`.**  C aliases
//!    `surfaces_internal` / `&s->frame_info` through the public struct.  The
//!    port shares the surface array as an `Arc<Mutex<Vec<..>>>` and copies
//!    the write-once `frame_info` (the C code never mutates it after
//!    `qsv_init_pool`).
//! 7. **`av_frame_alloc()` is infallible** in this crate (returns `AVFrame`,
//!    not `Option`), so the C `av_frame_alloc() == NULL` OOM checks are dead
//!    code here; `av_calloc`/`av_mallocz` OOM is still modelled.
//! 8. **`frame->extended_data = frame->data`** is a no-op: the crate's
//!    `AVFrame` has no `extended_data` pointer (it uses `data_offset` /
//!    `extended_data_offset`).
//! 9. **Log context.**  `av_log(ctx, ...)` is emitted as `av_log(None, ...)`:
//!    the `AVClass`-based item name / log-level offset of the
//!    hwdevice/hwframe contexts (defined in `hwcontext.c`, not ported) is not
//!    modelled.  The message text, level and order are preserved.
//! 10. **Core lifecycle.**  `libavutil/hwcontext.c` (PENDING upstream, marked
//!     not-feasible for the safe-Rust clean room) is not part of this file.
//!     The backend callbacks are exposed with their C names and take the
//!     context explicitly; [`qsv_frames_ctx_adopt_pool`] is the one line of
//!     `av_hwframe_ctx_init` tail needed to adopt `pool_internal` as the
//!     public `pool`.  The local [`av_hwdevice_ctx_alloc`]/[`av_hwframe_ctx_alloc`]
//!     shells create the child VAAPI/D3D11VA/DXVA2 contexts with simulated
//!     (dummy) surfaces.
//! 11. **`av_mallocz` OOM paths.**  The C metadata allocations (the surfaces
//!     array, the handle-pair array, `mem_ids`, the transfer format list,
//!     `QSVDevicePriv`) are modelled with the crate's `av_calloc`/
//!     `av_mallocz`/`av_malloc_array` so the process-wide `av_max_alloc` OOM
//!     injection behaves like C.  The Rust struct sizes differ from the C ABI
//!     sizes; the OOM *threshold* therefore differs (documented per call
//!     site).
//! 12. **`strtol`.**  [`choose_implementation`] uses a literal C `strtol`
//!     port (base 0: `0x` hex, leading `0` octal, else decimal; optional
//!     sign; leading whitespace skipped; overflow saturates to `i64::MIN`/
//!     `i64::MAX` like the MSVC CRT).
//!
//! # Limits
//!
//! * No real Intel MFX/oneVPL runtime is linked: all entry points go through
//!   [`MfxApi`].  The oracle tests drive the code with [`SimulatedMfxApi`].
//! * No real VAAPI/D3D11VA/DXVA2 driver is linked: the child device contexts
//!   are created with simulated dummy surfaces (deviation 10).
//! * `sizeof(QSVDeviceContext)` / `sizeof(QSVFramesContext)` in the
//!   descriptor are the Rust struct sizes, not the C ABI sizes.
//! * The mapped-frame write-back limitation of the crate's `AVFrame` model:
//!   writes through a mapped frame's planes do not reach the child surface
//!   (C aliases; the port snapshots at map time).
//! * `av_frame_is_writable` on a QSV frame reports the `buf[0]` Arc count;
//!   the C pool buffer (with its no-op free callback) lives in `opaque`.
//!
//! Oracle: `tests/oracle_util_hwcontext_qsv.rs` — hex fixtures extracted
//! from the oneVPL headers by a gcc-compiled C extractor (constants, struct
//! sizes/offsets), the `supported_pixel_formats` table, behavioural tests
//! against [`SimulatedMfxApi`], and the real FFmpeg 9.1 CLI (`-pix_fmts`,
//! `-hwaccels`, `-h full`).

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::buffer::{
    av_buffer_create, av_buffer_pool_get, av_buffer_pool_init2, AVBufferOpaque, AVBufferPool,
    AVBufferRef,
};
use crate::error::averror;
use crate::frame::{
    av_frame_alloc, av_frame_copy, av_frame_get_buffer, av_frame_ref, av_frame_unref, AVBuffer,
    AVFrame, AVOpaque,
};
use crate::imgutils::{av_image_get_linesize, ceil_rshift, ffalign};
use crate::log::{av_log, AV_LOG_ERROR, AV_LOG_VERBOSE, AV_LOG_WARNING};
use crate::mem::{av_malloc_array, av_memcpy_backptr};
use crate::opt::{av_dict_get, av_dict_set, AVDictionary};
use crate::pixdesc_data::av_pix_fmt_desc_get;
use crate::pixfmt::{
    AV_PIX_FMT_BGRA, AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_P010LE,
    AV_PIX_FMT_PAL8, AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUYV422, AV_PIX_FMT_YUV420P,
};

// AVPixelFormat values that `crate::pixfmt` does not define as constants (it
// only defines a subset; the rest live in its name/flag tables).  These are
// the exact `pixfmt.h` enum integers, verified against `ffprobe -pix_fmts`.
/// `AV_PIX_FMT_VAAPI` (44).
pub const AV_PIX_FMT_VAAPI: i32 = 44;
/// `AV_PIX_FMT_DXVA2_VLD` (51).
pub const AV_PIX_FMT_DXVA2_VLD: i32 = 51;
/// `AV_PIX_FMT_QSV` (114).
pub const AV_PIX_FMT_QSV: i32 = 114;
/// `AV_PIX_FMT_D3D11` (171).
pub const AV_PIX_FMT_D3D11: i32 = 171;
/// `AV_PIX_FMT_Y210LE` (192).
pub const AV_PIX_FMT_Y210LE: i32 = 192;
/// `AV_PIX_FMT_VUYX` (208).
pub const AV_PIX_FMT_VUYX: i32 = 208;
/// `AV_PIX_FMT_P012LE` (209).
pub const AV_PIX_FMT_P012LE: i32 = 209;
/// `AV_PIX_FMT_Y212LE` (212).
pub const AV_PIX_FMT_Y212LE: i32 = 212;
/// `AV_PIX_FMT_XV30LE` (214).
pub const AV_PIX_FMT_XV30LE: i32 = 214;
/// `AV_PIX_FMT_XV36LE` (216).
pub const AV_PIX_FMT_XV36LE: i32 = 216;
use crate::time::av_usleep;

// POSIX errno via AVERROR(e) = -(e) (errno.h).  Kept local: error.rs only
// carries the FFERRTAG family.
/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOSYS)`.
pub const AVERROR_ENOSYS: i32 = averror(38);
/// `AVERROR(EXDEV)`.
pub const AVERROR_EXDEV: i32 = averror(18);
/// `AVERROR(UNKNOWN)`.
pub const AVERROR_UNKNOWN: i32 = crate::error::AVERROR_UNKNOWN;

// ======================================================================
// hwcontext.h — enums & flags (crate convention: C enums are i32)
// ======================================================================

/// `enum AVHWDeviceType` (hwcontext.h), in declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum AVHWDeviceType {
    /// `AV_HWDEVICE_TYPE_NONE`.
    None = 0,
    /// `AV_HWDEVICE_TYPE_VDPAU`.
    Vdpau = 1,
    /// `AVHWDeviceType::Cuda`.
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
/// `AV_HWDEVICE_TYPE_VAAPI`.
pub const AV_HWDEVICE_TYPE_VAAPI: AVHWDeviceType = AVHWDeviceType::Vaapi;
/// `AV_HWDEVICE_TYPE_DXVA2`.
pub const AV_HWDEVICE_TYPE_DXVA2: AVHWDeviceType = AVHWDeviceType::Dxva2;
/// `AV_HWDEVICE_TYPE_QSV`.
pub const AV_HWDEVICE_TYPE_QSV: AVHWDeviceType = AVHWDeviceType::Qsv;
/// `AV_HWDEVICE_TYPE_D3D11VA`.
pub const AV_HWDEVICE_TYPE_D3D11VA: AVHWDeviceType = AVHWDeviceType::D3d11va;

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

// ======================================================================
// Build-time configuration constants (see module docs)
// ======================================================================

/// `CONFIG_VAAPI` (oracle build: enabled).
pub const CONFIG_VAAPI: bool = true;
/// `CONFIG_D3D11VA` (oracle build: enabled).
pub const CONFIG_D3D11VA: bool = true;
/// `CONFIG_DXVA2` (oracle build: enabled).
pub const CONFIG_DXVA2: bool = true;
/// `HAVE_PTHREADS` (Windows MSVC build: enabled).
pub const HAVE_PTHREADS: bool = true;
/// `MFX_VERSION_MAJOR` (oneVPL 2.x).
pub const MFX_VERSION_MAJOR: u32 = 2;
/// `MFX_VERSION_MINOR` (the port targets the minimum oneVPL 2.0 API; the
/// oracle build's libvpl is 2.x — only `QSV_VERSION_ATLEAST(1, 31)` and
/// `QSV_VERSION_ATLEAST(2, 0)` are observable, both true for any 2.x).
pub const MFX_VERSION_MINOR: u32 = 0;

/// `QSV_VERSION_ATLEAST(MAJOR, MINOR)`.
#[must_use]
pub const fn qsv_version_at_least(major: u32, minor: u32) -> bool {
    MFX_VERSION_MAJOR > major || (MFX_VERSION_MAJOR == major && MFX_VERSION_MINOR >= minor)
}

/// `QSV_RUNTIME_VERSION_ATLEAST(MFX_VERSION, MAJOR, MINOR)`.
#[must_use]
pub const fn qsv_runtime_version_at_least(ver: &MfxVersion, major: u16, minor: u16) -> bool {
    ver.major() > major || (ver.major() == major && ver.minor() >= minor)
}

/// `MFX_IMPL_VIA_MASK(impl)`.
#[must_use]
pub const fn mfx_impl_via_mask(impl_: MfxIMPL) -> MfxIMPL {
    0x0f00 & impl_
}

/// `QSV_ONEVPL` = `QSV_VERSION_ATLEAST(2, 0)`.
pub const QSV_ONEVPL: bool = qsv_version_at_least(2, 0);
/// `QSV_HAVE_OPAQUE` = `!QSV_ONEVPL`.
pub const QSV_HAVE_OPAQUE: bool = !QSV_ONEVPL;

// ======================================================================
// <mfxvideo.h> / <mfxstructures.h> / <mfxcommon.h> / <mfxdefs.h> — types
// ======================================================================

/// `typedef int mfxStatus`.
pub type MfxStatus = i32;
/// `typedef int mfxIMPL` (C enum; the VIA flags are ORed in).
pub type MfxIMPL = i32;
/// `typedef enum mfxHandleType` (C enum, values below).
pub type MfxHandleType = i32;
/// `typedef mfxU32 mfxImplType` / `mfxAccelerationMode` / `mfxVariantType`.
pub type MfxImplType = i32;
pub type MfxAccelerationMode = i32;
pub type MfxVariantType = i32;
/// `typedef struct _mfxSyncPoint *mfxSyncPoint` — opaque handle (0 = NULL).
pub type MfxSyncPoint = u64;
/// `typedef struct mfxSession_* mfxSession` — opaque handle (0 = NULL).
pub type MfxSession = u64;
/// `typedef struct mfxLoader_* mfxLoader` — opaque handle (0 = NULL).
pub type MfxLoader = u64;
/// `typedef struct mfxConfig_* mfxConfig` — opaque handle (0 = NULL).
pub type MfxConfig = u64;

/// `VASurfaceID` (`unsigned int`, libva).
pub type VASurfaceID = u32;

/// `mfxHDL` (`void *`).  C casts it to `VASurfaceID *` (VAAPI),
/// `ID3D11Texture2D *` / `IDirect3DSurface9 *` (D3D) or a device interface.
/// The port models each as a typed variant so no cast needs `unsafe`.
#[derive(Debug, Clone)]
pub enum MfxHDL {
    /// C `NULL`.
    Null,
    /// `VASurfaceID *` — a pointer to the surface id (C reads `*(VASurfaceID *)hdl`).
    VaSurfaceId(Arc<Mutex<VASurfaceID>>),
    /// D3D11 texture / D3D9 surface / device-manager token (opaque).
    D3D(u64),
    /// Generic device handle (`VADisplay`, `ID3D11Device`, `IDirect3DDeviceManager9`).
    Device(u64),
}

impl Default for MfxHDL {
    fn default() -> Self {
        Self::Null
    }
}

impl PartialEq for MfxHDL {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (MfxHDL::Null, MfxHDL::Null) => true,
            (MfxHDL::VaSurfaceId(a), MfxHDL::VaSurfaceId(b)) => {
                *a.lock().expect("va surface id") == *b.lock().expect("va surface id")
            }
            (MfxHDL::D3D(a), MfxHDL::D3D(b)) => a == b,
            (MfxHDL::Device(a), MfxHDL::Device(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for MfxHDL {}

/// `mfxMemId` (`void *`).  C casts it to `mfxHDLPair *`; `MFX_INFINITE`
/// (`0xFFFFFFFF`) is the sentinel for "no second handle".
#[derive(Debug, Clone)]
pub enum MfxMemId {
    /// C `NULL`.
    Null,
    /// `mfxHDLPair *`.
    Pair(Arc<Mutex<MfxHDLPair>>),
    /// `(mfxMemId)MFX_INFINITE`.
    Infinite,
    /// Raw pointer-sized value (D3D11VA array index / child `data[1]`).
    Raw(u64),
}

impl Default for MfxMemId {
    fn default() -> Self {
        Self::Null
    }
}

impl PartialEq for MfxMemId {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (MfxMemId::Null, MfxMemId::Null) => true,
            (MfxMemId::Pair(a), MfxMemId::Pair(b)) => {
                *a.lock().expect("hdl pair") == *b.lock().expect("hdl pair")
            }
            (MfxMemId::Infinite, MfxMemId::Infinite) => true,
            (MfxMemId::Raw(a), MfxMemId::Raw(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for MfxMemId {}

/// `mfxHDLPair` (`mfxvideo.h`): the two-handle memory id.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MfxHDLPair {
    /// `mfxHDL first`.
    pub first: MfxHDL,
    /// `mfxMemId second`.
    pub second: MfxMemId,
}

/// `mfxStructVersion` (`mfxdefs.h`): `{ mfxU16 Minor : 8; mfxU16 Major : 8; }`
/// — a 2-byte struct (two 8-bit fields in one u16).  Modeled as two `u8`s
/// (identical layout; verified by the gcc `sizeof` extractor).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MfxStructVersion {
    /// `Minor` (offset 0, 8 bits).
    pub minor: u8,
    /// `Major` (offset 1, 8 bits).
    pub major: u8,
}

/// `MFX_STRUCT_VERSION(MAJOR, MINOR)` = `256*MAJOR + MINOR`.
#[must_use]
pub const fn mfx_struct_version(major: u16, minor: u16) -> u32 {
    256 * major as u32 + minor as u32
}

/// `MFX_STRUCT_VERSION(1, 1)` / `MFX_FRAMESURFACE1_VERSION`.
pub const MFX_STRUCT_VERSION_1_1: u32 = mfx_struct_version(1, 1);
pub const MFX_FRAMESURFACE1_VERSION: u32 = MFX_STRUCT_VERSION_1_1;

/// `mfxVersion` (`mfxcommon.h`): a union of
/// `struct { mfxU16 Minor; mfxU16 Major; }` and `mfxU32 Version`.
/// The port models the named struct; [`MfxVersion::version`] /
/// [`MfxVersion::from_version`] read/write the union's `Version` member
/// (little-endian: `Version = Minor | Major << 16`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MfxVersion {
    /// `mfxU16 Minor` (offset 0).
    pub minor: u16,
    /// `mfxU16 Major` (offset 2).
    pub major: u16,
}

impl MfxVersion {
    /// `mfxVersion { .Major = major, .Minor = minor }`.
    #[must_use]
    pub const fn new(major: u16, minor: u16) -> Self {
        Self { minor, major }
    }
    /// `Major`.
    #[must_use]
    pub const fn major(&self) -> u16 {
        self.major
    }
    /// `Minor`.
    #[must_use]
    pub const fn minor(&self) -> u16 {
        self.minor
    }
    /// Union member `Version` = `Minor | Major << 16`.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.minor as u32 | (self.major as u32) << 16
    }
    /// Build from the union member `Version`.
    #[must_use]
    pub const fn from_version(v: u32) -> Self {
        Self {
            minor: v as u16,
            major: (v >> 16) as u16,
        }
    }
}

/// `mfxFrameId` (`mfxstructures.h`): `TemporalId`, `PriorityId` and the
/// `{ DependencyId, QualityId }` / `{ ViewId }` union.  The union is modeled
/// as its `ViewId` member (the QSV code never touches `FrameId`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MfxFrameId {
    /// `mfxU16 TemporalId`.
    pub temporal_id: u16,
    /// `mfxU16 PriorityId`.
    pub priority_id: u16,
    /// Union member `ViewId` (aliases `DependencyId`).
    pub view_id: u16,
    /// Union member `QualityId` (aliases the upper half of `ViewId`'s word).
    pub quality_id: u16,
}

/// `mfxFrameInfo` (`mfxstructures.h`, 68 bytes on x86-64).
///
/// The `{ Width, Height, CropX, CropY, CropW, CropH }` /
/// `{ BufferSize, reserved5 }` union is modeled as its frame-parameters
/// member (the only one the QSV code accesses); [`MfxFrameInfo::buffer_size`]
/// reads the union's `BufferSize` interpretation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MfxFrameInfo {
    /// `mfxU32 reserved[4]`.
    pub reserved: [u32; 4],
    /// `mfxU16 ChannelId`.
    pub channel_id: u16,
    /// `mfxU16 BitDepthLuma`.
    pub bit_depth_luma: u16,
    /// `mfxU16 BitDepthChroma`.
    pub bit_depth_chroma: u16,
    /// `mfxU16 Shift`.
    pub shift: u16,
    /// `mfxFrameId FrameId`.
    pub frame_id: MfxFrameId,
    /// `mfxU32 FourCC`.
    pub four_cc: u32,
    /// `mfxU16 Width` (union member).
    pub width: u16,
    /// `mfxU16 Height` (union member).
    pub height: u16,
    /// `mfxU16 CropX` (union member).
    pub crop_x: u16,
    /// `mfxU16 CropY` (union member).
    pub crop_y: u16,
    /// `mfxU16 CropW` (union member).
    pub crop_w: u16,
    /// `mfxU16 CropH` (union member).
    pub crop_h: u16,
    /// `mfxU32 FrameRateExtN`.
    pub frame_rate_ext_n: u32,
    /// `mfxU32 FrameRateExtD`.
    pub frame_rate_ext_d: u32,
    /// `mfxU16 reserved3`.
    pub reserved3: u16,
    /// `mfxU16 AspectRatioW`.
    pub aspect_ratio_w: u16,
    /// `mfxU16 AspectRatioH`.
    pub aspect_ratio_h: u16,
    /// `mfxU16 PicStruct`.
    pub pic_struct: u16,
    /// `mfxU16 ChromaFormat`.
    pub chroma_format: u16,
    /// `mfxU16 reserved2`.
    pub reserved2: u16,
}

impl MfxFrameInfo {
    /// Union member `BufferSize` (read as the 8 bytes at the `Width` offset).
    #[must_use]
    pub fn buffer_size(&self) -> u64 {
        let mut b = [0u8; 8];
        b[..2].copy_from_slice(&self.width.to_ne_bytes());
        b[2..4].copy_from_slice(&self.height.to_ne_bytes());
        b[4..6].copy_from_slice(&self.crop_x.to_ne_bytes());
        b[6..8].copy_from_slice(&self.crop_y.to_ne_bytes());
        u64::from_ne_bytes(b)
    }
}

/// `mfxFrameData` (`mfxstructures.h`, 96 bytes on x86-64).
///
/// The plane-pointer unions (`Y/Y16/R`, `UV/.../U16/G/Y410/Y416`,
/// `Cr/V/V16/B/...`) are modeled as `usize` numeric mirrors of the C
/// pointers (the QSV code only stores/compares them; the VPP simulation
/// records them).  `MemId` is the typed [`MfxMemId`] enum.
#[derive(Debug, Clone, Default)]
pub struct MfxFrameData {
    /// Union `mfxExtBuffer **ExtParam` / `mfxU64 reserved2` (unused by QSV).
    pub ext_param: usize,
    /// `mfxU16 NumExtParam`.
    pub num_ext_param: u16,
    /// `mfxU16 reserved[9]`.
    pub reserved: [u16; 9],
    /// `mfxU16 MemType`.
    pub mem_type: u16,
    /// `mfxU16 PitchHigh`.
    pub pitch_high: u16,
    /// `mfxU64 TimeStamp`.
    pub time_stamp: u64,
    /// `mfxU32 FrameOrder`.
    pub frame_order: u32,
    /// `mfxU16 Locked`.
    pub locked: u16,
    /// Union `mfxU16 Pitch` / `mfxU16 PitchLow`.
    pub pitch: u16,
    /// Union `Y` / `Y16` / `R` (numeric mirror).
    pub y: usize,
    /// Union `UV` / `VU` / `CbCr` / `CrCb` / `Cb` / `U` / `U16` / `G` / `Y410` / `Y416`.
    pub uv: usize,
    /// Union `Cr` / `V` / `V16` / `B` / `A2RGB10` / `ABGRFP16`.
    pub v: usize,
    /// `mfxU8 *A`.
    pub a: usize,
    /// `mfxMemId MemId`.
    pub mem_id: MfxMemId,
    /// `mfxU16 Corrupted`.
    pub corrupted: u16,
    /// `mfxU16 DataFlag`.
    pub data_flag: u16,
}

/// `mfxFrameSurface1` (`mfxstructures.h`, 184 bytes on x86-64).
#[derive(Debug, Clone, Default)]
pub struct MfxFrameSurface1 {
    /// Union `mfxFrameSurfaceInterface *FrameInterface` / `mfxU32 reserved[2]`.
    pub frame_interface: usize,
    /// `mfxStructVersion Version`.
    pub version: MfxStructVersion,
    /// `mfxU16 reserved1[3]`.
    pub reserved1: [u16; 3],
    /// `mfxFrameInfo Info`.
    pub info: MfxFrameInfo,
    /// `mfxFrameData Data`.
    pub data: MfxFrameData,
}

/// `mfxFrameAllocRequest` (`mfxstructures.h`, 92 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MfxFrameAllocRequest {
    /// Union `mfxU32 AllocId` / `mfxU32 reserved[1]`.
    pub alloc_id: u32,
    /// `mfxU32 reserved3[3]`.
    pub reserved3: [u32; 3],
    /// `mfxFrameInfo Info`.
    pub info: MfxFrameInfo,
    /// `mfxU16 Type`.
    pub type_: u16,
    /// `mfxU16 NumFrameMin`.
    pub num_frame_min: u16,
    /// `mfxU16 NumFrameSuggested`.
    pub num_frame_suggested: u16,
    /// `mfxU16 reserved2`.
    pub reserved2: u16,
}

/// `mfxFrameAllocResponse` (`mfxstructures.h`, 32 bytes).
#[derive(Debug, Clone, Default)]
pub struct MfxFrameAllocResponse {
    /// `mfxU32 AllocId`.
    pub alloc_id: u32,
    /// `mfxU32 reserved[3]`.
    pub reserved: [u32; 3],
    /// `mfxMemId *mids`.
    pub mids: Option<Vec<MfxMemId>>,
    /// `mfxU16 NumFrameActual`.
    pub num_frame_actual: u16,
    /// `mfxU16 reserved2`.
    pub reserved2: u16,
}

/// `mfxInfoVPP` (`mfxstructures.h`, 168 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MfxInfoVpp {
    /// `mfxU32 reserved[8]`.
    pub reserved: [u32; 8],
    /// `mfxFrameInfo In`.
    pub input: MfxFrameInfo,
    /// `mfxFrameInfo Out`.
    pub output: MfxFrameInfo,
}

/// `mfxVideoParam` (`mfxstructures.h`, 208 bytes).
///
/// The `mfxInfoMFX mfx` / `mfxInfoVPP vpp` union is modeled as its `vpp`
/// member (the only one the QSV code accesses, and the larger of the two, so
/// the layout is identical).
#[derive(Debug, Clone, Default)]
#[repr(C)]
pub struct MfxVideoParam {
    /// `mfxU32 AllocId`.
    pub alloc_id: u32,
    /// `mfxU32 reserved[2]`.
    pub reserved: [u32; 2],
    /// `mfxU16 reserved3`.
    pub reserved3: u16,
    /// `mfxU16 AsyncDepth`.
    pub async_depth: u16,
    /// Union member `mfxInfoVPP vpp`.
    pub vpp: MfxInfoVpp,
    /// `mfxU16 Protected`.
    pub protected_: u16,
    /// `mfxU16 IOPPattern`.
    pub io_pattern: u16,
    /// `mfxExtBuffer **ExtParam`.
    pub ext_param: Option<Vec<usize>>,
    /// `mfxU16 NumExtParam`.
    pub num_ext_param: u16,
    /// `mfxU16 reserved2`.
    pub reserved2: u16,
}

/// `mfxExtBuffer` (`mfxcommon.h`, 8 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MfxExtBuffer {
    /// `mfxU32 BufferId`.
    pub buffer_id: u32,
    /// `mfxU32 BufferSz`.
    pub buffer_sz: u32,
}

/// `mfxExtOpaqueSurfaceAlloc` (legacy Media SDK; dead under oneVPL).
#[derive(Debug, Clone, Default)]
#[repr(C)]
pub struct MfxExtOpaqueSurfaceAlloc {
    /// `mfxExtBuffer Header`.
    pub header: MfxExtBuffer,
    /// `mfxFrameAllocRequest In`.
    pub input: MfxFrameAllocRequest,
    /// `mfxFrameAllocResponse Out`.
    pub output: MfxFrameAllocResponse,
}

/// `mfxVariant` (`mfxdefs.h`, 16 bytes): `{ mfxStructVersion Version; mfxVariantType Type; union Data; }`.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct MfxVariant {
    /// `mfxStructVersion Version`.
    pub version: MfxStructVersion,
    /// `mfxVariantType Type`.
    pub type_: MfxVariantType,
    /// Union `Data`.
    pub data: MfxVariantData,
}

/// `mfxVariant::Data` union, modeled as its largest member (`mfxU64` /
/// `mfxHDL`) with typed accessors (the crate forbids `unsafe`, so the C
/// union member access is spelled out).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MfxVariantData {
    /// The union storage (C: the `Data` union, 8 bytes).
    pub u64: u64,
}

impl MfxVariantData {
    /// `Data.U8`.
    #[must_use]
    pub const fn u8_(&self) -> u8 {
        self.u64 as u8
    }
    /// `Data.U16`.
    #[must_use]
    pub const fn u16(&self) -> u16 {
        self.u64 as u16
    }
    /// `Data.U32`.
    #[must_use]
    pub const fn u32(&self) -> u32 {
        self.u64 as u32
    }
    /// `Data.U64`.
    #[must_use]
    pub const fn u64_(&self) -> u64 {
        self.u64
    }
    /// `Data.Ptr`.
    #[must_use]
    pub const fn ptr(&self) -> u64 {
        self.u64
    }
    /// `Data.U16 = v`.
    pub fn set_u16(&mut self, v: u16) {
        self.u64 = v as u64;
    }
    /// `Data.U32 = v`.
    pub fn set_u32(&mut self, v: u32) {
        self.u64 = v as u64;
    }
    /// `Data.Ptr = v`.
    pub fn set_ptr(&mut self, v: u64) {
        self.u64 = v;
    }
}

/// `mfxFrameAlloc` callback (`mfxStatus (*)(mfxHDL, mfxFrameAllocRequest *, mfxFrameAllocResponse *)`).
/// `pthis` is the frames-context id (see [`frame_alloc`]).
pub type MfxFrameAlloc = fn(u64, &mut MfxFrameAllocRequest, &mut MfxFrameAllocResponse) -> MfxStatus;
/// `mfxFrameLock` callback.
pub type MfxFrameLock = fn(u64, MfxMemId, &mut MfxFrameData) -> MfxStatus;
/// `mfxFrameUnlock` callback.
pub type MfxFrameUnlock = fn(u64, MfxMemId, &mut MfxFrameData) -> MfxStatus;
/// `mfxFrameGetHDL` callback.  C writes a `mfxHDLPair` through the
/// `mfxHDL *hdl` out-pointer; the port passes the pair directly.
pub type MfxFrameGetHDL = fn(u64, MfxMemId, &mut MfxHDLPair) -> MfxStatus;
/// `mfxFrameFree` callback.
pub type MfxFrameFree = fn(u64, &mut MfxFrameAllocResponse) -> MfxStatus;

/// `mfxFrameAllocator` (`mfxvideo.h`, 64 bytes).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct MfxFrameAllocator {
    /// `mfxU32 reserved[4]`.
    pub reserved: [u32; 4],
    /// `mfxHDL pthis` (the frames-context id).
    pub pthis: u64,
    /// `Alloc`.
    pub alloc: Option<MfxFrameAlloc>,
    /// `Lock`.
    pub lock: Option<MfxFrameLock>,
    /// `Unlock`.
    pub unlock: Option<MfxFrameUnlock>,
    /// `GetHDL`.
    pub get_hdl: Option<MfxFrameGetHDL>,
    /// `Free`.
    pub free: Option<MfxFrameFree>,
}

/// `mfxImplDescription` (`mfxcommon.h`, 648 bytes).  Only the leading
/// fields are modeled (the QSV code reads `Version`/`Impl`/
/// `AccelerationMode`/`ApiVersion`/`VendorID`); the rest is padding.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct MfxImplDescription {
    /// `mfxStructVersion Version`.
    pub version: MfxStructVersion,
    /// `mfxImplType Impl`.
    pub impl_: MfxImplType,
    /// `mfxAccelerationMode AccelerationMode`.
    pub acceleration_mode: MfxAccelerationMode,
    /// `mfxVersion ApiVersion`.
    pub api_version: MfxVersion,
    /// `mfxChar ImplName[MFX_IMPL_NAME_LEN]` (32).
    pub impl_name: [u8; 32],
    /// `mfxChar License[MFX_STRFIELD_LEN]` (128).
    pub license: [u8; 128],
    /// `mfxChar Keywords[MFX_STRFIELD_LEN]` (128).
    pub keywords: [u8; 128],
    /// `mfxU32 VendorID`.
    pub vendor_id: u32,
    /// `mfxU32 VendorImplID`.
    pub vendor_impl_id: u32,
    /// Remaining fields (`Dev`, `Dec`, `Enc`, `VPP`, ...), opaque.
    pub reserved: [u8; 336],
}

impl Default for MfxImplDescription {
    fn default() -> Self {
        // [u8; N>32] does not implement Default; zero the arrays explicitly.
        Self {
            version: MfxStructVersion::default(),
            impl_: 0,
            acceleration_mode: 0,
            api_version: MfxVersion::default(),
            impl_name: [0; 32],
            license: [0; 128],
            keywords: [0; 128],
            vendor_id: 0,
            vendor_impl_id: 0,
            reserved: [0; 336],
        }
    }
}

/// A recorded `MFXVideoVPP_RunFrameVPPAsync` request (the simulation's
/// observable output; the real VPP would copy pixels between the surfaces).
#[derive(Debug, Clone)]
pub struct VppRequest {
    /// The input surface snapshot.
    pub in_surface: MfxFrameSurface1,
    /// The output surface snapshot.
    pub out_surface: MfxFrameSurface1,
}

// ======================================================================
// <mfxvideo.h> / <mfxstructures.h> / <mfxcommon.h> / <mfxdefs.h> — constants
// (values verified against the oneVPL headers by a gcc-compiled extractor)
// ======================================================================

/// `MFX_IMPL_AUTO`.
pub const MFX_IMPL_AUTO: MfxIMPL = 0x0000;
/// `MFX_IMPL_SOFTWARE`.
pub const MFX_IMPL_SOFTWARE: MfxIMPL = 0x0001;
/// `MFX_IMPL_HARDWARE`.
pub const MFX_IMPL_HARDWARE: MfxIMPL = 0x0002;
/// `MFX_IMPL_AUTO_ANY`.
pub const MFX_IMPL_AUTO_ANY: MfxIMPL = 0x0003;
/// `MFX_IMPL_HARDWARE_ANY`.
pub const MFX_IMPL_HARDWARE_ANY: MfxIMPL = 0x0004;
/// `MFX_IMPL_HARDWARE2`.
pub const MFX_IMPL_HARDWARE2: MfxIMPL = 0x0005;
/// `MFX_IMPL_HARDWARE3`.
pub const MFX_IMPL_HARDWARE3: MfxIMPL = 0x0006;
/// `MFX_IMPL_HARDWARE4`.
pub const MFX_IMPL_HARDWARE4: MfxIMPL = 0x0007;
/// `MFX_IMPL_VIA_ANY`.
pub const MFX_IMPL_VIA_ANY: MfxIMPL = 0x0100;
/// `MFX_IMPL_VIA_D3D9`.
pub const MFX_IMPL_VIA_D3D9: MfxIMPL = 0x0200;
/// `MFX_IMPL_VIA_D3D11`.
pub const MFX_IMPL_VIA_D3D11: MfxIMPL = 0x0300;
/// `MFX_IMPL_VIA_VAAPI`.
pub const MFX_IMPL_VIA_VAAPI: MfxIMPL = 0x0400;

/// `MFX_HANDLE_DIRECT3D_DEVICE_MANAGER9`.
pub const MFX_HANDLE_DIRECT3D_DEVICE_MANAGER9: MfxHandleType = 1;
/// `MFX_HANDLE_D3D9_DEVICE_MANAGER`.
pub const MFX_HANDLE_D3D9_DEVICE_MANAGER: MfxHandleType = MFX_HANDLE_DIRECT3D_DEVICE_MANAGER9;
/// `MFX_HANDLE_D3D11_DEVICE`.
pub const MFX_HANDLE_D3D11_DEVICE: MfxHandleType = 3;
/// `MFX_HANDLE_VA_DISPLAY`.
pub const MFX_HANDLE_VA_DISPLAY: MfxHandleType = 4;

/// `MFX_MAKEFOURCC(A,B,C,D)`.
#[must_use]
pub const fn mfx_makefourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    a as u32 | (b as u32) << 8 | (c as u32) << 16 | (d as u32) << 24
}

/// `MFX_FOURCC_NV12`.
pub const MFX_FOURCC_NV12: u32 = mfx_makefourcc(b'N', b'V', b'1', b'2');
/// `MFX_FOURCC_YUY2`.
pub const MFX_FOURCC_YUY2: u32 = mfx_makefourcc(b'Y', b'U', b'Y', b'2');
/// `MFX_FOURCC_RGB4`.
pub const MFX_FOURCC_RGB4: u32 = mfx_makefourcc(b'R', b'G', b'B', b'4');
/// `MFX_FOURCC_P8`.
pub const MFX_FOURCC_P8: u32 = 41;
/// `MFX_FOURCC_P010`.
pub const MFX_FOURCC_P010: u32 = mfx_makefourcc(b'P', b'0', b'1', b'0');
/// `MFX_FOURCC_P016`.
pub const MFX_FOURCC_P016: u32 = mfx_makefourcc(b'P', b'0', b'1', b'6');
/// `MFX_FOURCC_UYVY`.
pub const MFX_FOURCC_UYVY: u32 = mfx_makefourcc(b'U', b'Y', b'V', b'Y');
/// `MFX_FOURCC_Y210`.
pub const MFX_FOURCC_Y210: u32 = mfx_makefourcc(b'Y', b'2', b'1', b'0');
/// `MFX_FOURCC_AYUV`.
pub const MFX_FOURCC_AYUV: u32 = mfx_makefourcc(b'A', b'Y', b'U', b'V');
/// `MFX_FOURCC_Y410`.
pub const MFX_FOURCC_Y410: u32 = mfx_makefourcc(b'Y', b'4', b'1', b'0');
/// `MFX_FOURCC_Y216`.
pub const MFX_FOURCC_Y216: u32 = mfx_makefourcc(b'Y', b'2', b'1', b'6');
/// `MFX_FOURCC_Y416`.
pub const MFX_FOURCC_Y416: u32 = mfx_makefourcc(b'Y', b'4', b'1', b'6');

/// `MFX_CHROMAFORMAT_MONOCHROME`.
pub const MFX_CHROMAFORMAT_MONOCHROME: u16 = 0;
/// `MFX_CHROMAFORMAT_YUV420`.
pub const MFX_CHROMAFORMAT_YUV420: u16 = 1;
/// `MFX_CHROMAFORMAT_YUV422`.
pub const MFX_CHROMAFORMAT_YUV422: u16 = 2;
/// `MFX_CHROMAFORMAT_YUV444`.
pub const MFX_CHROMAFORMAT_YUV444: u16 = 3;

/// `MFX_PICSTRUCT_PROGRESSIVE`.
pub const MFX_PICSTRUCT_PROGRESSIVE: u16 = 0x01;

/// `MFX_TIMESTAMP_UNKNOWN`.
pub const MFX_TIMESTAMP_UNKNOWN: i64 = -1;
/// `MFX_FRAMEORDER_UNKNOWN`.
pub const MFX_FRAMEORDER_UNKNOWN: i32 = -1;
/// `MFX_INFINITE`.
pub const MFX_INFINITE: u32 = 0xFFFF_FFFF;

/// `MFX_MEMTYPE_DXVA2_DECODER_TARGET` / `MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET`.
pub const MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET: i32 = 0x0010;
/// `MFX_MEMTYPE_DXVA2_PROCESSOR_TARGET` / `MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET`.
pub const MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET: i32 = 0x0020;
/// `MFX_MEMTYPE_SYSTEM_MEMORY`.
pub const MFX_MEMTYPE_SYSTEM_MEMORY: i32 = 0x0040;
/// `MFX_MEMTYPE_FROM_ENCODE`.
pub const MFX_MEMTYPE_FROM_ENCODE: i32 = 0x0100;
/// `MFX_MEMTYPE_FROM_DECODE`.
pub const MFX_MEMTYPE_FROM_DECODE: i32 = 0x0200;
/// `MFX_MEMTYPE_FROM_VPPIN`.
pub const MFX_MEMTYPE_FROM_VPPIN: i32 = 0x0400;
/// `MFX_MEMTYPE_FROM_VPPOUT`.
pub const MFX_MEMTYPE_FROM_VPPOUT: i32 = 0x0800;
/// `MFX_MEMTYPE_INTERNAL_FRAME`.
pub const MFX_MEMTYPE_INTERNAL_FRAME: i32 = 0x0001;
/// `MFX_MEMTYPE_EXTERNAL_FRAME`.
pub const MFX_MEMTYPE_EXTERNAL_FRAME: i32 = 0x0002;
/// `MFX_MEMTYPE_EXPORT_FRAME` / `MFX_MEMTYPE_SHARED_RESOURCE`.
pub const MFX_MEMTYPE_SHARED_RESOURCE: i32 = 0x0008;
/// `MFX_MEMTYPE_VIDEO_MEMORY_ENCODER_TARGET`.
pub const MFX_MEMTYPE_VIDEO_MEMORY_ENCODER_TARGET: i32 = 0x1000;
/// `MFX_MEMTYPE_VIDEO_MEMORY_UNORDERED_ACCESS`.
pub const MFX_MEMTYPE_VIDEO_MEMORY_UNORDERED_ACCESS: i32 = 0x8000;
/// `MFX_MEMTYPE_PERSISTENT_MEMORY`.
pub const MFX_MEMTYPE_PERSISTENT_MEMORY: i32 = 0x0002;
/// `MFX_MEMTYPE_OPAQUE_FRAME` (legacy Media SDK; dead under oneVPL).
pub const MFX_MEMTYPE_OPAQUE_FRAME: i32 = 0x0004;

/// `MFX_IOPATTERN_IN_VIDEO_MEMORY`.
pub const MFX_IOPATTERN_IN_VIDEO_MEMORY: u16 = 0x01;
/// `MFX_IOPATTERN_IN_SYSTEM_MEMORY`.
pub const MFX_IOPATTERN_IN_SYSTEM_MEMORY: u16 = 0x02;
/// `MFX_IOPATTERN_OUT_VIDEO_MEMORY`.
pub const MFX_IOPATTERN_OUT_VIDEO_MEMORY: u16 = 0x10;
/// `MFX_IOPATTERN_OUT_SYSTEM_MEMORY`.
pub const MFX_IOPATTERN_OUT_SYSTEM_MEMORY: u16 = 0x20;
/// `MFX_IOPATTERN_IN_OPAQUE_MEMORY` (legacy Media SDK; dead under oneVPL).
pub const MFX_IOPATTERN_IN_OPAQUE_MEMORY: u16 = 0x04;
/// `MFX_IOPATTERN_OUT_OPAQUE_MEMORY` (legacy Media SDK; dead under oneVPL).
pub const MFX_IOPATTERN_OUT_OPAQUE_MEMORY: u16 = 0x08;

/// `MFX_ERR_NONE`.
pub const MFX_ERR_NONE: MfxStatus = 0;
/// `MFX_ERR_UNKNOWN`.
pub const MFX_ERR_UNKNOWN: MfxStatus = -1;
/// `MFX_ERR_NULL_PTR`.
pub const MFX_ERR_NULL_PTR: MfxStatus = -2;
/// `MFX_ERR_UNSUPPORTED`.
pub const MFX_ERR_UNSUPPORTED: MfxStatus = -3;
/// `MFX_ERR_MEMORY_ALLOC`.
pub const MFX_ERR_MEMORY_ALLOC: MfxStatus = -4;
/// `MFX_ERR_NOT_ENOUGH_BUFFER`.
pub const MFX_ERR_NOT_ENOUGH_BUFFER: MfxStatus = -5;
/// `MFX_ERR_INVALID_HANDLE`.
pub const MFX_ERR_INVALID_HANDLE: MfxStatus = -6;
/// `MFX_ERR_LOCK_MEMORY`.
pub const MFX_ERR_LOCK_MEMORY: MfxStatus = -7;
/// `MFX_ERR_NOT_INITIALIZED`.
pub const MFX_ERR_NOT_INITIALIZED: MfxStatus = -8;
/// `MFX_ERR_NOT_FOUND`.
pub const MFX_ERR_NOT_FOUND: MfxStatus = -9;
/// `MFX_ERR_MORE_DATA`.
pub const MFX_ERR_MORE_DATA: MfxStatus = -10;
/// `MFX_ERR_MORE_SURFACE`.
pub const MFX_ERR_MORE_SURFACE: MfxStatus = -11;
/// `MFX_ERR_ABORTED`.
pub const MFX_ERR_ABORTED: MfxStatus = -12;
/// `MFX_ERR_DEVICE_LOST`.
pub const MFX_ERR_DEVICE_LOST: MfxStatus = -13;
/// `MFX_ERR_INCOMPATIBLE_VIDEO_PARAM`.
pub const MFX_ERR_INCOMPATIBLE_VIDEO_PARAM: MfxStatus = -14;
/// `MFX_ERR_INVALID_VIDEO_PARAM`.
pub const MFX_ERR_INVALID_VIDEO_PARAM: MfxStatus = -15;
/// `MFX_ERR_UNDEFINED_BEHAVIOR`.
pub const MFX_ERR_UNDEFINED_BEHAVIOR: MfxStatus = -16;
/// `MFX_ERR_DEVICE_FAILED`.
pub const MFX_ERR_DEVICE_FAILED: MfxStatus = -17;
/// `MFX_ERR_MORE_BITSTREAM`.
pub const MFX_ERR_MORE_BITSTREAM: MfxStatus = -18;
/// `MFX_ERR_GPU_HANG`.
pub const MFX_ERR_GPU_HANG: MfxStatus = -21;
/// `MFX_ERR_REALLOC_SURFACE`.
pub const MFX_ERR_REALLOC_SURFACE: MfxStatus = -22;
/// `MFX_ERR_RESOURCE_MAPPED`.
pub const MFX_ERR_RESOURCE_MAPPED: MfxStatus = -23;
/// `MFX_ERR_NOT_IMPLEMENTED`.
pub const MFX_ERR_NOT_IMPLEMENTED: MfxStatus = -24;
/// `MFX_ERR_MORE_EXTBUFFER`.
pub const MFX_ERR_MORE_EXTBUFFER: MfxStatus = -25;

/// `MFX_WRN_IN_EXECUTION`.
pub const MFX_WRN_IN_EXECUTION: MfxStatus = 1;
/// `MFX_WRN_DEVICE_BUSY`.
pub const MFX_WRN_DEVICE_BUSY: MfxStatus = 2;
/// `MFX_WRN_VIDEO_PARAM_CHANGED`.
pub const MFX_WRN_VIDEO_PARAM_CHANGED: MfxStatus = 3;
/// `MFX_WRN_PARTIAL_ACCELERATION`.
pub const MFX_WRN_PARTIAL_ACCELERATION: MfxStatus = 4;
/// `MFX_WRN_INCOMPATIBLE_VIDEO_PARAM`.
pub const MFX_WRN_INCOMPATIBLE_VIDEO_PARAM: MfxStatus = 5;
/// `MFX_WRN_VALUE_NOT_CHANGED`.
pub const MFX_WRN_VALUE_NOT_CHANGED: MfxStatus = 6;
/// `MFX_WRN_OUT_OF_RANGE`.
pub const MFX_WRN_OUT_OF_RANGE: MfxStatus = 7;
/// `MFX_WRN_FILTER_SKIPPED`.
pub const MFX_WRN_FILTER_SKIPPED: MfxStatus = 10;
/// `MFX_ERR_NONE_PARTIAL_OUTPUT`.
pub const MFX_ERR_NONE_PARTIAL_OUTPUT: MfxStatus = 12;
/// `MFX_WRN_ALLOC_TIMEOUT_EXPIRED`.
pub const MFX_WRN_ALLOC_TIMEOUT_EXPIRED: MfxStatus = 13;

/// `MFX_IMPL_TYPE_SOFTWARE`.
pub const MFX_IMPL_TYPE_SOFTWARE: MfxImplType = 0x0001;
/// `MFX_IMPL_TYPE_HARDWARE`.
pub const MFX_IMPL_TYPE_HARDWARE: MfxImplType = 0x0002;

/// `MFX_ACCEL_MODE_NA`.
pub const MFX_ACCEL_MODE_NA: MfxAccelerationMode = 0;
/// `MFX_ACCEL_MODE_VIA_D3D9`.
pub const MFX_ACCEL_MODE_VIA_D3D9: MfxAccelerationMode = 0x0200;
/// `MFX_ACCEL_MODE_VIA_D3D11`.
pub const MFX_ACCEL_MODE_VIA_D3D11: MfxAccelerationMode = 0x0300;
/// `MFX_ACCEL_MODE_VIA_VAAPI`.
pub const MFX_ACCEL_MODE_VIA_VAAPI: MfxAccelerationMode = 0x0400;

/// `MFX_IMPLCAPS_IMPLDESCSTRUCTURE`.
pub const MFX_IMPLCAPS_IMPLDESCSTRUCTURE: i32 = 1;
/// `MFX_IMPLCAPS_IMPLEMENTEDFUNCTIONS`.
pub const MFX_IMPLCAPS_IMPLEMENTEDFUNCTIONS: i32 = 2;
/// `MFX_IMPLCAPS_IMPLPATH`.
pub const MFX_IMPLCAPS_IMPLPATH: i32 = 3;
/// `MFX_IMPLCAPS_DEVICE_ID_EXTENDED`.
pub const MFX_IMPLCAPS_DEVICE_ID_EXTENDED: i32 = 4;

/// `MFX_VARIANT_TYPE_UNSET`.
pub const MFX_VARIANT_TYPE_UNSET: MfxVariantType = 0;
/// `MFX_VARIANT_TYPE_U8`.
pub const MFX_VARIANT_TYPE_U8: MfxVariantType = 1;
/// `MFX_VARIANT_TYPE_I8`.
pub const MFX_VARIANT_TYPE_I8: MfxVariantType = 2;
/// `MFX_VARIANT_TYPE_U16`.
pub const MFX_VARIANT_TYPE_U16: MfxVariantType = 3;
/// `MFX_VARIANT_TYPE_I16`.
pub const MFX_VARIANT_TYPE_I16: MfxVariantType = 4;
/// `MFX_VARIANT_TYPE_U32`.
pub const MFX_VARIANT_TYPE_U32: MfxVariantType = 5;
/// `MFX_VARIANT_TYPE_I32`.
pub const MFX_VARIANT_TYPE_I32: MfxVariantType = 6;
/// `MFX_VARIANT_TYPE_U64`.
pub const MFX_VARIANT_TYPE_U64: MfxVariantType = 7;
/// `MFX_VARIANT_TYPE_I64`.
pub const MFX_VARIANT_TYPE_I64: MfxVariantType = 8;
/// `MFX_VARIANT_TYPE_F32`.
pub const MFX_VARIANT_TYPE_F32: MfxVariantType = 9;
/// `MFX_VARIANT_TYPE_F64`.
pub const MFX_VARIANT_TYPE_F64: MfxVariantType = 10;
/// `MFX_VARIANT_TYPE_PTR`.
pub const MFX_VARIANT_TYPE_PTR: MfxVariantType = 11;
/// `MFX_VARIANT_TYPE_FP16`.
pub const MFX_VARIANT_TYPE_FP16: MfxVariantType = 12;

/// `MFX_EXTBUFF_OPAQUE_SURFACE_ALLOCATION` (legacy Media SDK only; not
/// defined by oneVPL — kept for the dead `QSV_HAVE_OPAQUE` path).
pub const MFX_EXTBUFF_OPAQUE_SURFACE_ALLOCATION: u32 = 0x0000_0001;

// <d3d11.h> / <dxva2api.h> constants used by the QSV child-device code
/// `D3D11_BIND_DECODER` (0x200).
pub const D3D11_BIND_DECODER: u32 = 0x200;
/// `D3D11_BIND_VIDEO_ENCODER` (0x400).
pub const D3D11_BIND_VIDEO_ENCODER: u32 = 0x400;
/// `D3D11_BIND_RENDER_TARGET` (0x20).
pub const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
/// `D3D11_RESOURCE_MISC_SHARED` (0x2).
pub const D3D11_RESOURCE_MISC_SHARED: u32 = 0x2;
/// `DXVA2_VideoDecoderRenderTarget` (0).
#[allow(non_upper_case_globals)]
pub const DXVA2_VideoDecoderRenderTarget: u32 = 0;
/// `DXVA2_VideoProcessorRenderTarget` (1).
#[allow(non_upper_case_globals)]
pub const DXVA2_VideoProcessorRenderTarget: u32 = 1;

// ======================================================================
// MfxApi — the MFX/oneVPL boundary (deviation 1)
// ======================================================================

/// The Intel MFX / oneVPL entry points used by `hwcontext_qsv.c`, as a
/// trait.  The C file calls the SDK globals directly; a future FFI layer
/// implements this trait by forwarding to the real SDK.  [`SimulatedMfxApi`]
/// is a complete in-Rust simulation.
///
/// Handles (`MfxSession`/`MfxLoader`/`MfxConfig`/`MfxSyncPoint`) are `u64`s
/// (0 = NULL) into the implementation's state, preserving the C NULL checks
/// and pointer-identity comparisons.
pub trait MfxApi: Send + Sync {
    /// `mfxStatus MFXQueryIMPL(mfxSession, mfxIMPL *)`.
    fn query_impl(&self, session: MfxSession, impl_: &mut MfxIMPL) -> MfxStatus;
    /// `mfxStatus MFXQueryVersion(mfxSession, mfxVersion *)`.
    fn query_version(&self, session: MfxSession, ver: &mut MfxVersion) -> MfxStatus;
    /// `mfxStatus MFXClose(mfxSession)`.
    fn close(&self, session: MfxSession);
    /// `mfxStatus MFXVideoCORE_GetHandle(mfxSession, mfxHandleType, mfxHDL *)`.
    fn video_core_get_handle(
        &self,
        session: MfxSession,
        handle_type: MfxHandleType,
        handle: &mut MfxHDL,
    ) -> MfxStatus;
    /// `mfxStatus MFXVideoCORE_SetHandle(mfxSession, mfxHandleType, mfxHDL)`.
    fn video_core_set_handle(
        &self,
        session: MfxSession,
        handle_type: MfxHandleType,
        handle: MfxHDL,
    ) -> MfxStatus;
    /// `mfxStatus MFXVideoCORE_SetFrameAllocator(mfxSession, const mfxFrameAllocator *)`.
    fn video_core_set_frame_allocator(
        &self,
        session: MfxSession,
        alloc: &MfxFrameAllocator,
    ) -> MfxStatus;
    /// `mfxStatus MFXVideoCORE_SyncOperation(mfxSession, mfxSyncPoint, mfxU32)`.
    fn video_core_sync_operation(
        &self,
        session: MfxSession,
        sync: MfxSyncPoint,
        timeout: u32,
    ) -> MfxStatus;
    /// `mfxStatus MFXJoinSession(mfxSession, mfxSession)`.
    fn join_session(&self, parent: MfxSession, child: MfxSession) -> MfxStatus;
    /// `mfxStatus MFXVideoVPP_Init(mfxSession, const mfxVideoParam *)`.
    fn video_vpp_init(&self, session: MfxSession, par: &MfxVideoParam) -> MfxStatus;
    /// `mfxStatus MFXVideoVPP_Close(mfxSession)`.
    fn video_vpp_close(&self, session: MfxSession);
    /// `mfxStatus MFXVideoVPP_RunFrameVPPAsync(mfxSession, const mfxFrameSurface1 *, mfxFrameSurface1 *, const mfxExtParam *, mfxSyncPoint *)`.
    ///
    /// The simulation records the request (observable via
    /// [`MfxApi::vpp_last_request`]) and returns a fresh sync point.
    fn video_vpp_run_frame_async(
        &self,
        session: MfxSession,
        in_surface: &MfxFrameSurface1,
        out_surface: &MfxFrameSurface1,
        sync: &mut MfxSyncPoint,
    ) -> MfxStatus;
    /// The last recorded VPP request (test/simulation introspection).
    fn vpp_last_request(&self, session: MfxSession) -> Option<VppRequest> {
        let _ = session;
        None
    }
    /// `mfxLoader MFXLoad(void)`.
    fn load(&self) -> MfxLoader;
    /// `mfxConfig MFXCreateConfig(mfxLoader)`.
    fn create_config(&self, loader: MfxLoader) -> MfxConfig;
    /// `mfxStatus MFXSetConfigFilterProperty(mfxConfig, const mfxU8 *, mfxVariant)`.
    fn set_config_filter_property(
        &self,
        cfg: MfxConfig,
        name: &str,
        value: &MfxVariant,
    ) -> MfxStatus;
    /// `mfxStatus MFXEnumImplementations(mfxLoader, mfxU32, mfxImplCapsDeliveryFormat, mfxHDL *)`.
    ///
    /// Returns the implementation description (the simulation delivers a
    /// single oneVPL implementation) or `MFX_ERR_NOT_FOUND` past the end.
    fn enum_implementations(
        &self,
        loader: MfxLoader,
        idx: u32,
        caps: i32,
    ) -> Result<MfxImplDescription, MfxStatus>;
    /// `mfxStatus MFXCreateSession(mfxLoader, mfxU32, mfxSession *)`.
    fn create_session_from_loader(
        &self,
        loader: MfxLoader,
        idx: u32,
    ) -> Result<MfxSession, MfxStatus>;
    /// `void MFXDispReleaseImplDescription(mfxLoader, mfxImplDescription *)`.
    fn disp_release_impl_description(&self, loader: MfxLoader);
    /// `void MFXUnload(mfxLoader)`.
    fn unload(&self, loader: MfxLoader);
    /// `mfxStatus MFXInit(mfxIMPL, mfxVersion *, mfxSession *)` (legacy Media SDK).
    fn init(&self, impl_: MfxIMPL, ver: &MfxVersion) -> Result<MfxSession, MfxStatus>;
}

/// Simulation state behind [`SimulatedMfxApi`].
#[derive(Debug, Default)]
struct SimState {
    next_handle: u64,
    sessions: HashMap<u64, SimSession>,
    loaders: HashMap<u64, SimLoader>,
    configs: HashMap<u64, SimConfig>,
    syncs: HashMap<u64, SimSync>,
}

#[derive(Debug, Clone)]
struct SimSession {
    impl_: MfxIMPL,
    ver: MfxVersion,
    handle: MfxHDL,
    handle_type: MfxHandleType,
    vpp_init: bool,
    vpp_par: MfxVideoParam,
    allocator: Option<MfxFrameAllocator>,
    joined: Vec<u64>,
    last_request: Option<VppRequest>,
}

#[derive(Debug, Clone, Default)]
struct SimLoader {
    configs: Vec<u64>,
    impls: Vec<MfxImplDescription>,
}

#[derive(Debug, Clone, Default)]
struct SimConfig {
    properties: Vec<(String, MfxVariant)>,
}

#[derive(Debug, Clone, Copy, Default)]
struct SimSync {
    done: bool,
}

/// A complete in-Rust simulation of the MFX ABI surface used by
/// `hwcontext_qsv.c`.  Sessions carry their implementation/version/handle,
/// VPP init parameters and the last async request; loaders deliver a single
/// oneVPL implementation description; sync points are marked done by
/// `SyncOperation`.  This is the default backend (no Intel SDK is linked).
#[derive(Debug, Default)]
pub struct SimulatedMfxApi {
    state: Mutex<SimState>,
}

impl SimulatedMfxApi {
    /// New empty simulation.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_handle(&self, state: &mut SimState) -> u64 {
        state.next_handle += 1;
        state.next_handle
    }

    /// The implementation description delivered by [`SimulatedMfxApi::enum_implementations`].
    fn default_impl_description() -> MfxImplDescription {
        let mut d = MfxImplDescription::default();
        d.version = MfxStructVersion { minor: 2, major: 1 };
        d.impl_ = MFX_IMPL_TYPE_HARDWARE;
        d.acceleration_mode = MFX_ACCEL_MODE_VIA_D3D11;
        d.api_version = MfxVersion::new(MFX_VERSION_MAJOR as u16, MFX_VERSION_MINOR as u16);
        d.vendor_id = 0x8086;
        d
    }
}

impl MfxApi for SimulatedMfxApi {
    fn query_impl(&self, session: MfxSession, impl_: &mut MfxIMPL) -> MfxStatus {
        let state = self.state.lock().expect("mfx simulation lock");
        match state.sessions.get(&session) {
            Some(s) => {
                *impl_ = s.impl_;
                MFX_ERR_NONE
            }
            None => MFX_ERR_INVALID_HANDLE,
        }
    }

    fn query_version(&self, session: MfxSession, ver: &mut MfxVersion) -> MfxStatus {
        let state = self.state.lock().expect("mfx simulation lock");
        match state.sessions.get(&session) {
            Some(s) => {
                *ver = s.ver;
                MFX_ERR_NONE
            }
            None => MFX_ERR_INVALID_HANDLE,
        }
    }

    fn close(&self, session: MfxSession) {
        let mut state = self.state.lock().expect("mfx simulation lock");
        state.sessions.remove(&session);
    }

    fn video_core_get_handle(
        &self,
        session: MfxSession,
        handle_type: MfxHandleType,
        handle: &mut MfxHDL,
    ) -> MfxStatus {
        let state = self.state.lock().expect("mfx simulation lock");
        match state.sessions.get(&session) {
            Some(s) => {
                // An explicit MFXVideoCORE_SetHandle wins.
                if s.handle != MfxHDL::Null && s.handle_type == handle_type {
                    *handle = s.handle.clone();
                    return MFX_ERR_NONE;
                }
                // Otherwise the runtime's default device handle for the
                // implementation's VIA is returned (a real MFX session
                // created with MFX_IMPL_HARDWARE | MFX_IMPL_VIA_* has one).
                let via = mfx_impl_via_mask(s.impl_);
                let matches = (via == MFX_IMPL_VIA_VAAPI && handle_type == MFX_HANDLE_VA_DISPLAY)
                    || (via == MFX_IMPL_VIA_D3D11 && handle_type == MFX_HANDLE_D3D11_DEVICE)
                    || (via == MFX_IMPL_VIA_D3D9
                        && handle_type == MFX_HANDLE_D3D9_DEVICE_MANAGER);
                if matches {
                    *handle = MfxHDL::Device(0x1000 + handle_type as u64);
                    MFX_ERR_NONE
                } else {
                    MFX_ERR_UNSUPPORTED
                }
            }
            None => MFX_ERR_INVALID_HANDLE,
        }
    }

    fn video_core_set_handle(
        &self,
        session: MfxSession,
        handle_type: MfxHandleType,
        handle: MfxHDL,
    ) -> MfxStatus {
        let mut state = self.state.lock().expect("mfx simulation lock");
        match state.sessions.get_mut(&session) {
            Some(s) => {
                s.handle_type = handle_type;
                s.handle = handle;
                MFX_ERR_NONE
            }
            None => MFX_ERR_INVALID_HANDLE,
        }
    }

    fn video_core_set_frame_allocator(
        &self,
        session: MfxSession,
        alloc: &MfxFrameAllocator,
    ) -> MfxStatus {
        let mut state = self.state.lock().expect("mfx simulation lock");
        match state.sessions.get_mut(&session) {
            Some(s) => {
                s.allocator = Some(*alloc);
                MFX_ERR_NONE
            }
            None => MFX_ERR_INVALID_HANDLE,
        }
    }

    fn video_core_sync_operation(
        &self,
        _session: MfxSession,
        sync: MfxSyncPoint,
        _timeout: u32,
    ) -> MfxStatus {
        let mut state = self.state.lock().expect("mfx simulation lock");
        match state.syncs.get_mut(&sync) {
            Some(s) => {
                s.done = true;
                MFX_ERR_NONE
            }
            None => MFX_ERR_INVALID_HANDLE,
        }
    }

    fn join_session(&self, parent: MfxSession, child: MfxSession) -> MfxStatus {
        let mut state = self.state.lock().expect("mfx simulation lock");
        if !state.sessions.contains_key(&parent) || !state.sessions.contains_key(&child) {
            return MFX_ERR_INVALID_HANDLE;
        }
        if let Some(p) = state.sessions.get_mut(&parent) {
            p.joined.push(child);
        }
        MFX_ERR_NONE
    }

    fn video_vpp_init(&self, session: MfxSession, par: &MfxVideoParam) -> MfxStatus {
        let mut state = self.state.lock().expect("mfx simulation lock");
        match state.sessions.get_mut(&session) {
            Some(s) => {
                s.vpp_init = true;
                s.vpp_par = par.clone();
                MFX_ERR_NONE
            }
            None => MFX_ERR_INVALID_HANDLE,
        }
    }

    fn video_vpp_close(&self, session: MfxSession) {
        let mut state = self.state.lock().expect("mfx simulation lock");
        if let Some(s) = state.sessions.get_mut(&session) {
            s.vpp_init = false;
            s.last_request = None;
        }
    }

    fn video_vpp_run_frame_async(
        &self,
        session: MfxSession,
        in_surface: &MfxFrameSurface1,
        out_surface: &MfxFrameSurface1,
        sync: &mut MfxSyncPoint,
    ) -> MfxStatus {
        let mut state = self.state.lock().expect("mfx simulation lock");
        let Some(s) = state.sessions.get_mut(&session) else {
            return MFX_ERR_INVALID_HANDLE;
        };
        if !s.vpp_init {
            return MFX_ERR_NOT_INITIALIZED;
        }
        s.last_request = Some(VppRequest {
            in_surface: in_surface.clone(),
            out_surface: out_surface.clone(),
        });
        let id = self.alloc_handle(&mut state);
        state.syncs.insert(id, SimSync { done: false });
        *sync = id;
        MFX_ERR_NONE
    }

    fn vpp_last_request(&self, session: MfxSession) -> Option<VppRequest> {
        let state = self.state.lock().expect("mfx simulation lock");
        state
            .sessions
            .get(&session)
            .and_then(|s| s.last_request.clone())
    }

    fn load(&self) -> MfxLoader {
        let mut state = self.state.lock().expect("mfx simulation lock");
        let id = self.alloc_handle(&mut state);
        state.loaders.insert(
            id,
            SimLoader {
                configs: Vec::new(),
                impls: vec![Self::default_impl_description()],
            },
        );
        id
    }

    fn create_config(&self, loader: MfxLoader) -> MfxConfig {
        let mut state = self.state.lock().expect("mfx simulation lock");
        let id = self.alloc_handle(&mut state);
        state.configs.insert(id, SimConfig::default());
        if let Some(l) = state.loaders.get_mut(&loader) {
            l.configs.push(id);
        }
        id
    }

    fn set_config_filter_property(
        &self,
        cfg: MfxConfig,
        name: &str,
        value: &MfxVariant,
    ) -> MfxStatus {
        let mut state = self.state.lock().expect("mfx simulation lock");
        match state.configs.get_mut(&cfg) {
            Some(c) => {
                c.properties.push((name.to_string(), *value));
                MFX_ERR_NONE
            }
            None => MFX_ERR_INVALID_HANDLE,
        }
    }

    fn enum_implementations(
        &self,
        loader: MfxLoader,
        idx: u32,
        caps: i32,
    ) -> Result<MfxImplDescription, MfxStatus> {
        let _ = caps;
        let state = self.state.lock().expect("mfx simulation lock");
        let Some(l) = state.loaders.get(&loader) else {
            return Err(MFX_ERR_INVALID_HANDLE);
        };
        match l.impls.get(idx as usize) {
            Some(d) => Ok(*d),
            None => Err(MFX_ERR_NOT_FOUND),
        }
    }

    fn create_session_from_loader(
        &self,
        loader: MfxLoader,
        idx: u32,
    ) -> Result<MfxSession, MfxStatus> {
        let mut state = self.state.lock().expect("mfx simulation lock");
        let (impl_, ver) = {
            let Some(l) = state.loaders.get(&loader) else {
                return Err(MFX_ERR_INVALID_HANDLE);
            };
            let Some(d) = l.impls.get(idx as usize) else {
                return Err(MFX_ERR_NOT_FOUND);
            };
            (d.impl_, d.api_version)
        };
        let id = self.alloc_handle(&mut state);
        state.sessions.insert(
            id,
            SimSession {
                impl_,
                ver,
                handle: MfxHDL::Null,
                handle_type: 0,
                vpp_init: false,
                vpp_par: MfxVideoParam::default(),
                allocator: None,
                joined: Vec::new(),
                last_request: None,
            },
        );
        Ok(id)
    }

    fn disp_release_impl_description(&self, _loader: MfxLoader) {}

    fn unload(&self, loader: MfxLoader) {
        let mut state = self.state.lock().expect("mfx simulation lock");
        if let Some(l) = state.loaders.remove(&loader) {
            for cfg in l.configs {
                state.configs.remove(&cfg);
            }
        }
    }

    fn init(&self, impl_: MfxIMPL, ver: &MfxVersion) -> Result<MfxSession, MfxStatus> {
        let mut state = self.state.lock().expect("mfx simulation lock");
        let id = self.alloc_handle(&mut state);
        state.sessions.insert(
            id,
            SimSession {
                impl_,
                ver: *ver,
                handle: MfxHDL::Null,
                handle_type: 0,
                vpp_init: false,
                vpp_par: MfxVideoParam::default(),
                allocator: None,
                joined: Vec::new(),
                last_request: None,
            },
        );
        Ok(id)
    }
}

// ======================================================================
// hwcontext.h / hwcontext_internal.h — shells (hwcontext.c is not ported;
// see module docs deviation 10)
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

/// `AVHWDeviceContext` (hwcontext.h).
///
/// The C struct is reference-counted through an `AVBufferRef`; this port
/// hands out the plain struct shared with `Arc<AVHWDeviceContext>` (the
/// device is immutable after init, matching the C contract).  `av_class` is
/// `None` (deviation 9).
pub struct AVHWDeviceContext {
    /// `const AVClass *av_class`.
    pub av_class: Option<Arc<crate::opt::AVClass>>,
    /// `enum AVHWDeviceType type`.
    pub type_: AVHWDeviceType,
    /// `void *hwctx` — the format-specific context ([`QSVDeviceContext`] or
    /// a child VAAPI/D3D11VA/DXVA2 context).
    pub hwctx: Option<Box<dyn Any + Send + Sync>>,
    /// `void (*free)(struct AVHWDeviceContext *ctx)`.
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// `void *user_opaque` — a [`QSVDevicePriv`] for QSV devices.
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
    /// `av_hwdevice_ctx_alloc(type)` shell.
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
    pub av_class: Option<Arc<crate::opt::AVClass>>,
    /// `AVBufferRef *device_ref` (C reference to the device context).
    pub device_ref: Option<Arc<AVHWDeviceContext>>,
    /// `AVHWDeviceContext *device_ctx`.
    pub device_ctx: Option<Arc<AVHWDeviceContext>>,
    /// `void *hwctx` — the format-specific context ([`QSVFramesContext`]).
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
    /// Rust-only unique id (the frame-allocator `pthis` key; C passes the
    /// `AVHWFramesContext *` itself).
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
            id: 0,
        }
    }
}

/// Monotonic frames-context id counter (starts at 1 so 0 can mean NULL).
static NEXT_FRAMES_ID: AtomicU64 = AtomicU64::new(1);

/// `av_frame_alloc()`-style id for a fresh frames context.
fn next_frames_id() -> u64 {
    NEXT_FRAMES_ID.fetch_add(1, Ordering::Relaxed)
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
/// and carries the QSV mapping as the typed [`QsvMapPriv`] enum.
pub struct HWMapDescriptor {
    /// `AVFrame *source` — the frame the mapping was made from.
    pub source: AVFrame,
    /// `AVBufferRef *hw_frames_ctx`.
    pub hw_frames_ctx: Option<AVBuffer>,
    /// `void (*unmap)(AVHWFramesContext *, HWMapDescriptor *)`.
    pub unmap: Option<HwMapUnmapFn>,
    /// `void *priv` — the backend-specific mapping.
    pub priv_: Option<Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for HWMapDescriptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HWMapDescriptor")
            .field("has_source", &self.source.buf[0].is_some())
            .field("has_hw_frames_ctx", &self.hw_frames_ctx.is_some())
            .field("has_unmap", &self.unmap.is_some())
            .finish_non_exhaustive()
    }
}

/// The QSV mapping private data ([`HWMapDescriptor::priv_`]): the surface
/// copy allocated by [`qsv_dynamic_pool_map_to`] /
/// [`qsv_fixed_pool_map_to`] (C: the `mfxFrameSurface1 *` passed as `priv`
/// or stored in `data[3]`).
#[derive(Debug)]
pub struct QsvMapPriv {
    /// The internal surface (C: `mfxFrameSurface1 *surfaces_internal`).
    pub surface: Arc<Mutex<MfxFrameSurface1>>,
}

// ======================================================================
// hwcontext_vaapi.h / hwcontext_d3d11va.h / hwcontext_dxva2.h — child
// device contexts (minimal, simulated surfaces; see deviation 10)
// ======================================================================

/// `AVVAAPIDeviceContext` (hwcontext_vaapi.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVVAAPIDeviceContext {
    /// `VADisplay display` — set from the QSV device handle.
    pub display: usize,
    /// `unsigned int driver_quirks`.
    pub driver_quirks: u32,
}

/// `AVVAAPIFramesContext` (hwcontext_vaapi.h).
#[derive(Debug, Default)]
pub struct AVVAAPIFramesContext {
    /// `VASurfaceID *surface_ids` (C NULL for dynamic pools).
    pub surface_ids: Option<Arc<Mutex<Vec<VASurfaceID>>>>,
    /// `int nb_surfaces`.
    pub nb_surfaces: i32,
}

/// `AVD3D11FrameDescriptor` (hwcontext_d3d11va.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVD3D11FrameDescriptor {
    /// `ID3D11Texture2D *texture` (opaque token).
    pub texture: usize,
    /// `intptr_t index`.
    pub index: isize,
}

/// `AVD3D11VADeviceContext` (hwcontext_d3d11va.h).
#[derive(Debug, Clone, Copy, Default)]
pub struct AVD3D11VADeviceContext {
    /// `ID3D11Device *device` (opaque token).
    pub device: usize,
    /// `ID3D11DeviceContext *device_context`.
    pub device_context: usize,
    /// `ID3D11VideoDevice *video_device`.
    pub video_device: usize,
    /// `ID3D11VideoContext *video_context`.
    pub video_context: usize,
    /// `D3D11_TEXTURE2D_DESC.BindFlags`.
    pub bind_flags: u32,
    /// `D3D11_TEXTURE2D_DESC.MiscFlags`.
    pub misc_flags: u32,
}

/// `AVD3D11VAFramesContext` (hwcontext_d3d11va.h).
#[derive(Debug, Clone, Default)]
pub struct AVD3D11VAFramesContext {
    /// `ID3D11Texture2D *texture` (opaque token).
    pub texture: usize,
    /// `D3D11_TEXTURE2D_DESC.BindFlags`.
    pub bind_flags: u32,
    /// `D3D11_TEXTURE2D_DESC.MiscFlags`.
    pub misc_flags: u32,
    /// `AVD3D11FrameDescriptor *texture_infos`.
    pub texture_infos: Option<Vec<AVD3D11FrameDescriptor>>,
}

/// `AVDXVA2DeviceContext` (hwcontext_dxva2.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDXVA2DeviceContext {
    /// `IDirect3DDeviceManager9 *devmgr` (opaque token).
    pub devmgr: usize,
}

/// `AVDXVA2FramesContext` (hwcontext_dxva2.h).
#[derive(Debug, Clone, Default)]
pub struct AVDXVA2FramesContext {
    /// `DWORD surface_type`.
    pub surface_type: u32,
    /// `IDirect3DSurface9 **surfaces` (opaque tokens).
    pub surfaces: Option<Vec<usize>>,
    /// `int nb_surfaces`.
    pub nb_surfaces: i32,
    /// `IDirectXVideoDecoder *decoder_to_release`.
    pub decoder_to_release: usize,
}

/// Downcast helpers for the `void *hwctx` fields (C casts without checking).
pub fn device_priv(ctx: &AVHWDeviceContext) -> &QSVDeviceContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_ref::<QSVDeviceContext>()
        .expect("hwctx must be a QSVDeviceContext")
}

pub fn device_priv_mut(ctx: &mut AVHWDeviceContext) -> &mut QSVDeviceContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_mut::<QSVDeviceContext>()
        .expect("hwctx must be a QSVDeviceContext")
}

pub fn frames_priv(ctx: &AVHWFramesContext) -> &QSVFramesContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_ref::<QSVFramesContext>()
        .expect("hwctx must be a QSVFramesContext")
}

pub fn frames_priv_mut(ctx: &mut AVHWFramesContext) -> &mut QSVFramesContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_mut::<QSVFramesContext>()
        .expect("hwctx must be a QSVFramesContext")
}

fn vaapi_device_priv(ctx: &AVHWDeviceContext) -> &AVVAAPIDeviceContext {
    ctx.hwctx
        .as_ref()
        .expect("hwctx must be set")
        .downcast_ref::<AVVAAPIDeviceContext>()
        .expect("hwctx must be an AVVAAPIDeviceContext")
}

fn vaapi_device_priv_mut(ctx: &mut AVHWDeviceContext) -> &mut AVVAAPIDeviceContext {
    ctx.hwctx
        .as_mut()
        .expect("hwctx must be set")
        .downcast_mut::<AVVAAPIDeviceContext>()
        .expect("hwctx must be an AVVAAPIDeviceContext")
}

fn vaapi_frames_priv(ctx: &AVHWFramesContext) -> &AVVAAPIFramesContext {
    ctx.hwctx
        .as_ref()
        .expect("hwctx must be set")
        .downcast_ref::<AVVAAPIFramesContext>()
        .expect("hwctx must be an AVVAAPIFramesContext")
}

fn vaapi_frames_priv_mut(ctx: &mut AVHWFramesContext) -> &mut AVVAAPIFramesContext {
    ctx.hwctx
        .as_mut()
        .expect("hwctx must be set")
        .downcast_mut::<AVVAAPIFramesContext>()
        .expect("hwctx must be an AVVAAPIFramesContext")
}

fn d3d11va_device_priv(ctx: &AVHWDeviceContext) -> &AVD3D11VADeviceContext {
    ctx.hwctx
        .as_ref()
        .expect("hwctx must be set")
        .downcast_ref::<AVD3D11VADeviceContext>()
        .expect("hwctx must be an AVD3D11VADeviceContext")
}

fn d3d11va_device_priv_mut(ctx: &mut AVHWDeviceContext) -> &mut AVD3D11VADeviceContext {
    ctx.hwctx
        .as_mut()
        .expect("hwctx must be set")
        .downcast_mut::<AVD3D11VADeviceContext>()
        .expect("hwctx must be an AVD3D11VADeviceContext")
}

fn d3d11va_frames_priv(ctx: &AVHWFramesContext) -> &AVD3D11VAFramesContext {
    ctx.hwctx
        .as_ref()
        .expect("hwctx must be set")
        .downcast_ref::<AVD3D11VAFramesContext>()
        .expect("hwctx must be an AVD3D11VAFramesContext")
}

fn d3d11va_frames_priv_mut(ctx: &mut AVHWFramesContext) -> &mut AVD3D11VAFramesContext {
    ctx.hwctx
        .as_mut()
        .expect("hwctx must be set")
        .downcast_mut::<AVD3D11VAFramesContext>()
        .expect("hwctx must be an AVD3D11VAFramesContext")
}

fn dxva2_device_priv(ctx: &AVHWDeviceContext) -> &AVDXVA2DeviceContext {
    ctx.hwctx
        .as_ref()
        .expect("hwctx must be set")
        .downcast_ref::<AVDXVA2DeviceContext>()
        .expect("hwctx must be an AVDXVA2DeviceContext")
}

fn dxva2_device_priv_mut(ctx: &mut AVHWDeviceContext) -> &mut AVDXVA2DeviceContext {
    ctx.hwctx
        .as_mut()
        .expect("hwctx must be set")
        .downcast_mut::<AVDXVA2DeviceContext>()
        .expect("hwctx must be an AVDXVA2DeviceContext")
}

fn dxva2_frames_priv(ctx: &AVHWFramesContext) -> &AVDXVA2FramesContext {
    ctx.hwctx
        .as_ref()
        .expect("hwctx must be set")
        .downcast_ref::<AVDXVA2FramesContext>()
        .expect("hwctx must be an AVDXVA2FramesContext")
}

fn dxva2_frames_priv_mut(ctx: &mut AVHWFramesContext) -> &mut AVDXVA2FramesContext {
    ctx.hwctx
        .as_mut()
        .expect("hwctx must be set")
        .downcast_mut::<AVDXVA2FramesContext>()
        .expect("hwctx must be an AVDXVA2FramesContext")
}

// ======================================================================
// hwcontext_qsv.h — public contexts
// ======================================================================

/// `AVQSVDeviceContext` (hwcontext_qsv.h): allocated as
/// `AVHWDeviceContext.hwctx` (the public part of [`QSVDeviceContext`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVQSVDeviceContext {
    /// `mfxSession session`.
    pub session: MfxSession,
    /// `void *loader` (oneVPL `mfxLoader` handle; 0 for legacy Media SDK).
    pub loader: MfxLoader,
}

/// `AVQSVFramesContext` (hwcontext_qsv.h): allocated as
/// `AVHWFramesContext.hwctx` (the public part of [`QSVFramesContext`]).
#[derive(Debug, Clone, Default)]
pub struct AVQSVFramesContext {
    /// `mfxFrameSurface1 *surfaces` (shared array; C NULL for dynamic pools).
    pub surfaces: Option<SurfaceArray>,
    /// `int nb_surfaces`.
    pub nb_surfaces: i32,
    /// `int frame_type` (a combination of `MFX_MEMTYPE_*`).
    pub frame_type: i32,
    /// `mfxFrameInfo *info` (copy of the write-once `frame_info`).
    pub info: Option<MfxFrameInfo>,
}

/// `typedef struct QSVDevicePriv { AVBufferRef *child_device_ctx; }`.
#[derive(Debug, Default)]
pub struct QSVDevicePriv {
    /// `AVBufferRef *child_device_ctx`.
    pub child_device_ctx: Option<Arc<AVHWDeviceContext>>,
}

/// `typedef struct QSVDeviceContext { AVQSVDeviceContext p; ... }`.
pub struct QSVDeviceContext {
    /// `AVQSVDeviceContext p` (public part, first member in C).
    pub p: AVQSVDeviceContext,
    /// `mfxHDL handle`.
    pub handle: MfxHDL,
    /// `mfxHandleType handle_type`.
    pub handle_type: MfxHandleType,
    /// `mfxVersion ver`.
    pub ver: MfxVersion,
    /// `mfxIMPL impl`.
    pub impl_: MfxIMPL,
    /// `enum AVHWDeviceType child_device_type`.
    pub child_device_type: AVHWDeviceType,
    /// `enum AVPixelFormat child_pix_fmt`.
    pub child_pix_fmt: i32,
    /// The MFX boundary (deviation 1).
    pub mfx: Arc<dyn MfxApi>,
}

impl Default for QSVDeviceContext {
    fn default() -> Self {
        Self {
            p: AVQSVDeviceContext::default(),
            handle: MfxHDL::Null,
            handle_type: 0,
            ver: MfxVersion::default(),
            impl_: MFX_IMPL_AUTO_ANY,
            child_device_type: AV_HWDEVICE_TYPE_NONE,
            child_pix_fmt: AV_PIX_FMT_NONE,
            mfx: Arc::new(SimulatedMfxApi::new()),
        }
    }
}

impl std::fmt::Debug for QSVDeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QSVDeviceContext")
            .field("session", &self.p.session)
            .field("loader", &self.p.loader)
            .field("handle", &self.handle)
            .field("handle_type", &self.handle_type)
            .field("ver", &self.ver)
            .field("impl", &self.impl_)
            .field("child_device_type", &self.child_device_type)
            .field("child_pix_fmt", &self.child_pix_fmt)
            .finish_non_exhaustive()
    }
}

/// `typedef struct QSVSurface { mfxFrameSurface1 mfx_surface; AVFrame *child_frame; }`.
#[derive(Debug)]
pub struct QSVSurface {
    /// `mfxFrameSurface1 mfx_surface`.
    pub mfx_surface: MfxFrameSurface1,
    /// `AVFrame *child_frame` (C NULL until `av_hwframe_get_buffer`).
    pub child_frame: Option<AVFrame>,
}

/// Shared surface array (`mfxFrameSurface1 *surfaces_internal`).
pub type SurfaceArray = Arc<Mutex<Vec<MfxFrameSurface1>>>;
/// Shared handle-pair array (`mfxHDLPair *handle_pairs_internal`).
pub type HandlePairArray = Arc<Mutex<Vec<MfxHDLPair>>>;
/// Shared `mem_ids` array (`mfxMemId *mem_ids`).
pub type MemIdArray = Arc<Mutex<Vec<MfxMemId>>>;

/// `typedef struct QSVFramesContext { AVQSVFramesContext p; ... }`.
pub struct QSVFramesContext {
    /// `AVQSVFramesContext p` (public part, first member in C).
    pub p: AVQSVFramesContext,
    /// `mfxSession session_download`.
    pub session_download: MfxSession,
    /// `atomic_int session_download_init`.
    pub session_download_init: AtomicI32,
    /// `mfxSession session_upload`.
    pub session_upload: MfxSession,
    /// `atomic_int session_upload_init`.
    pub session_upload_init: AtomicI32,
    /// `pthread_mutex_t session_lock` (HAVE_PTHREADS).  `Arc` so the lock
    /// can be held across [`qsv_init_internal_session`] (which borrows the
    /// context mutably).
    pub session_lock: Arc<Mutex<()>>,
    /// `AVBufferRef *child_frames_ref`.
    pub child_frames_ref: Option<Arc<AVHWFramesContext>>,
    /// `mfxFrameSurface1 *surfaces_internal`.
    pub surfaces_internal: Option<SurfaceArray>,
    /// `mfxHDLPair *handle_pairs_internal`.
    pub handle_pairs_internal: Option<HandlePairArray>,
    /// `int nb_surfaces_used`.
    pub nb_surfaces_used: Arc<AtomicI32>,
    /// `mfxMemId *mem_ids`.
    pub mem_ids: Option<MemIdArray>,
    /// `mfxFrameSurface1 **surface_ptrs` (QSV_HAVE_OPAQUE; dead under oneVPL).
    pub surface_ptrs: Option<Vec<usize>>,
    /// `mfxExtOpaqueSurfaceAlloc opaque_alloc` (QSV_HAVE_OPAQUE).
    pub opaque_alloc: MfxExtOpaqueSurfaceAlloc,
    /// `mfxExtBuffer *ext_buffers[1]` (QSV_HAVE_OPAQUE).
    pub ext_buffers: [usize; 1],
    /// `AVFrame realigned_upload_frame`.
    pub realigned_upload_frame: AVFrame,
    /// `AVFrame realigned_download_frame`.
    pub realigned_download_frame: AVFrame,
    /// `mfxFrameInfo frame_info`.
    pub frame_info: MfxFrameInfo,
    /// The MFX boundary (from the device context).
    pub mfx: Arc<dyn MfxApi>,
    /// The oneVPL `mfxLoader` handle, created once by
    /// [`qsv_init_internal_session`] and reused (C stores it in the device's
    /// `AVQSVDeviceContext.loader`; the port keeps it per frames context —
    /// see deviation 5).
    pub loader: MfxLoader,
}

impl QSVFramesContext {
    /// `av_mallocz(sizeof(QSVFramesContext))` with the session lock and
    /// atomic counters initialized.
    #[must_use]
    pub fn new() -> Self {
        Self {
            p: AVQSVFramesContext::default(),
            session_download: 0,
            session_download_init: AtomicI32::new(0),
            session_upload: 0,
            session_upload_init: AtomicI32::new(0),
            session_lock: Arc::new(Mutex::new(())),
            child_frames_ref: None,
            surfaces_internal: None,
            handle_pairs_internal: None,
            nb_surfaces_used: Arc::new(AtomicI32::new(0)),
            mem_ids: None,
            surface_ptrs: None,
            opaque_alloc: MfxExtOpaqueSurfaceAlloc::default(),
            ext_buffers: [0],
            realigned_upload_frame: AVFrame::new(),
            realigned_download_frame: AVFrame::new(),
            frame_info: MfxFrameInfo::default(),
            mfx: Arc::new(SimulatedMfxApi::new()),
            loader: 0,
        }
    }
}

impl Default for QSVFramesContext {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for QSVFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QSVFramesContext")
            .field("nb_surfaces", &self.p.nb_surfaces)
            .field("frame_type", &self.p.frame_type)
            .field("session_download", &self.session_download)
            .field("session_upload", &self.session_upload)
            .finish_non_exhaustive()
    }
}

/// Pool opaque snapshot (deviation 5): the fields the C pool allocators
/// read through the `AVHWFramesContext *` opaque, snapshotted at
/// [`qsv_init_pool`] time.  The mutable state is `Arc`-shared with the
/// [`QSVFramesContext`].
pub struct QSVPoolOpaque {
    /// `hwctx->nb_surfaces` (the public `p.nb_surfaces`).
    pub nb_surfaces: i32,
    /// `s->surfaces_internal`.
    pub surfaces_internal: Option<SurfaceArray>,
    /// `s->handle_pairs_internal`.
    pub handle_pairs_internal: Option<HandlePairArray>,
    /// `s->mem_ids`.
    pub mem_ids: Option<MemIdArray>,
    /// `s->nb_surfaces_used`.
    pub nb_surfaces_used: Arc<AtomicI32>,
    /// `ctx->initial_pool_size`.
    pub initial_pool_size: i32,
    /// `ctx->sw_format`.
    pub sw_format: i32,
    /// `ctx->width`.
    pub width: i32,
    /// `ctx->height`.
    pub height: i32,
    /// `ctx->device_ctx` (for the dynamic pool's child frames).
    pub device: Option<Arc<AVHWDeviceContext>>,
    /// `s->child_frames_ref`.
    pub child_frames_ref: Option<Arc<AVHWFramesContext>>,
    /// `hwctx->frame_type`.
    pub frame_type: i32,
    /// The MFX boundary.
    pub mfx: Arc<dyn MfxApi>,
}

/// Buffer opaque for dynamic-pool buffers (the [`QSVSurface`] itself; the
/// free callback drops the data, the opaque's `Drop` frees the surface).
pub struct QSVBufferOpaque {
    /// The dynamic-pool surface (C: the `QSVSurface *` data allocation).
    pub surface: QSVSurface,
}

// ======================================================================
// libavutil/hwcontext_qsv.c — supported_pixel_formats
// ======================================================================

/// One `supported_pixel_formats[]` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupportedPixelFormat {
    /// `enum AVPixelFormat pix_fmt`.
    pub pix_fmt: i32,
    /// `uint32_t fourcc`.
    pub fourcc: u32,
    /// `uint16_t mfx_shift`.
    pub mfx_shift: u16,
}

/// `supported_pixel_formats[]` (hwcontext_qsv.c), ported for a build with
/// `CONFIG_VAAPI = CONFIG_D3D11VA = CONFIG_DXVA2 = 1` and oneVPL
/// (`QSV_VERSION_ATLEAST(1, 31)` true): 12 entries.
pub const SUPPORTED_PIXEL_FORMATS: [SupportedPixelFormat; 12] = [
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_NV12, fourcc: MFX_FOURCC_NV12, mfx_shift: 0 },
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_BGRA, fourcc: MFX_FOURCC_RGB4, mfx_shift: 0 },
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_P010LE, fourcc: MFX_FOURCC_P010, mfx_shift: 1 },
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_PAL8, fourcc: MFX_FOURCC_P8, mfx_shift: 0 },
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_YUYV422, fourcc: MFX_FOURCC_YUY2, mfx_shift: 0 },
    // CONFIG_VAAPI
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_UYVY422, fourcc: MFX_FOURCC_UYVY, mfx_shift: 0 },
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_Y210LE, fourcc: MFX_FOURCC_Y210, mfx_shift: 1 },
    // VUYX is used for VAAPI child device, the SDK only declares support for AYUV
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_VUYX, fourcc: MFX_FOURCC_AYUV, mfx_shift: 0 },
    // XV30 is used for VAAPI child device, the SDK only declares support for Y410
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_XV30LE, fourcc: MFX_FOURCC_Y410, mfx_shift: 0 },
    // QSV_VERSION_ATLEAST(1, 31)
    // P012 is used for VAAPI child device, the SDK only declares support for P016
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_P012LE, fourcc: MFX_FOURCC_P016, mfx_shift: 1 },
    // Y212 is used for VAAPI child device, the SDK only declares support for Y216
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_Y212LE, fourcc: MFX_FOURCC_Y216, mfx_shift: 1 },
    // XV36 is used for VAAPI child device, the SDK only declares support for Y416
    SupportedPixelFormat { pix_fmt: AV_PIX_FMT_XV36LE, fourcc: MFX_FOURCC_Y416, mfx_shift: 1 },
];

/// `static uint32_t qsv_fourcc_from_pix_fmt(enum AVPixelFormat pix_fmt)`.
#[must_use]
pub fn qsv_fourcc_from_pix_fmt(pix_fmt: i32) -> u32 {
    for entry in SUPPORTED_PIXEL_FORMATS.iter() {
        if entry.pix_fmt == pix_fmt {
            return entry.fourcc;
        }
    }
    0
}

/// `static uint16_t qsv_shift_from_pix_fmt(enum AVPixelFormat pix_fmt)`.
#[must_use]
pub fn qsv_shift_from_pix_fmt(pix_fmt: i32) -> u16 {
    for entry in SUPPORTED_PIXEL_FORMATS.iter() {
        if entry.pix_fmt == pix_fmt {
            return entry.mfx_shift;
        }
    }
    0
}

/// `static uint32_t qsv_get_d3d11va_bind_flags(int mem_type)` (CONFIG_D3D11VA).
#[must_use]
pub fn qsv_get_d3d11va_bind_flags(mem_type: i32) -> u32 {
    #[allow(unused_assignments)]
    let mut bind_flags = 0;
    if (mem_type & MFX_MEMTYPE_VIDEO_MEMORY_ENCODER_TARGET) != 0
        && (mem_type & MFX_MEMTYPE_INTERNAL_FRAME) != 0
    {
        bind_flags = D3D11_BIND_DECODER | D3D11_BIND_VIDEO_ENCODER;
    } else {
        bind_flags = D3D11_BIND_DECODER;
    }
    if (MFX_MEMTYPE_FROM_VPPOUT & mem_type) != 0
        || (MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET & mem_type) != 0
    {
        bind_flags = D3D11_BIND_RENDER_TARGET;
    }
    bind_flags
}

// ======================================================================
// libavutil/hwcontext_qsv.c — the frame allocator callbacks
// ======================================================================

/// Snapshot of the `QSVFramesContext` state [`frame_alloc`] reads, keyed by
/// the frames-context id (the C `pthis` is the `AVHWFramesContext *`).
#[derive(Debug, Clone, Default)]
struct FrameAllocState {
    mem_ids: Vec<MfxMemId>,
    nb_surfaces: i32,
    surfaces_info: Option<MfxFrameInfo>,
    info: Option<MfxFrameInfo>,
}

static FRAME_ALLOC_REGISTRY: std::sync::LazyLock<Mutex<HashMap<u64, FrameAllocState>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// `static mfxStatus frame_alloc(mfxHDL pthis, mfxFrameAllocRequest *req, mfxFrameAllocResponse *resp)`.
pub fn frame_alloc(
    pthis: u64,
    req: &mut MfxFrameAllocRequest,
    resp: &mut MfxFrameAllocResponse,
) -> MfxStatus {
    let state = FRAME_ALLOC_REGISTRY.lock().expect("frame alloc registry");
    let Some(s) = state.get(&pthis) else {
        return MFX_ERR_UNSUPPORTED;
    };
    let i = req.info;
    let i1 = if s.nb_surfaces != 0 {
        match s.surfaces_info {
            Some(x) => x,
            None => return MFX_ERR_UNSUPPORTED,
        }
    } else {
        match s.info {
            Some(x) => x,
            None => return MFX_ERR_UNSUPPORTED,
        }
    };

    if (req.type_ & MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET as u16) == 0
        || (req.type_ & (MFX_MEMTYPE_FROM_VPPIN as u16 | MFX_MEMTYPE_FROM_VPPOUT as u16)) == 0
        || (req.type_ & MFX_MEMTYPE_EXTERNAL_FRAME as u16) == 0
    {
        return MFX_ERR_UNSUPPORTED;
    }
    if i.width > i1.width
        || i.height > i1.height
        || i.four_cc != i1.four_cc
        || i.chroma_format != i1.chroma_format
    {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Mismatching surface properties in an allocation request: {}x{} {} {} vs {}x{} {} {}\n",
                i.width, i.height, i.four_cc, i.chroma_format, i1.width, i1.height, i1.four_cc,
                i1.chroma_format
            ),
        );
        return MFX_ERR_UNSUPPORTED;
    }

    resp.mids = Some(s.mem_ids.clone());
    resp.num_frame_actual = s.nb_surfaces as u16;

    MFX_ERR_NONE
}

/// `static mfxStatus frame_free(mfxHDL pthis, mfxFrameAllocResponse *resp)`.
pub fn frame_free(_pthis: u64, _resp: &mut MfxFrameAllocResponse) -> MfxStatus {
    MFX_ERR_NONE
}

/// `static mfxStatus frame_lock(mfxHDL pthis, mfxMemId mid, mfxFrameData *ptr)`.
pub fn frame_lock(_pthis: u64, _mid: MfxMemId, _ptr: &mut MfxFrameData) -> MfxStatus {
    MFX_ERR_UNSUPPORTED
}

/// `static mfxStatus frame_unlock(mfxHDL pthis, mfxMemId mid, mfxFrameData *ptr)`.
pub fn frame_unlock(_pthis: u64, _mid: MfxMemId, _ptr: &mut MfxFrameData) -> MfxStatus {
    MFX_ERR_UNSUPPORTED
}

/// `static mfxStatus frame_get_hdl(mfxHDL pthis, mfxMemId mid, mfxHDL *hdl)`.
///
/// C writes a `mfxHDLPair` through the out-pointer; the port passes the pair
/// directly.  A non-pair `mid` is a safe-degradation `MFX_ERR_UNSUPPORTED`
/// (C would cast unconditionally).
pub fn frame_get_hdl(_pthis: u64, mid: MfxMemId, hdl: &mut MfxHDLPair) -> MfxStatus {
    let MfxMemId::Pair(pair_src) = mid else {
        return MFX_ERR_UNSUPPORTED;
    };
    let src = pair_src.lock().expect("qsv mutex");
    hdl.first = src.first.clone();
    if src.second != MfxMemId::Infinite {
        hdl.second = src.second.clone();
    }
    MFX_ERR_NONE
}

/// `int ff_qsv_get_surface_base_handle(mfxFrameSurface1 *surf, enum AVHWDeviceType base_dev_type, void **base_handle)`.
///
/// Caller needs to allocate enough space for the base handle pointers
/// (C: `base_handle[0]`/`base_handle[1]`); the port returns the handles in
/// the slice.
pub fn ff_qsv_get_surface_base_handle(
    surf: &MfxFrameSurface1,
    base_dev_type: AVHWDeviceType,
    base_handle: &mut [MfxHDL],
) -> i32 {
    let MfxMemId::Pair(handle_pair) = &surf.data.mem_id else {
        return AVERROR_EINVAL;
    };
    let handle_pair = handle_pair.lock().expect("qsv mutex");
    match base_dev_type {
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => {
            if base_handle.is_empty() {
                return AVERROR_EINVAL;
            }
            base_handle[0] = handle_pair.first.clone();
            0
        }
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => {
            if base_handle.len() < 2 {
                return AVERROR_EINVAL;
            }
            base_handle[0] = handle_pair.first.clone();
            base_handle[1] = match &handle_pair.second {
                MfxMemId::Infinite => MfxHDL::Null,
                MfxMemId::Raw(v) => MfxHDL::D3D(*v),
                _ => MfxHDL::Null,
            };
            0
        }
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => {
            if base_handle.is_empty() {
                return AVERROR_EINVAL;
            }
            base_handle[0] = handle_pair.first.clone();
            0
        }
        _ => AVERROR_EINVAL,
    }
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_fill_border
// ======================================================================

/// `static int qsv_fill_border(AVFrame *dst, const AVFrame *src)`.
///
/// Fills the right and bottom padding of `dst` (a 16-aligned copy of `src`)
/// by repeating the last visible pixel.  Panics if the plane slices are too
/// short (C would be undefined behaviour).
pub fn qsv_fill_border(dst: &mut AVFrame, src: &AVFrame) -> i32 {
    let desc;
    if dst.format != src.format {
        return AVERROR_EINVAL;
    }
    desc = av_pix_fmt_desc_get(dst.format).expect("av_pix_fmt_desc_get");

    let mut planes_nb = 0;
    for i in 0..desc.nb_components.max(0) as usize {
        planes_nb = planes_nb.max(desc.comp[i].plane + 1);
    }

    for i in 0..planes_nb as usize {
        let swidth = match av_image_get_linesize(src.format, src.width, i) {
            Ok(v) => v as isize,
            Err(e) => e.0 as isize,
        };
        let dwidth = match av_image_get_linesize(dst.format, dst.width, i) {
            Ok(v) => v as isize,
            Err(e) => e.0 as isize,
        };
        let comp = desc.comp[i];
        if swidth < 0 || dwidth < 0 {
            av_log(None, AV_LOG_ERROR, "av_image_get_linesize failed\n");
            return AVERROR_EINVAL;
        }
        let mut sheight = src.height;
        let mut dheight = dst.height;
        if i != 0 {
            sheight = ceil_rshift(src.height as i64, desc.log2_chroma_h) as i32;
            dheight = ceil_rshift(dst.height as i64, desc.log2_chroma_h) as i32;
        }
        let linesize = dst.linesize[i];
        // fill right padding
        for y in 0..sheight {
            let line_off = y as usize * linesize as usize + swidth as usize;
            let back = if comp.depth > 8 { 2 } else { 1 };
            let cnt = (dwidth - swidth) as usize;
            let plane = dst.plane_mut(i);
            av_memcpy_backptr(plane, line_off, back, cnt);
        }
        // fill bottom padding
        for y in sheight..dheight {
            let dst_off = y as usize * linesize as usize;
            let src_off = (sheight - 1) as usize * linesize as usize;
            let width = dwidth as usize;
            let plane = dst.plane_mut(i);
            plane.copy_within(src_off..src_off + width, dst_off);
        }
    }
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_device_init
// ======================================================================

/// `static int qsv_device_init(AVHWDeviceContext *ctx)`.
pub fn qsv_device_init(ctx: &mut AVHWDeviceContext) -> i32 {
    let mut hw_handle_supported = 0;
    let mut handle_type = 0;
    let mut device_type = AV_HWDEVICE_TYPE_NONE;
    let mut pix_fmt = AV_PIX_FMT_NONE;
    let (session, mfx) = {
        let s = device_priv(ctx);
        (s.p.session, s.mfx.clone())
    };
    let mut err;
    {
        let s = device_priv_mut(ctx);
        err = mfx.query_impl(session, &mut s.impl_);
        if err == MFX_ERR_NONE {
            err = mfx.query_version(session, &mut s.ver);
        }
    }
    if err != MFX_ERR_NONE {
        av_log(None, AV_LOG_ERROR, "Error querying the session attributes\n");
        return AVERROR_UNKNOWN;
    }

    let impl_ = device_priv(ctx).impl_;
    if MFX_IMPL_VIA_VAAPI == mfx_impl_via_mask(impl_) {
        if CONFIG_VAAPI {
            handle_type = MFX_HANDLE_VA_DISPLAY;
            device_type = AV_HWDEVICE_TYPE_VAAPI;
            pix_fmt = AV_PIX_FMT_VAAPI;
            hw_handle_supported = 1;
        }
    } else if MFX_IMPL_VIA_D3D11 == mfx_impl_via_mask(impl_) {
        if CONFIG_D3D11VA {
            handle_type = MFX_HANDLE_D3D11_DEVICE;
            device_type = AV_HWDEVICE_TYPE_D3D11VA;
            pix_fmt = AV_PIX_FMT_D3D11;
            hw_handle_supported = 1;
        }
    } else if MFX_IMPL_VIA_D3D9 == mfx_impl_via_mask(impl_) {
        if CONFIG_DXVA2 {
            handle_type = MFX_HANDLE_D3D9_DEVICE_MANAGER;
            device_type = AV_HWDEVICE_TYPE_DXVA2;
            pix_fmt = AV_PIX_FMT_DXVA2_VLD;
            hw_handle_supported = 1;
        }
    }

    if hw_handle_supported != 0 {
        let s = device_priv_mut(ctx);
        err = mfx.video_core_get_handle(session, handle_type, &mut s.handle);
        if err == MFX_ERR_NONE {
            s.handle_type = handle_type;
            s.child_device_type = device_type;
            s.child_pix_fmt = pix_fmt;
        }
    }
    if device_priv(ctx).handle == MfxHDL::Null {
        av_log(
            None,
            AV_LOG_VERBOSE,
            "No supported hw handle could be retrieved from the session\n",
        );
    }
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_frames_uninit
// ======================================================================

/// `static void qsv_frames_uninit(AVHWFramesContext *ctx)`.
pub fn qsv_frames_uninit(ctx: &mut AVHWFramesContext) {
    let id = ctx.id;
    let f = frames_priv_mut(ctx);
    if f.session_download != 0 {
        f.mfx.video_vpp_close(f.session_download);
        f.mfx.close(f.session_download);
    }
    f.session_download = 0;
    f.session_download_init.store(0, Ordering::SeqCst);

    if f.session_upload != 0 {
        f.mfx.video_vpp_close(f.session_upload);
        f.mfx.close(f.session_upload);
    }
    f.session_upload = 0;
    f.session_upload_init.store(0, Ordering::SeqCst);

    // pthread_mutex_destroy(&s->session_lock) — the Mutex<()> is dropped.
    f.mem_ids = None; // av_freep(&s->mem_ids)
    f.surface_ptrs = None; // av_freep(&s->surface_ptrs)
    f.surfaces_internal = None; // av_freep(&s->surfaces_internal)
    f.handle_pairs_internal = None; // av_freep(&s->handle_pairs_internal)
    av_frame_unref(&mut f.realigned_upload_frame);
    av_frame_unref(&mut f.realigned_download_frame);
    f.child_frames_ref = None; // av_buffer_unref(&s->child_frames_ref)
    FRAME_ALLOC_REGISTRY
        .lock()
        .expect("frame alloc registry")
        .remove(&id);
}

// ======================================================================
// libavutil/hwcontext_qsv.c — the frame pool
// ======================================================================

/// `static void qsv_pool_release_dummy(void *opaque, uint8_t *data)`.
///
/// C is a no-op (the buffer points into `surfaces_internal`, not owned);
/// the port's pool buffer owns a [`QSVBufferOpaque`] snapshot, dropped with
/// the data by the pool.
pub fn qsv_pool_release_dummy(_opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    drop(data);
}

/// `static void qsv_pool_release(void *opaque, uint8_t *data)`.
///
/// C frees the `QSVSurface` (child frame, handle pair, VAAPI surface id).
/// The port owns the [`QSVSurface`] in the buffer opaque, so dropping the
/// data is enough — the opaque's `Drop` runs right after this callback.
pub fn qsv_pool_release(_opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    drop(data);
}

/// `static AVBufferRef *qsv_fixed_pool_alloc(void *opaque, size_t size)`.
fn qsv_fixed_pool_alloc(o: &QSVPoolOpaque, _size: usize) -> Option<AVBufferRef> {
    let used = o.nb_surfaces_used.fetch_add(1, Ordering::SeqCst);
    if used >= o.nb_surfaces {
        o.nb_surfaces_used.fetch_sub(1, Ordering::SeqCst);
        return None;
    }
    let surfaces = o.surfaces_internal.as_ref()?;
    let surfaces = surfaces.lock().expect("qsv surfaces lock");
    let surface = surfaces.get(used as usize)?;
    let qsv_surface = QSVSurface {
        mfx_surface: surface.clone(),
        child_frame: None,
    };
    let data = (used as u64).to_ne_bytes().to_vec();
    let opaque: AVBufferOpaque = Box::new(QSVBufferOpaque { surface: qsv_surface });
    av_buffer_create(data, Some(qsv_pool_release_dummy), Some(opaque), 0)
}

/// `static AVBufferRef *qsv_dynamic_pool_alloc(void *opaque, size_t size)`.
fn qsv_dynamic_pool_alloc(o: &QSVPoolOpaque, _size: usize) -> Option<AVBufferRef> {
    let child_frames_ref = o.child_frames_ref.clone()?;
    // C: child_frames_ctx = (AVHWFramesContext*)s->child_frames_ref->data;
    //    if (!child_frames_ctx->device_ctx) goto fail;
    //    if (child_frames_ctx->device_ctx->type == AV_HWDEVICE_TYPE_DXVA2) ...
    let child_type = child_frames_ref
        .device_ctx
        .as_ref()
        .map(|d| d.type_)
        .unwrap_or(AV_HWDEVICE_TYPE_NONE);

    if child_type == AV_HWDEVICE_TYPE_DXVA2 && CONFIG_DXVA2 {
        av_log(
            None,
            AV_LOG_ERROR,
            "QSV on dxva2 requires a fixed frame pool size\n",
        );
        return None;
    }

    let mut qsv_surface = QSVSurface {
        mfx_surface: MfxFrameSurface1::default(),
        child_frame: Some(av_frame_alloc()),
    };

    // ret = av_hwframe_get_buffer(s->child_frames_ref, qsv_surface->child_frame, 0);
    let ret = av_hwframe_get_buffer(&child_frames_ref, qsv_surface.child_frame.as_mut()?, 0);
    if ret < 0 {
        return None;
    }

    let handle_pairs_internal = Arc::new(Mutex::new(MfxHDLPair::default()));

    // ret = qsv_init_surface(ctx, &qsv_surface->mfx_surface);
    {
        let mut ctx = AVHWFramesContext {
            sw_format: o.sw_format,
            width: o.width,
            height: o.height,
            ..Default::default()
        };
        let ret = qsv_init_surface(&mut ctx, &mut qsv_surface.mfx_surface);
        if ret < 0 {
            return None;
        }
    }

    if child_type == AV_HWDEVICE_TYPE_VAAPI && CONFIG_VAAPI {
        let child_frame = qsv_surface.child_frame.as_ref()?;
        let surface_id = child_frame.data_offset[3] as VASurfaceID;
        handle_pairs_internal.lock().expect("qsv mutex").first = MfxHDL::VaSurfaceId(Arc::new(Mutex::new(surface_id)));
        handle_pairs_internal.lock().expect("qsv mutex").second = MfxMemId::Infinite;
    }

    if child_type == AV_HWDEVICE_TYPE_D3D11VA && CONFIG_D3D11VA {
        let child_frame = qsv_surface.child_frame.as_ref()?;
        let bind_flags = d3d11va_frames_bind_flags(&child_frames_ref);
        handle_pairs_internal.lock().expect("qsv mutex").first = MfxHDL::D3D(child_frame.data_offset[0] as u64);
        if bind_flags & D3D11_BIND_RENDER_TARGET != 0 {
            handle_pairs_internal.lock().expect("qsv mutex").second = MfxMemId::Infinite;
        } else {
            handle_pairs_internal.lock().expect("qsv mutex").second = MfxMemId::Raw(child_frame.data_offset[1] as u64);
        }
    }

    qsv_surface.mfx_surface.data.mem_id = MfxMemId::Pair(handle_pairs_internal.clone());
    let data = 0u64.to_ne_bytes().to_vec();
    let opaque: AVBufferOpaque = Box::new(QSVBufferOpaque { surface: qsv_surface });
    av_buffer_create(data, Some(qsv_pool_release), Some(opaque), 0)
}

/// `static AVBufferRef *qsv_pool_alloc(void *opaque, size_t size)`.
pub fn qsv_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let o = opaque.downcast_ref::<QSVPoolOpaque>()?;
    if o.nb_surfaces == 0 {
        qsv_dynamic_pool_alloc(o, size)
    } else {
        qsv_fixed_pool_alloc(o, size)
    }
}

/// The D3D11VA child frames context's `BindFlags` (0 for non-D3D11VA).
fn d3d11va_frames_bind_flags(ctx: &AVHWFramesContext) -> u32 {
    if ctx.device_ctx.as_ref().map(|d| d.type_) == Some(AV_HWDEVICE_TYPE_D3D11VA) {
        d3d11va_frames_priv(ctx).bind_flags
    } else {
        0
    }
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_init_child_ctx
// ======================================================================

/// `static int qsv_init_child_ctx(AVHWFramesContext *ctx)`.
pub fn qsv_init_child_ctx(ctx: &mut AVHWFramesContext) -> i32 {
    let device = ctx.device_ctx.clone().expect("device_ctx must be set");
    let sw_format = ctx.sw_format;
    let initial_pool_size = ctx.initial_pool_size;
    let width = ctx.width;
    let height = ctx.height;
    let (handle, child_device_type, child_pix_fmt) = {
        let d = device_priv(&device);
        (d.handle.clone(), d.child_device_type, d.child_pix_fmt)
    };

    if handle == MfxHDL::Null {
        av_log(
            None,
            AV_LOG_ERROR,
            "Cannot create a non-opaque internal surface pool without a hardware handle\n",
        );
        return AVERROR_EINVAL;
    }

    let mut child_device_ctx =
        match av_hwdevice_ctx_alloc(child_device_type) {
            Some(c) => c,
            None => return AVERROR_ENOMEM,
        };

    // Set the child device handle from the QSV device handle.
    match child_device_ctx.type_ {
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => {
            let h = match &handle {
                MfxHDL::Device(d) => *d,
                MfxHDL::D3D(d) => *d,
                _ => 0,
            };
            vaapi_device_priv_mut(&mut child_device_ctx).display = h as usize;
        }
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => {
            let h = match &handle {
                MfxHDL::Device(d) => *d,
                MfxHDL::D3D(d) => *d,
                _ => 0,
            };
            d3d11va_device_priv_mut(&mut child_device_ctx).device = h as usize;
            // ID3D11Device_AddRef((ID3D11Device*)device_priv->handle) — simulated.
        }
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => {
            let h = match &handle {
                MfxHDL::Device(d) => *d,
                MfxHDL::D3D(d) => *d,
                _ => 0,
            };
            dxva2_device_priv_mut(&mut child_device_ctx).devmgr = h as usize;
        }
        _ => {}
    }

    let mut ret = av_hwdevice_ctx_init(&mut child_device_ctx);
    if ret < 0 {
        av_log(None, AV_LOG_ERROR, "Error initializing a child device context\n");
        return ret;
    }

    let child_device_ctx = Arc::new(child_device_ctx);
    let mut child_frames_ctx = match av_hwframe_ctx_alloc(&child_device_ctx) {
        Some(c) => c,
        None => return AVERROR_ENOMEM,
    };

    child_frames_ctx.format = child_pix_fmt;
    child_frames_ctx.sw_format = sw_format;
    child_frames_ctx.initial_pool_size = initial_pool_size;
    child_frames_ctx.width = ffalign(width as i64, 16) as i32;
    child_frames_ctx.height = ffalign(height as i64, 16) as i32;

    if child_device_ctx.type_ == AV_HWDEVICE_TYPE_D3D11VA && CONFIG_D3D11VA {
        let f = frames_priv_mut(ctx);
        let mut frame_type = f.p.frame_type;
        if frame_type == 0 {
            frame_type = MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET;
        }
        let mut misc_flags = 0;
        if frame_type & MFX_MEMTYPE_SHARED_RESOURCE != 0 {
            misc_flags = D3D11_RESOURCE_MISC_SHARED;
        }
        let bind_flags = qsv_get_d3d11va_bind_flags(frame_type);
        f.p.frame_type = frame_type;
        let mut hw = AVD3D11VAFramesContext::default();
        hw.misc_flags = misc_flags;
        hw.bind_flags = bind_flags;
        child_frames_ctx.hwctx = Some(Box::new(hw));
    }
    if child_device_ctx.type_ == AV_HWDEVICE_TYPE_DXVA2 && CONFIG_DXVA2 {
        let frame_type = frames_priv(ctx).p.frame_type;
        let surface_type = if frame_type & MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET != 0 {
            DXVA2_VideoProcessorRenderTarget
        } else {
            DXVA2_VideoDecoderRenderTarget
        };
        let mut hw = AVDXVA2FramesContext::default();
        hw.surface_type = surface_type;
        child_frames_ctx.hwctx = Some(Box::new(hw));
    }

    ret = av_hwframe_ctx_init(&mut child_frames_ctx);
    if ret < 0 {
        av_log(None, AV_LOG_ERROR, "Error initializing a child frames context\n");
        return ret;
    }

    let child_frames_ctx = Arc::new(child_frames_ctx);
    let f = frames_priv_mut(ctx);
    // C: for (i = 0; i < ctx->initial_pool_size; i++) { ... } — the surface
    // linking only runs for fixed pools; the frame_type assignment is
    // unconditional.
    let n = initial_pool_size.max(0) as usize;
    match child_device_ctx.type_ {
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => {
            let child_hwctx = vaapi_frames_priv(&child_frames_ctx);
            if n > 0 {
                let ids = child_hwctx
                    .surface_ids
                    .as_ref()
                    .expect("vaapi child surface_ids")
                    .lock()
                    .expect("vaapi surface_ids lock");
                let mut pairs = f
                    .handle_pairs_internal
                    .as_ref()
                    .expect("handle_pairs_internal")
                    .lock()
                    .expect("handle_pairs lock");
                let mut surfaces = f
                    .surfaces_internal
                    .as_ref()
                    .expect("surfaces_internal")
                    .lock()
                    .expect("surfaces lock");
                for i in 0..n {
                    let id = ids.get(i).copied().unwrap_or(0);
                    pairs[i].first = MfxHDL::VaSurfaceId(Arc::new(Mutex::new(id)));
                    pairs[i].second = MfxMemId::Infinite;
                    surfaces[i].data.mem_id = MfxMemId::Pair(Arc::new(Mutex::new(pairs[i].clone())));
                }
            }
            f.p.frame_type = MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET;
        }
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => {
            let child_hwctx = d3d11va_frames_priv(&child_frames_ctx);
            let bind_flags = child_hwctx.bind_flags;
            if n > 0 {
                let texture_infos = child_hwctx.texture_infos.clone().unwrap_or_default();
                let mut pairs = f
                    .handle_pairs_internal
                    .as_ref()
                    .expect("handle_pairs_internal")
                    .lock()
                    .expect("handle_pairs lock");
                let mut surfaces = f
                    .surfaces_internal
                    .as_ref()
                    .expect("surfaces_internal")
                    .lock()
                    .expect("surfaces lock");
                for i in 0..n {
                    let ti = texture_infos.get(i).copied().unwrap_or_default();
                    pairs[i].first = MfxHDL::D3D(ti.texture as u64);
                    if bind_flags & D3D11_BIND_RENDER_TARGET != 0 {
                        pairs[i].second = MfxMemId::Infinite;
                    } else {
                        pairs[i].second = MfxMemId::Raw(ti.index as u64);
                    }
                    surfaces[i].data.mem_id = MfxMemId::Pair(Arc::new(Mutex::new(pairs[i].clone())));
                }
            }
            if bind_flags & D3D11_BIND_RENDER_TARGET != 0 {
                f.p.frame_type |= MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET;
            } else {
                f.p.frame_type |= MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET;
            }
        }
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => {
            let child_hwctx = dxva2_frames_priv(&child_frames_ctx);
            if n > 0 {
                let surfaces_arr = child_hwctx.surfaces.clone().unwrap_or_default();
                let mut pairs = f
                    .handle_pairs_internal
                    .as_ref()
                    .expect("handle_pairs_internal")
                    .lock()
                    .expect("handle_pairs lock");
                let mut surfaces = f
                    .surfaces_internal
                    .as_ref()
                    .expect("surfaces_internal")
                    .lock()
                    .expect("surfaces lock");
                for i in 0..n {
                    let s = surfaces_arr.get(i).copied().unwrap_or(0);
                    pairs[i].first = MfxHDL::D3D(s as u64);
                    pairs[i].second = MfxMemId::Infinite;
                    surfaces[i].data.mem_id = MfxMemId::Pair(Arc::new(Mutex::new(pairs[i].clone())));
                }
            }
            if child_hwctx.surface_type == DXVA2_VideoProcessorRenderTarget {
                f.p.frame_type = MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET;
            } else {
                f.p.frame_type = MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET;
            }
        }
        _ => {}
    }
    f.child_frames_ref = Some(child_frames_ctx);
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_init_surface
// ======================================================================

/// `static int qsv_init_surface(AVHWFramesContext *ctx, mfxFrameSurface1 *surf)`.
pub fn qsv_init_surface(ctx: &AVHWFramesContext, surf: &mut MfxFrameSurface1) -> i32 {
    let desc = match av_pix_fmt_desc_get(ctx.sw_format) {
        Some(d) => d,
        None => return AVERROR_EINVAL,
    };
    let fourcc = qsv_fourcc_from_pix_fmt(ctx.sw_format);
    if fourcc == 0 {
        return AVERROR_EINVAL;
    }

    surf.info.bit_depth_luma = desc.comp[0].depth as u16;
    surf.info.bit_depth_chroma = desc.comp[0].depth as u16;
    surf.info.shift = qsv_shift_from_pix_fmt(ctx.sw_format);

    if desc.log2_chroma_w != 0 && desc.log2_chroma_h != 0 {
        surf.info.chroma_format = MFX_CHROMAFORMAT_YUV420;
    } else if desc.log2_chroma_w != 0 {
        surf.info.chroma_format = MFX_CHROMAFORMAT_YUV422;
    } else {
        surf.info.chroma_format = MFX_CHROMAFORMAT_YUV444;
    }

    surf.info.four_cc = fourcc;
    surf.info.width = ffalign(ctx.width as i64, 16) as u16;
    surf.info.crop_w = ctx.width as u16;
    surf.info.height = ffalign(ctx.height as i64, 16) as u16;
    surf.info.crop_h = ctx.height as u16;
    surf.info.frame_rate_ext_n = 25;
    surf.info.frame_rate_ext_d = 1;
    surf.info.pic_struct = MFX_PICSTRUCT_PROGRESSIVE;

    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_init_pool
// ======================================================================

/// `static int qsv_init_pool(AVHWFramesContext *ctx, uint32_t fourcc)`.
pub fn qsv_init_pool(ctx: &mut AVHWFramesContext, _fourcc: u32) -> i32 {
    let initial_pool_size = ctx.initial_pool_size;
    if initial_pool_size < 0 {
        av_log(None, AV_LOG_ERROR, "Invalid frame pool size\n");
        return AVERROR_EINVAL;
    }
    let sw_format = ctx.sw_format;
    let width = ctx.width;
    let height = ctx.height;
    let device = ctx.device_ctx.clone();
    let mfx = device
        .as_ref()
        .map(|d| device_priv(d).mfx.clone())
        .unwrap_or_else(|| Arc::new(SimulatedMfxApi::new()));

    if initial_pool_size == 0 {
        let ret = qsv_init_child_ctx(ctx);
        if ret < 0 {
            return ret;
        }
        let (nb_surfaces_used, child_frames_ref, frame_type) = {
            let f = frames_priv(ctx);
            (f.nb_surfaces_used.clone(), f.child_frames_ref.clone(), f.p.frame_type)
        };
        let opaque = QSVPoolOpaque {
            nb_surfaces: 0,
            surfaces_internal: None,
            handle_pairs_internal: None,
            mem_ids: None,
            nb_surfaces_used,
            initial_pool_size,
            sw_format,
            width,
            height,
            device: device.clone(),
            child_frames_ref,
            frame_type,
            mfx: mfx.clone(),
        };
        let pool = av_buffer_pool_init2(
            core::mem::size_of::<MfxFrameSurface1>(),
            Some(Box::new(opaque)),
            qsv_pool_alloc,
            None,
        );
        let pool = match pool {
            Some(p) => p,
            None => return AVERROR_ENOMEM,
        };
        ctx.pool_internal = Some(Arc::new(pool));

        let mut mfx_surf1 = MfxFrameSurface1::default();
        // C ignores the return value here.
        let _ = qsv_init_surface(ctx, &mut mfx_surf1);
        let f = frames_priv_mut(ctx);
        f.frame_info = mfx_surf1.info;
        f.p.info = Some(mfx_surf1.info);
        f.p.nb_surfaces = 0;
        return 0;
    }

    let n = initial_pool_size as usize;
    let handle_pairs_internal: HandlePairArray =
        Arc::new(Mutex::new(vec![MfxHDLPair::default(); n]));
    let surfaces_internal: SurfaceArray =
        Arc::new(Mutex::new(vec![MfxFrameSurface1::default(); n]));

    {
        let mut surfaces = surfaces_internal.lock().expect("surfaces lock");
        for i in 0..n {
            let ret = qsv_init_surface(ctx, &mut surfaces[i]);
            if ret < 0 {
                return ret;
            }
        }
    }
    {
        let f = frames_priv_mut(ctx);
        f.surfaces_internal = Some(surfaces_internal.clone());
        f.handle_pairs_internal = Some(handle_pairs_internal.clone());
    }

    let frame_type = frames_priv(ctx).p.frame_type;
    if !(frame_type & MFX_MEMTYPE_OPAQUE_FRAME != 0) {
        let ret = qsv_init_child_ctx(ctx);
        if ret < 0 {
            return ret;
        }
    }

    let (nb_surfaces_used, child_frames_ref) = {
        let f = frames_priv(ctx);
        (f.nb_surfaces_used.clone(), f.child_frames_ref.clone())
    };
    let opaque = QSVPoolOpaque {
        nb_surfaces: initial_pool_size,
        surfaces_internal: Some(surfaces_internal.clone()),
        handle_pairs_internal: Some(handle_pairs_internal.clone()),
        mem_ids: None,
        nb_surfaces_used,
        initial_pool_size,
        sw_format,
        width,
        height,
        device: device.clone(),
        child_frames_ref,
        frame_type,
        mfx: mfx.clone(),
    };
    let pool = av_buffer_pool_init2(
        core::mem::size_of::<MfxFrameSurface1>(),
        Some(Box::new(opaque)),
        qsv_pool_alloc,
        None,
    );
    let pool = match pool {
        Some(p) => p,
        None => return AVERROR_ENOMEM,
    };
    ctx.pool_internal = Some(Arc::new(pool));

    let f = frames_priv_mut(ctx);
    f.p.surfaces = Some(surfaces_internal);
    f.p.nb_surfaces = initial_pool_size;
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — oneVPL config helpers
// ======================================================================

/// `static int qsv_d3d11_update_config(void *ctx, mfxHDL handle, mfxConfig cfg)` (QSV_ONEVPL).
///
/// The COM `ID3D11Device_QueryInterface`/`IDXGIAdapter_GetDesc` chain is
/// simulated: the adapter descriptor is a dummy (the oracle build has no
/// D3D11 device).  The three `MFXSetConfigFilterProperty` calls and the
/// control flow are literal.
pub fn qsv_d3d11_update_config(
    _ctx: Option<&(dyn Any + Send + Sync)>,
    _handle: MfxHDL,
    cfg: MfxConfig,
    mfx: &dyn MfxApi,
) -> i32 {
    let mut ret = AVERROR_UNKNOWN;
    if CONFIG_D3D11VA {
        // hr = ID3D11Device_QueryInterface(device, &IID_IDXGIDevice, ...);
        // hr = IDXGIDevice_GetAdapter(pDXGIDevice, &pDXGIAdapter);
        // hr = IDXGIAdapter_GetDesc(pDXGIAdapter, &adapterDesc);
        // (simulated: a dummy adapter descriptor)
        let adapter_desc_device_id: u16 = 0x0000;
        let adapter_luid: u64 = 0;

        let mut impl_value = MfxVariant::default();
        impl_value.type_ = MFX_VARIANT_TYPE_U16;
        impl_value.data.set_u16(adapter_desc_device_id);
        let mut sts = mfx.set_config_filter_property(
            cfg,
            "mfxExtendedDeviceId.DeviceID",
            &impl_value,
        );
        if sts != MFX_ERR_NONE {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Error adding a MFX configurationDeviceID property: {}.\n",
                    sts
                ),
            );
            return ret;
        }

        impl_value.type_ = MFX_VARIANT_TYPE_PTR;
        impl_value.data.set_ptr(adapter_luid);
        sts = mfx.set_config_filter_property(
            cfg,
            "mfxExtendedDeviceId.DeviceLUID",
            &impl_value,
        );
        if sts != MFX_ERR_NONE {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Error adding a MFX configurationDeviceLUID property: {}.\n",
                    sts
                ),
            );
            return ret;
        }

        impl_value.type_ = MFX_VARIANT_TYPE_U32;
        impl_value.data.set_u32(0x0001);
        sts = mfx.set_config_filter_property(
            cfg,
            "mfxExtendedDeviceId.LUIDDeviceNodeMask",
            &impl_value,
        );
        if sts != MFX_ERR_NONE {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Error adding a MFX configurationLUIDDeviceNodeMask property: {}.\n",
                    sts
                ),
            );
            return ret;
        }

        ret = 0;
    }
    ret
}

/// `static int qsv_d3d9_update_config(void *ctx, mfxHDL handle, mfxConfig cfg)` (QSV_ONEVPL).
pub fn qsv_d3d9_update_config(
    _ctx: Option<&(dyn Any + Send + Sync)>,
    _handle: MfxHDL,
    cfg: MfxConfig,
    mfx: &dyn MfxApi,
) -> i32 {
    let mut ret = AVERROR_UNKNOWN;
    if CONFIG_DXVA2 {
        // The IDirect3DDeviceManager9 -> IDirect3DDevice9Ex -> IDirect3D9Ex
        // COM chain is simulated with a dummy LUID.
        let luid: u64 = 0;
        let mut impl_value = MfxVariant::default();
        impl_value.type_ = MFX_VARIANT_TYPE_PTR;
        impl_value.data.set_ptr(luid);
        let sts = mfx.set_config_filter_property(
            cfg,
            "mfxExtendedDeviceId.DeviceLUID",
            &impl_value,
        );
        if sts != MFX_ERR_NONE {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Error adding a MFX configurationDeviceLUID property: {}.\n",
                    sts
                ),
            );
            return ret;
        }
        ret = 0;
    }
    ret
}

/// `static int qsv_va_update_config(void *ctx, mfxHDL handle, mfxConfig cfg)` (QSV_ONEVPL).
pub fn qsv_va_update_config(
    _ctx: Option<&(dyn Any + Send + Sync)>,
    _handle: MfxHDL,
    cfg: MfxConfig,
    mfx: &dyn MfxApi,
) -> i32 {
    if CONFIG_VAAPI {
        // vaGetDisplayAttributes(dpy, &attr, 1) is simulated with a dummy
        // PCI id (the oracle build has no VA display).
        let attr_value: u32 = 0;
        let mut impl_value = MfxVariant::default();
        impl_value.type_ = MFX_VARIANT_TYPE_U16;
        impl_value.data.set_u16((attr_value & 0xFFFF) as u16);
        let sts = mfx.set_config_filter_property(
            cfg,
            "mfxImplDescription.mfxDeviceDescription.DeviceID",
            &impl_value,
        );
        if sts != MFX_ERR_NONE {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Error adding a MFX configurationDeviceID property: {}.\n",
                    sts
                ),
            );
            return AVERROR_UNKNOWN;
        }
        return 0;
    }
    AVERROR_UNKNOWN
}

/// `static int qsv_new_mfx_loader(void *ctx, mfxHDL handle, mfxHandleType handle_type, mfxIMPL implementation, mfxVersion *pver, void **ploader)` (QSV_ONEVPL).
pub fn qsv_new_mfx_loader(
    ctx: Option<&(dyn Any + Send + Sync)>,
    handle: MfxHDL,
    handle_type: MfxHandleType,
    implementation: MfxIMPL,
    pver: &MfxVersion,
    mfx: &dyn MfxApi,
) -> Result<MfxLoader, i32> {
    let loader = mfx.load();
    if loader == 0 {
        av_log(None, AV_LOG_ERROR, "Error creating a MFX loader\n");
        return Err(AVERROR_UNKNOWN);
    }

    let cfg = mfx.create_config(loader);
    if cfg == 0 {
        av_log(None, AV_LOG_ERROR, "Error creating a MFX configuration\n");
        mfx.unload(loader);
        return Err(AVERROR_UNKNOWN);
    }

    let mut impl_value = MfxVariant::default();
    impl_value.type_ = MFX_VARIANT_TYPE_U32;
    impl_value.data.set_u32(if implementation == MFX_IMPL_SOFTWARE {
        MFX_IMPL_TYPE_SOFTWARE as u32
    } else {
        MFX_IMPL_TYPE_HARDWARE as u32
    });
    let mut sts = mfx.set_config_filter_property(cfg, "mfxImplDescription.Impl", &impl_value);
    if sts != MFX_ERR_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Error adding a MFX configuration property: {}.\n", sts),
        );
        mfx.unload(loader);
        return Err(AVERROR_UNKNOWN);
    }

    impl_value.type_ = MFX_VARIANT_TYPE_U32;
    impl_value.data.set_u32(pver.version());
    sts = mfx.set_config_filter_property(
        cfg,
        "mfxImplDescription.ApiVersion.Version",
        &impl_value,
    );
    if sts != MFX_ERR_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Error adding a MFX configuration property: {}.\n", sts),
        );
        mfx.unload(loader);
        return Err(AVERROR_UNKNOWN);
    }

    impl_value.type_ = MFX_VARIANT_TYPE_U32;
    impl_value.data.set_u32(0x8086); // Intel device only
    sts = mfx.set_config_filter_property(cfg, "mfxImplDescription.VendorID", &impl_value);
    if sts != MFX_ERR_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Error adding a MFX configurationVendorID property: {}.\n",
                sts
            ),
        );
        mfx.unload(loader);
        return Err(AVERROR_UNKNOWN);
    }

    if MFX_HANDLE_VA_DISPLAY == handle_type {
        if handle != MfxHDL::Null && qsv_va_update_config(ctx, handle, cfg, mfx) != 0 {
            mfx.unload(loader);
            return Err(AVERROR_UNKNOWN);
        }
        impl_value.data.set_u32(MFX_ACCEL_MODE_VIA_VAAPI as u32);
    } else if MFX_HANDLE_D3D9_DEVICE_MANAGER == handle_type {
        if handle != MfxHDL::Null && qsv_d3d9_update_config(ctx, handle, cfg, mfx) != 0 {
            mfx.unload(loader);
            return Err(AVERROR_UNKNOWN);
        }
        impl_value.data.set_u32(MFX_ACCEL_MODE_VIA_D3D9 as u32);
    } else {
        if handle != MfxHDL::Null && qsv_d3d11_update_config(ctx, handle, cfg, mfx) != 0 {
            mfx.unload(loader);
            return Err(AVERROR_UNKNOWN);
        }
        impl_value.data.set_u32(MFX_ACCEL_MODE_VIA_D3D11 as u32);
    }

    impl_value.type_ = MFX_VARIANT_TYPE_U32;
    sts = mfx.set_config_filter_property(
        cfg,
        "mfxImplDescription.AccelerationMode",
        &impl_value,
    );
    if sts != MFX_ERR_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Error adding a MFX configurationAccelerationMode property: {}.\n",
                sts
            ),
        );
        mfx.unload(loader);
        return Err(AVERROR_UNKNOWN);
    }

    Ok(loader)
}

/// `static int qsv_create_mfx_session_from_loader(void *ctx, mfxLoader loader, mfxSession *psession)` (QSV_ONEVPL).
pub fn qsv_create_mfx_session_from_loader(
    _ctx: Option<&(dyn Any + Send + Sync)>,
    loader: MfxLoader,
    mfx: &dyn MfxApi,
) -> Result<MfxSession, i32> {
    let mut impl_idx: u32 = 0;
    let mut session = 0u64;
    let mut sts;
    loop {
        // MFXEnumImplementations(loader, impl_idx, MFX_IMPLCAPS_IMPLDESCSTRUCTURE, &impl_desc)
        sts = match mfx.enum_implementations(loader, impl_idx, MFX_IMPLCAPS_IMPLDESCSTRUCTURE) {
            Ok(_) => MFX_ERR_NONE,
            Err(e) => e,
        };
        if sts == MFX_ERR_NOT_FOUND {
            break;
        } else if sts != MFX_ERR_NONE {
            impl_idx += 1;
            continue;
        }

        sts = match mfx.create_session_from_loader(loader, impl_idx) {
            Ok(s) => {
                session = s;
                MFX_ERR_NONE
            }
            Err(e) => e,
        };
        mfx.disp_release_impl_description(loader);
        if sts == MFX_ERR_NONE {
            break;
        }
        impl_idx += 1;
    }

    if sts != MFX_ERR_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Error creating a MFX session: {}.\n", sts),
        );
        if session != 0 {
            mfx.close(session);
        }
        return Err(AVERROR_UNKNOWN);
    }

    let mut ver = MfxVersion::default();
    sts = mfx.query_version(session, &mut ver);
    if sts != MFX_ERR_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Error querying a MFX session: {}.\n", sts),
        );
        mfx.close(session);
        return Err(AVERROR_UNKNOWN);
    }

    av_log(
        None,
        AV_LOG_VERBOSE,
        &format!(
            "Initialize MFX session: implementation version is {}.{}\n",
            ver.major(),
            ver.minor()
        ),
    );

    Ok(session)
}

/// `static int qsv_create_mfx_session(...)` — the oneVPL path (QSV_ONEVPL).
pub fn qsv_create_mfx_session_onevpl(
    ctx: Option<&(dyn Any + Send + Sync)>,
    handle: MfxHDL,
    handle_type: MfxHandleType,
    implementation: MfxIMPL,
    pver: &MfxVersion,
    mfx: &dyn MfxApi,
    loader: &mut MfxLoader,
) -> Result<MfxSession, i32> {
    av_log(
        None,
        AV_LOG_VERBOSE,
        &format!(
            "Use Intel(R) oneVPL to create MFX session, API version is {}.{}, the required implementation version is {}.{}\n",
            MFX_VERSION_MAJOR,
            MFX_VERSION_MINOR,
            pver.major(),
            pver.minor()
        ),
    );

    if handle_type != MFX_HANDLE_VA_DISPLAY
        && handle_type != MFX_HANDLE_D3D9_DEVICE_MANAGER
        && handle_type != MFX_HANDLE_D3D11_DEVICE
    {
        av_log(None, AV_LOG_ERROR, "Invalid MFX device handle type\n");
        return Err(AVERROR_EXDEV);
    }

    if *loader == 0 {
        let l = qsv_new_mfx_loader(ctx, handle, handle_type, implementation, pver, mfx)?;
        *loader = l;
    }

    let session = qsv_create_mfx_session_from_loader(ctx, *loader, mfx)?;
    Ok(session)
}

/// `static int qsv_create_mfx_session(...)` — the legacy Media SDK path.
pub fn qsv_create_mfx_session_legacy(
    _ctx: Option<&(dyn Any + Send + Sync)>,
    _handle: MfxHDL,
    _handle_type: MfxHandleType,
    implementation: MfxIMPL,
    pver: &MfxVersion,
    mfx: &dyn MfxApi,
) -> Result<MfxSession, i32> {
    av_log(
        None,
        AV_LOG_VERBOSE,
        &format!(
            "Use Intel(R) Media SDK to create MFX session, API version is {}.{}, the required implementation version is {}.{}\n",
            MFX_VERSION_MAJOR,
            MFX_VERSION_MINOR,
            pver.major(),
            pver.minor()
        ),
    );

    let mut ver = *pver;
    let session = match mfx.init(implementation, &mut ver) {
        Ok(s) => s,
        Err(e) => {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Error initializing an MFX session: {}.\n", e),
            );
            return Err(AVERROR_UNKNOWN);
        }
    };

    let mut sts = mfx.query_version(session, &mut ver);
    if sts != MFX_ERR_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Error querying an MFX session: {}.\n", sts),
        );
        mfx.close(session);
        return Err(AVERROR_UNKNOWN);
    }

    av_log(
        None,
        AV_LOG_VERBOSE,
        &format!(
            "Initialize MFX session: implementation version is {}.{}\n",
            ver.major(),
            ver.minor()
        ),
    );

    mfx.close(session);

    let session = match mfx.init(implementation, &mut ver) {
        Ok(s) => s,
        Err(e) => {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Error initializing an MFX session: {}.\n", e),
            );
            return Err(AVERROR_UNKNOWN);
        }
    };
    sts = MFX_ERR_NONE;
    let _ = sts;
    Ok(session)
}

/// `static int qsv_create_mfx_session(...)` — dispatches on [`QSV_ONEVPL`].
pub fn qsv_create_mfx_session(
    ctx: Option<&(dyn Any + Send + Sync)>,
    handle: MfxHDL,
    handle_type: MfxHandleType,
    implementation: MfxIMPL,
    pver: &MfxVersion,
    mfx: &dyn MfxApi,
    loader: &mut MfxLoader,
) -> Result<MfxSession, i32> {
    if QSV_ONEVPL {
        qsv_create_mfx_session_onevpl(ctx, handle, handle_type, implementation, pver, mfx, loader)
    } else {
        qsv_create_mfx_session_legacy(ctx, handle, handle_type, implementation, pver, mfx)
    }
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_init_internal_session
// ======================================================================

/// `static int qsv_init_internal_session(AVHWFramesContext *ctx, mfxSession *session, int upload)`.
///
/// The C signature returns the new session through `mfxSession *session`;
/// the port returns it.  The oneVPL loader is stored in
/// [`QSVFramesContext::loader`] (C stores it in the device's
/// `AVQSVDeviceContext.loader`; see deviation 5).
pub fn qsv_init_internal_session(
    ctx: &mut AVHWFramesContext,
    upload: bool,
) -> Result<MfxSession, i32> {
    let device = ctx.device_ctx.clone().expect("device_ctx must be set");
    let id = ctx.id;
    let (device_handle, device_handle_type, device_impl, device_ver, parent_session, frame_type, nb_surfaces, surfaces_info, info, mfx) = {
        let d = device_priv(&device);
        let f = frames_priv(ctx);
        (
            d.handle.clone(),
            d.handle_type,
            d.impl_,
            d.ver,
            d.p.session,
            f.p.frame_type,
            f.p.nb_surfaces,
            f.p.surfaces
                .as_ref()
                .and_then(|s| s.lock().ok())
                .and_then(|s| s.first().cloned())
                .map(|s| s.info),
            f.p.info,
            d.mfx.clone(),
        )
    };

    let mut impl_ = 0;
    let mut ver = MfxVersion::default();
    let mut err;
    err = mfx.query_impl(parent_session, &mut impl_);
    if err == MFX_ERR_NONE {
        err = mfx.query_version(parent_session, &mut ver);
    }
    if err != MFX_ERR_NONE {
        av_log(None, AV_LOG_ERROR, "Error querying the session attributes.\n");
        return Err(AVERROR_UNKNOWN);
    }

    let opaque_flag = if QSV_HAVE_OPAQUE {
        (frame_type & MFX_MEMTYPE_OPAQUE_FRAME) != 0
    } else {
        false
    };

    let session;
    {
        let f = frames_priv_mut(ctx);
        let mut loader = f.loader;
        session = match qsv_create_mfx_session(
            None,
            device_handle.clone(),
            device_handle_type,
            device_impl,
            &device_ver,
            mfx.as_ref(),
            &mut loader,
        ) {
            Ok(s) => s,
            Err(e) => return Err(e),
        };
        f.loader = loader;
    }

    if device_handle != MfxHDL::Null {
        err = mfx.video_core_set_handle(session, device_handle_type, device_handle.clone());
        if err != MFX_ERR_NONE {
            mfx.close(session);
            return Err(AVERROR_UNKNOWN);
        }
    }

    if qsv_runtime_version_at_least(&ver, 1, 25) {
        err = mfx.join_session(parent_session, session);
        if err != MFX_ERR_NONE {
            av_log(None, AV_LOG_ERROR, "Error joining session.\n");
            mfx.close(session);
            return Err(AVERROR_UNKNOWN);
        }
    }

    if !opaque_flag {
        let frame_allocator = MfxFrameAllocator {
            reserved: [0; 4],
            pthis: id,
            alloc: Some(frame_alloc),
            lock: Some(frame_lock),
            unlock: Some(frame_unlock),
            get_hdl: Some(frame_get_hdl),
            free: Some(frame_free),
        };
        err = mfx.video_core_set_frame_allocator(session, &frame_allocator);
        if err != MFX_ERR_NONE {
            mfx.close(session);
            return Err(AVERROR_UNKNOWN);
        }
    }

    let mut par = MfxVideoParam::default();
    if !opaque_flag {
        par.io_pattern = if upload {
            MFX_IOPATTERN_OUT_VIDEO_MEMORY
        } else {
            MFX_IOPATTERN_IN_VIDEO_MEMORY
        };
    } else {
        par.io_pattern = if upload {
            MFX_IOPATTERN_OUT_OPAQUE_MEMORY
        } else {
            MFX_IOPATTERN_IN_OPAQUE_MEMORY
        };
    }
    par.io_pattern |= if upload {
        MFX_IOPATTERN_IN_SYSTEM_MEMORY
    } else {
        MFX_IOPATTERN_OUT_SYSTEM_MEMORY
    };
    par.async_depth = 1;

    let mut in_info = match (nb_surfaces, surfaces_info, info) {
        (n, Some(s), _) if n != 0 => s,
        (_, _, Some(i)) => i,
        _ => MfxFrameInfo::default(),
    };
    in_info.frame_rate_ext_n = 25;
    in_info.frame_rate_ext_d = 1;
    par.vpp.input = in_info;
    par.vpp.output = in_info;

    err = mfx.video_vpp_init(session, &par);
    if err != MFX_ERR_NONE {
        av_log(
            None,
            AV_LOG_VERBOSE,
            "Error opening the internal VPP session.Surface upload/download will not be possible\n",
        );
        mfx.close(session);
        return Err(AVERROR_UNKNOWN);
    }

    Ok(session)
}

// ======================================================================
// libavutil/hwcontext_qsv.c — frame opaque / surface access
// ======================================================================

/// The frame's `opaque` payload for a QSV frame (deviation 4): the owning
/// pool [`AVBufferRef`] plus the surface (`Arc<Mutex<MfxFrameSurface1>>`).
/// C stores the surface *as* `frame->buf[0]->data`; safe Rust cannot alias
/// a typed object into a `Vec<u8>`, so the surface rides in `opaque`.
pub struct QSVFrameOpaque {
    /// The owning pool buffer (C: `frame->buf[0]`).
    pub buf: AVBufferRef,
    /// The surface (C: the `mfxFrameSurface1 *` at `frame->data[3]`).
    pub surface: Arc<Mutex<MfxFrameSurface1>>,
}

/// Read the surface of a QSV frame (C: `(mfxFrameSurface1 *)frame->data[3]`).
///
/// Returns `None` when the frame is not a QSV frame (C would read a garbage
/// pointer).  Mapped frames carry the surface in the [`HWMapDescriptor`]
/// private data instead.
#[must_use]
pub fn qsv_frame_surface(frame: &AVFrame) -> Option<Arc<Mutex<MfxFrameSurface1>>> {
    let opaque = frame.opaque.0.as_ref()?;
    if let Some(o) = opaque.downcast_ref::<QSVFrameOpaque>() {
        return Some(o.surface.clone());
    }
    if let Some(m) = opaque.downcast_ref::<HWMapDescriptor>() {
        if let Some(p) = &m.priv_ {
            if let Some(p) = p.downcast_ref::<QsvMapPriv>() {
                return Some(p.surface.clone());
            }
        }
    }
    None
}

/// The surface of a QSV frame, or `AVERROR(EINVAL)` (C would deref NULL).
fn qsv_frame_surface_or_einval(frame: &AVFrame) -> Result<Arc<Mutex<MfxFrameSurface1>>, i32> {
    qsv_frame_surface(frame).ok_or(AVERROR_EINVAL)
}

/// Extract the child-device data-plane mirrors from a surface `MemId`
/// (C: `surf->Data.MemId` cast to the child handle).  Returns
/// `(data0, data1, data3)` numeric mirrors.
fn memid_child_data(mem_id: &MfxMemId, child_type: AVHWDeviceType) -> (usize, usize, usize) {
    let MfxMemId::Pair(pair) = mem_id else {
        return (0, 0, 0);
    };
    let pair = pair.lock().expect("qsv mutex");
    match child_type {
        AVHWDeviceType::Vaapi => {
            let v = match &pair.first {
                MfxHDL::VaSurfaceId(cell) => *cell.lock().expect("va surface id") as usize,
                _ => 0,
            };
            (0, 0, v)
        }
        AVHWDeviceType::D3d11va => {
            let t = match &pair.first {
                MfxHDL::D3D(t) => *t as usize,
                _ => 0,
            };
            let idx = match &pair.second {
                MfxMemId::Infinite => 0,
                MfxMemId::Raw(v) => *v as usize,
                _ => 0,
            };
            (t, idx, 0)
        }
        AVHWDeviceType::Dxva2 => {
            let v = match &pair.first {
                MfxHDL::D3D(t) => *t as usize,
                _ => 0,
            };
            (0, 0, v)
        }
        _ => (0, 0, 0),
    }
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_frames_init
// ======================================================================

/// `static int qsv_frames_init(AVHWFramesContext *ctx)`.
pub fn qsv_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    let sw_format = ctx.sw_format;
    let pool_present = ctx.pool.is_some();
    let device = ctx.device_ctx.clone().expect("device_ctx must be set");
    let mfx = device_priv(&device).mfx.clone();
    let opaque_flag = QSV_HAVE_OPAQUE
        && (frames_priv(ctx).p.frame_type & MFX_MEMTYPE_OPAQUE_FRAME) != 0;

    let fourcc = qsv_fourcc_from_pix_fmt(sw_format);
    if fourcc == 0 {
        av_log(None, AV_LOG_ERROR, "Unsupported pixel format\n");
        return AVERROR_ENOSYS;
    }

    if !pool_present {
        let ret = qsv_init_pool(ctx, fourcc);
        if ret < 0 {
            av_log(None, AV_LOG_ERROR, "Error creating an internal frame pool\n");
            return ret;
        }
    }

    let id = ctx.id;
    let f = frames_priv_mut(ctx);
    if !opaque_flag {
        let nb = f.p.nb_surfaces;
        let surfaces = f.p.surfaces.clone();
        let mut mem_ids: Vec<MfxMemId> = Vec::new();
        if let Some(surfaces) = surfaces {
            let surfaces = surfaces.lock().expect("surfaces lock");
            mem_ids.resize(nb.max(0) as usize, MfxMemId::Null);
            for i in 0..nb.max(0) as usize {
                mem_ids[i] = surfaces[i].data.mem_id.clone();
            }
        }
        f.mem_ids = Some(Arc::new(Mutex::new(mem_ids)));
    } else {
        // QSV_HAVE_OPAQUE path (dead under oneVPL): C allocates surface_ptrs
        // and fills opaque_alloc/ext_buffers with raw `mfxFrameSurface1 **`
        // pointers into the surfaces array.  The Rust array is behind
        // Arc<Mutex>, so the raw pointers cannot be materialized; the fields
        // are left empty (documented deviation, unreachable in this build).
        f.surface_ptrs = Some(Vec::new());
        f.opaque_alloc = MfxExtOpaqueSurfaceAlloc::default();
        f.ext_buffers = [0];
    }

    f.session_download = 0;
    f.session_upload = 0;
    f.session_download_init.store(0, Ordering::SeqCst);
    f.session_upload_init.store(0, Ordering::SeqCst);
    // pthread_mutex_init(&s->session_lock, NULL)
    f.session_lock = Arc::new(Mutex::new(()));
    // The frames context shares the device's MFX boundary (the internal
    // upload/download sessions are created through it).
    f.mfx = mfx;

    let (nb_surfaces, surfaces_info, info, mem_ids) = (
        f.p.nb_surfaces,
        f.p.surfaces
            .as_ref()
            .and_then(|s| s.lock().ok())
            .and_then(|s| s.first().cloned())
            .map(|s| s.info),
        f.p.info,
        f.mem_ids.as_ref().map(|m| m.lock().expect("mem_ids lock").clone()),
    );
    FRAME_ALLOC_REGISTRY
        .lock()
        .expect("frame alloc registry")
        .insert(
            id,
            FrameAllocState {
                mem_ids: mem_ids.unwrap_or_default(),
                nb_surfaces,
                surfaces_info,
                info,
            },
        );
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_get_buffer
// ======================================================================

/// The surface carried by a pool buffer's opaque.
///
/// The crate's pool wraps the buffer opaque in its internal `PoolRelease`,
/// so [`crate::buffer::av_buffer_pool_buffer_get_opaque`] (not
/// `av_buffer_get_opaque`) recovers the original `QSVBufferOpaque`.
fn qsv_buffer_surface(buf: &AVBufferRef) -> Option<MfxFrameSurface1> {
    let o = crate::buffer::av_buffer_pool_buffer_get_opaque(buf)?;
    let o = o.downcast_ref::<QSVBufferOpaque>()?;
    Some(o.surface.mfx_surface.clone())
}

/// `static int qsv_get_buffer(AVHWFramesContext *ctx, AVFrame *frame)`.
pub fn qsv_get_buffer(ctx: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    let pool = ctx.pool.clone().expect("ctx->pool must be set");
    let Some(buf) = av_buffer_pool_get(&pool) else {
        return AVERROR_ENOMEM;
    };
    let Some(surface) = qsv_buffer_surface(&buf) else {
        return AVERROR_EINVAL;
    };

    // C: frame->data[3] = frame->buf[0]->data — the surface IS the data
    // pointer.  The port carries the surface in frame.opaque (deviation 3).
    frame.buf[0] = Some(AVBuffer::from_bytes(buf.data()));
    frame.data_offset[3] = 0;
    frame.opaque = AVOpaque::new(QSVFrameOpaque {
        buf,
        surface: Arc::new(Mutex::new(surface)),
    });
    frame.format = AV_PIX_FMT_QSV;
    frame.width = ctx.width;
    frame.height = ctx.height;
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_transfer_get_formats
// ======================================================================

/// `static int qsv_transfer_get_formats(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub fn qsv_transfer_get_formats(
    ctx: &mut AVHWFramesContext,
    _dir: AVHWFrameTransferDirection,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    // C: fmts = av_malloc_array(2, sizeof(*fmts)); if (!fmts) return AVERROR(ENOMEM);
    if av_malloc_array(2, core::mem::size_of::<i32>()).is_none() {
        return AVERROR_ENOMEM;
    }
    *formats = Some(vec![ctx.sw_format, AV_PIX_FMT_NONE]);
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_frames_derive_from
// ======================================================================

/// `static int qsv_frames_derive_from(AVHWFramesContext *dst_ctx, AVHWFramesContext *src_ctx, int flags)`.
pub fn qsv_frames_derive_from(
    dst_ctx: &mut AVHWFramesContext,
    src_ctx: &mut AVHWFramesContext,
    _flags: i32,
) -> i32 {
    let src_hwctx = frames_priv(src_ctx);
    let nb_surfaces = src_hwctx.p.nb_surfaces;
    let surfaces = src_hwctx.p.surfaces.clone();
    let frame_type = src_hwctx.p.frame_type;
    let device_type = dst_ctx
        .device_ctx
        .as_ref()
        .map(|d| d.type_)
        .unwrap_or(AV_HWDEVICE_TYPE_NONE);

    match device_type {
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => {
            let mut surface_ids: Vec<VASurfaceID> = Vec::new();
            if let Some(surfaces) = surfaces {
                let surfaces = surfaces.lock().expect("surfaces lock");
                surface_ids.resize(nb_surfaces.max(0) as usize, 0);
                for i in 0..nb_surfaces.max(0) as usize {
                    let MfxMemId::Pair(pair) = &surfaces[i].data.mem_id else {
                        continue;
                    };
                    let pair = pair.lock().expect("qsv mutex");
                    if let MfxHDL::VaSurfaceId(cell) = &pair.first {
                        surface_ids[i] = *cell.lock().expect("va surface id");
                    }
                }
            }
            let dst = vaapi_frames_priv_mut(dst_ctx);
            dst.surface_ids = Some(Arc::new(Mutex::new(surface_ids)));
            dst.nb_surfaces = nb_surfaces;
        }
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => {
            dst_ctx.initial_pool_size = src_ctx.initial_pool_size;
            let mut texture_infos: Vec<AVD3D11FrameDescriptor> = Vec::new();
            if let Some(surfaces) = surfaces {
                let surfaces = surfaces.lock().expect("surfaces lock");
                texture_infos.resize(nb_surfaces.max(0) as usize, AVD3D11FrameDescriptor::default());
                for i in 0..nb_surfaces.max(0) as usize {
                    let MfxMemId::Pair(pair) = &surfaces[i].data.mem_id else {
                        continue;
                    };
                    let pair = pair.lock().expect("qsv mutex");
                    let t = match &pair.first {
                        MfxHDL::D3D(t) => *t as usize,
                        _ => 0,
                    };
                    let idx = match &pair.second {
                        MfxMemId::Infinite => 0,
                        MfxMemId::Raw(v) => *v as usize,
                        _ => 0,
                    };
                    texture_infos[i] = AVD3D11FrameDescriptor {
                        texture: t,
                        index: idx as isize,
                    };
                }
            }
            let dst = d3d11va_frames_priv_mut(dst_ctx);
            dst.texture_infos = Some(texture_infos);
            if frame_type & MFX_MEMTYPE_SHARED_RESOURCE != 0 {
                dst.misc_flags = D3D11_RESOURCE_MISC_SHARED;
            }
            if nb_surfaces != 0 {
                // ID3D11Texture2D_GetDesc(texture_infos[0].texture, &texDesc)
                // — simulated: the bind flags are derived from frame_type.
                dst.bind_flags = qsv_get_d3d11va_bind_flags(frame_type);
            } else {
                dst.bind_flags = qsv_get_d3d11va_bind_flags(frame_type);
            }
        }
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => {
            let mut surfaces_arr: Vec<usize> = Vec::new();
            if let Some(surfaces) = surfaces {
                let surfaces = surfaces.lock().expect("surfaces lock");
                surfaces_arr.resize(nb_surfaces.max(0) as usize, 0);
                for i in 0..nb_surfaces.max(0) as usize {
                    let MfxMemId::Pair(pair) = &surfaces[i].data.mem_id else {
                        continue;
                    };
                    let pair = pair.lock().expect("qsv mutex");
                    if let MfxHDL::D3D(t) = &pair.first {
                        surfaces_arr[i] = *t as usize;
                    }
                }
            }
            let dst = dxva2_frames_priv_mut(dst_ctx);
            dst.surfaces = Some(surfaces_arr);
            dst.nb_surfaces = nb_surfaces;
            if frame_type == MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET {
                dst.surface_type = DXVA2_VideoDecoderRenderTarget;
            } else {
                dst.surface_type = DXVA2_VideoProcessorRenderTarget;
            }
        }
        _ => return AVERROR_ENOSYS,
    }
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_map_from
// ======================================================================

/// `static int qsv_map_from(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn qsv_map_from(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    let child_frames_ref = match frames_priv(ctx).child_frames_ref.clone() {
        Some(r) => r,
        None => return AVERROR_ENOSYS,
    };
    let child_type = child_frames_ref
        .device_ctx
        .as_ref()
        .map(|d| d.type_)
        .unwrap_or(AV_HWDEVICE_TYPE_NONE);
    let surf = match qsv_frame_surface_or_einval(src) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (data0, data1, data3) = {
        let surf = surf.lock().expect("qsv mutex");
        memid_child_data(&surf.data.mem_id, child_type)
    };

    if dst.format == child_frames_ref.format {
        // ret = ff_hwframe_map_create(s->child_frames_ref, dst, src, NULL, NULL);
        let ret = ff_hwframe_map_create(&frames_ctx_buffer(&child_frames_ref), dst, src, None, None);
        if ret < 0 {
            return ret;
        }
        dst.width = src.width;
        dst.height = src.height;
        if child_type == AV_HWDEVICE_TYPE_D3D11VA {
            dst.data_offset[0] = data0;
            dst.data_offset[1] = data1;
        } else {
            dst.data_offset[3] = data3;
        }
        return 0;
    }

    let desc = av_pix_fmt_desc_get(dst.format);
    if desc.map(|d| d.flags & AV_PIX_FMT_FLAG_HWACCEL != 0).unwrap_or(false) {
        // This only supports mapping to software.
        return AVERROR_ENOSYS;
    }

    let mut dummy = av_frame_alloc();
    dummy.buf[0] = src.buf[0].clone();
    dummy.hw_frames_ctx = Some(AVBuffer::new(8));
    if dummy.buf[0].is_none() || dummy.hw_frames_ctx.is_none() {
        return AVERROR_ENOMEM;
    }
    dummy.format = child_frames_ref.format;
    dummy.width = src.width;
    dummy.height = src.height;
    if child_type == AV_HWDEVICE_TYPE_D3D11VA {
        dummy.data_offset[0] = data0;
        dummy.data_offset[1] = data1;
    } else {
        dummy.data_offset[3] = data3;
    }

    // ret = av_hwframe_map(dst, dummy, flags);
    // av_hwframe_map dispatches to the child frames context's map_from
    // (deviation 10: the crate's AVFrame.hw_frames_ctx is an opaque byte
    // buffer, so the dispatch uses the explicit child_frames_ref).
    let ret = child_map_from(&child_frames_ref, dst, &dummy, flags);
    // av_frame_free(&dummy) — the dummy is a value; its buf/hw_frames_ctx
    // clones are dropped here.
    ret
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_transfer_data_child
// ======================================================================

/// `static int qsv_transfer_data_child(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub fn qsv_transfer_data_child(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    let f = frames_priv(ctx);
    let child_frames_ref = f.child_frames_ref.clone().expect("child_frames_ref");
    let child_format = child_frames_ref.format;
    let child_type = child_frames_ref
        .device_ctx
        .as_ref()
        .map(|d| d.type_)
        .unwrap_or(AV_HWDEVICE_TYPE_NONE);
    let download = src.hw_frames_ctx.is_some();
    let surf = match qsv_frame_surface_or_einval(if download { src } else { dst }) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (data0, data1, data3) = {
        let surf = surf.lock().expect("qsv mutex");
        memid_child_data(&surf.data.mem_id, child_type)
    };

    let mut dummy = av_frame_alloc();
    dummy.format = child_format;
    dummy.width = src.width;
    dummy.height = src.height;
    dummy.buf[0] = if download {
        src.buf[0].clone()
    } else {
        dst.buf[0].clone()
    };
    if child_type == AV_HWDEVICE_TYPE_D3D11VA {
        dummy.data_offset[0] = data0;
        dummy.data_offset[1] = data1;
    } else {
        dummy.data_offset[3] = data3;
    }
    dummy.hw_frames_ctx = Some(AVBuffer::new(8));

    // ret = download ? av_hwframe_transfer_data(dst, dummy, 0)
    //                : av_hwframe_transfer_data(dummy, src, 0);
    let ret = if download {
        child_transfer_data_from(&child_frames_ref, dst, &dummy)
    } else {
        child_transfer_data_to(&child_frames_ref, &mut dummy, src)
    };

    // C clears the dummy's borrowed refs before av_frame_free so they are
    // not released; the Rust clones are simply dropped with the dummy.
    dummy.buf[0] = None;
    dummy.data_offset[3] = 0;
    dummy.hw_frames_ctx = None;
    ret
}

// ======================================================================
// libavutil/hwcontext_qsv.c — map_frame_to_surface
// ======================================================================

/// `static int map_frame_to_surface(const AVFrame *frame, mfxFrameSurface1 *surface)`.
///
/// The plane pointers are stored as `usize` numeric mirrors (the crate
/// forbids `unsafe`; the VPP simulation records them).
pub fn map_frame_to_surface(frame: &AVFrame, surface: &mut MfxFrameSurface1) -> i32 {
    let data = |i: usize| -> usize {
        frame
            .buf
            .get(i)
            .and_then(|b| b.as_ref())
            .map(|b| b.data_ptr() as usize + frame.data_offset[i])
            .unwrap_or_else(|| frame.data_offset[i])
    };
    match frame.format {
        AV_PIX_FMT_NV12 | AV_PIX_FMT_P010LE | AV_PIX_FMT_P012LE => {
            surface.data.y = data(0);
            surface.data.uv = data(1);
        }
        AV_PIX_FMT_YUV420P => {
            surface.data.y = data(0);
            surface.data.uv = data(1);
            surface.data.v = data(2);
        }
        AV_PIX_FMT_BGRA => {
            surface.data.v = data(0); // B
            surface.data.uv = data(0) + 1; // G
            surface.data.y = data(0) + 2; // R
            surface.data.a = data(0) + 3;
        }
        AV_PIX_FMT_YUYV422 => {
            surface.data.y = data(0);
            surface.data.uv = data(0) + 1; // U
            surface.data.v = data(0) + 3; // V
        }
        AV_PIX_FMT_Y210LE | AV_PIX_FMT_Y212LE => {
            surface.data.y = data(0); // Y16
            surface.data.uv = data(0) + 2; // U16
            surface.data.v = data(0) + 6; // V16
        }
        AV_PIX_FMT_VUYX => {
            surface.data.v = data(0);
            surface.data.uv = data(0) + 1; // U
            surface.data.y = data(0) + 2;
            surface.data.a = data(0) + 3;
        }
        AV_PIX_FMT_XV30LE => {
            surface.data.uv = data(0); // U
        }
        AV_PIX_FMT_XV36LE => {
            surface.data.uv = data(0); // U
            surface.data.y = data(0) + 2;
            surface.data.v = data(0) + 4;
            surface.data.a = data(0) + 6;
        }
        AV_PIX_FMT_UYVY422 if CONFIG_VAAPI => {
            surface.data.y = data(0) + 1;
            surface.data.uv = data(0); // U
            surface.data.v = data(0) + 2;
        }
        _ => return MFX_ERR_UNSUPPORTED,
    }
    surface.data.pitch = frame.linesize[0] as u16;
    surface.data.time_stamp = frame.pts as u64;
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_internal_session_check_init
// ======================================================================

/// `static int qsv_internal_session_check_init(AVHWFramesContext *ctx, int upload)`.
pub fn qsv_internal_session_check_init(ctx: &mut AVHWFramesContext, upload: bool) -> i32 {
    let inited = {
        let f = frames_priv(ctx);
        if upload {
            f.session_upload_init.load(Ordering::SeqCst)
        } else {
            f.session_download_init.load(Ordering::SeqCst)
        }
    };
    if inited != 0 {
        return 0;
    }

    // pthread_mutex_lock(&s->session_lock) — the Arc clone lets the lock be
    // held across qsv_init_internal_session (which borrows ctx mutably).
    let lock = frames_priv(ctx).session_lock.clone();
    let guard = lock.lock().expect("qsv session_lock");
    let inited = {
        let f = frames_priv(ctx);
        if upload {
            f.session_upload_init.load(Ordering::SeqCst)
        } else {
            f.session_download_init.load(Ordering::SeqCst)
        }
    };
    let mut ret = 0;
    if inited == 0 {
        ret = match qsv_init_internal_session(ctx, upload) {
            Ok(session) => {
                let f = frames_priv_mut(ctx);
                if upload {
                    f.session_upload = session;
                    f.session_upload_init.store(1, Ordering::SeqCst);
                } else {
                    f.session_download = session;
                    f.session_download_init.store(1, Ordering::SeqCst);
                }
                0
            }
            Err(e) => {
                let f = frames_priv_mut(ctx);
                if upload {
                    f.session_upload_init.store(1, Ordering::SeqCst);
                } else {
                    f.session_download_init.store(1, Ordering::SeqCst);
                }
                e
            }
        };
    }
    drop(guard);
    // pthread_mutex_unlock(&s->session_lock)
    ret
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_transfer_data_from / qsv_transfer_data_to
// ======================================================================

/// Put the realigned download frame back into the frames context (C keeps
/// `&s->realigned_download_frame` alive across the call).
fn restore_frame(ctx: &mut AVHWFramesContext, tmp: AVFrame) {
    frames_priv_mut(ctx).realigned_download_frame = tmp;
}

/// Put the realigned upload frame back into the frames context.
fn restore_upload_frame(ctx: &mut AVHWFramesContext, tmp: AVFrame) {
    frames_priv_mut(ctx).realigned_upload_frame = tmp;
}

/// `static int qsv_transfer_data_from(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub fn qsv_transfer_data_from(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    let (mfx, mut tmp_frame) = {
        let f = frames_priv_mut(ctx);
        (
            f.mfx.clone(),
            std::mem::take(&mut f.realigned_download_frame),
        )
    };

    let mut ret = qsv_internal_session_check_init(ctx, false);
    if ret < 0 {
        restore_frame(ctx, tmp_frame);
        return ret;
    }
    // C reads s->session_download *after* qsv_internal_session_check_init.
    let session_download = frames_priv(ctx).session_download;

    let mut realigned = 0;
    if dst.height & 15 != 0 || dst.linesize[0] & 15 != 0 {
        realigned = 1;
        if tmp_frame.format != dst.format
            || tmp_frame.width != ffalign(dst.linesize[0] as i64, 16) as i32
            || tmp_frame.height != ffalign(dst.height as i64, 16) as i32
        {
            av_frame_unref(&mut tmp_frame);
            tmp_frame.format = dst.format;
            tmp_frame.width = ffalign(dst.linesize[0] as i64, 16) as i32;
            tmp_frame.height = ffalign(dst.height as i64, 16) as i32;
            ret = av_frame_get_buffer(&mut tmp_frame, 0);
            if ret < 0 {
                restore_frame(ctx, tmp_frame);
                return ret;
            }
        }
    }

    if session_download == 0 {
        if frames_priv(ctx).child_frames_ref.is_some() {
            ret = qsv_transfer_data_child(ctx, dst, src);
            restore_frame(ctx, tmp_frame);
            return ret;
        }
        av_log(None, AV_LOG_ERROR, "Surface download not possible\n");
        restore_frame(ctx, tmp_frame);
        return AVERROR_ENOSYS;
    }

    let in_surface = match qsv_frame_surface_or_einval(src) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let in_copy = in_surface.lock().expect("qsv mutex").clone();
    let mut out = MfxFrameSurface1::default();
    out.info = in_copy.info;
    if realigned != 0 {
        map_frame_to_surface(&tmp_frame, &mut out);
    } else {
        map_frame_to_surface(dst, &mut out);
    }

    let mut sync = 0u64;
    let mut err;
    loop {
        err = mfx.video_vpp_run_frame_async(session_download, &in_copy, &out, &mut sync);
        if err == MFX_WRN_DEVICE_BUSY {
            av_usleep(1);
        } else {
            break;
        }
    }
    if err < 0 || sync == 0 {
        av_log(None, AV_LOG_ERROR, "Error downloading the surface\n");
        restore_frame(ctx, tmp_frame);
        return AVERROR_UNKNOWN;
    }

    loop {
        err = mfx.video_core_sync_operation(session_download, sync, 1000);
        if err == MFX_WRN_IN_EXECUTION {
            continue;
        } else {
            break;
        }
    }
    if err < 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Error synchronizing the operation: {}\n", err),
        );
        restore_frame(ctx, tmp_frame);
        return AVERROR_UNKNOWN;
    }

    if realigned != 0 {
        tmp_frame.width = dst.width;
        tmp_frame.height = dst.height;
        ret = av_frame_copy(dst, &tmp_frame);
        tmp_frame.width = ffalign(dst.linesize[0] as i64, 16) as i32;
        tmp_frame.height = ffalign(dst.height as i64, 16) as i32;
        if ret < 0 {
            restore_frame(ctx, tmp_frame);
            return ret;
        }
    }

    restore_frame(ctx, tmp_frame);
    0
}

/// `static int qsv_transfer_data_to(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub fn qsv_transfer_data_to(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    let (mfx, mut tmp_frame) = {
        let f = frames_priv_mut(ctx);
        (
            f.mfx.clone(),
            std::mem::take(&mut f.realigned_upload_frame),
        )
    };

    let mut ret = qsv_internal_session_check_init(ctx, true);
    if ret < 0 {
        restore_upload_frame(ctx, tmp_frame);
        return ret;
    }
    // C reads s->session_upload *after* qsv_internal_session_check_init
    // (which creates the session on first use).
    let session_upload = frames_priv(ctx).session_upload;

    let mut realigned = 0;
    let mut tmp_info = MfxFrameInfo::default();
    let mut crop_saved = false;
    if src.height & 15 != 0 || src.linesize[0] & 15 != 0 {
        realigned = 1;
        if tmp_frame.format != src.format
            || tmp_frame.width != ffalign(src.width as i64, 16) as i32
            || tmp_frame.height != ffalign(src.height as i64, 16) as i32
        {
            av_frame_unref(&mut tmp_frame);
            tmp_frame.format = src.format;
            tmp_frame.width = ffalign(src.width as i64, 16) as i32;
            tmp_frame.height = ffalign(src.height as i64, 16) as i32;
            ret = av_frame_get_buffer(&mut tmp_frame, 0);
            if ret < 0 {
                restore_upload_frame(ctx, tmp_frame);
                return ret;
            }
        }
        ret = av_frame_copy(&mut tmp_frame, src);
        if ret < 0 {
            av_frame_unref(&mut tmp_frame);
            restore_upload_frame(ctx, tmp_frame);
            return ret;
        }
        ret = qsv_fill_border(&mut tmp_frame, src);
        if ret < 0 {
            av_frame_unref(&mut tmp_frame);
            restore_upload_frame(ctx, tmp_frame);
            return ret;
        }

        let out_surface = match qsv_frame_surface_or_einval(dst) {
        Ok(v) => v,
        Err(e) => return e,
    };
        let mut out = out_surface.lock().expect("qsv mutex");
        tmp_info = out.info;
        let crop_w = std::cmp::min(out.info.width as i32, tmp_frame.width) as u16;
        let crop_h = std::cmp::min(out.info.height as i32, tmp_frame.height) as u16;
        out.info.crop_w = crop_w;
        out.info.crop_h = crop_h;
        crop_saved = true;
    }

    if session_upload == 0 {
        if frames_priv(ctx).child_frames_ref.is_some() {
            let src_frame = if realigned != 0 { &tmp_frame } else { src };
            ret = qsv_transfer_data_child(ctx, dst, src_frame);
            restore_upload_frame(ctx, tmp_frame);
            return ret;
        }
        av_log(None, AV_LOG_ERROR, "Surface upload not possible\n");
        restore_upload_frame(ctx, tmp_frame);
        return AVERROR_ENOSYS;
    }

    let out_surface = match qsv_frame_surface_or_einval(dst) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let mut in_surface = MfxFrameSurface1::default();
    {
        let out = out_surface.lock().expect("qsv mutex");
        in_surface.info = out.info;
    }
    let src_frame = if realigned != 0 { &tmp_frame } else { src };
    map_frame_to_surface(src_frame, &mut in_surface);

    let out_copy = out_surface.lock().expect("qsv mutex").clone();
    let mut sync = 0u64;
    let mut err;
    loop {
        err = mfx.video_vpp_run_frame_async(session_upload, &in_surface, &out_copy, &mut sync);
        if err == MFX_WRN_DEVICE_BUSY {
            av_usleep(1);
        } else {
            break;
        }
    }
    if err < 0 || sync == 0 {
        av_log(None, AV_LOG_ERROR, "Error uploading the surface\n");
        restore_upload_frame(ctx, tmp_frame);
        return AVERROR_UNKNOWN;
    }

    loop {
        err = mfx.video_core_sync_operation(session_upload, sync, 1000);
        if err == MFX_WRN_IN_EXECUTION {
            continue;
        } else {
            break;
        }
    }
    if err < 0 {
        av_log(None, AV_LOG_ERROR, "Error synchronizing the operation\n");
        restore_upload_frame(ctx, tmp_frame);
        return AVERROR_UNKNOWN;
    }

    if realigned != 0 && crop_saved {
        let mut out = out_surface.lock().expect("qsv mutex");
        out.info.crop_w = tmp_info.crop_w;
        out.info.crop_h = tmp_info.crop_h;
    }

    restore_upload_frame(ctx, tmp_frame);
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — derive_to
// ======================================================================

/// `static int qsv_dynamic_frames_derive_to(AVHWFramesContext *dst_ctx, AVHWFramesContext *src_ctx, int flags)`.
pub fn qsv_dynamic_frames_derive_to(
    dst_ctx: &mut AVHWFramesContext,
    src_ctx: &mut AVHWFramesContext,
    _flags: i32,
) -> i32 {
    let src_type = src_ctx
        .device_ctx
        .as_ref()
        .map(|d| d.type_)
        .unwrap_or(AV_HWDEVICE_TYPE_NONE);
    match src_type {
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => {
            frames_priv_mut(dst_ctx).p.frame_type = MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET;
        }
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => {
            let bind_flags = d3d11va_frames_priv(src_ctx).bind_flags;
            let f = frames_priv_mut(dst_ctx);
            if bind_flags & D3D11_BIND_RENDER_TARGET != 0 {
                f.p.frame_type |= MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET;
            } else {
                f.p.frame_type |= MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET;
            }
        }
        _ => return AVERROR_ENOSYS,
    }

    let mut mfx_surf1 = MfxFrameSurface1::default();
    let _ = qsv_init_surface(dst_ctx, &mut mfx_surf1);
    let f = frames_priv_mut(dst_ctx);
    f.frame_info = mfx_surf1.info;
    f.p.info = Some(mfx_surf1.info);
    f.p.nb_surfaces = 0;
    0
}

/// `static int qsv_fixed_frames_derive_to(AVHWFramesContext *dst_ctx, AVHWFramesContext *src_ctx, int flags)`.
pub fn qsv_fixed_frames_derive_to(
    dst_ctx: &mut AVHWFramesContext,
    src_ctx: &mut AVHWFramesContext,
    _flags: i32,
) -> i32 {
    let src_type = src_ctx
        .device_ctx
        .as_ref()
        .map(|d| d.type_)
        .unwrap_or(AV_HWDEVICE_TYPE_NONE);
    let src_initial_pool_size = src_ctx.initial_pool_size;
    let n = src_initial_pool_size.max(0) as usize;

    match src_type {
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => {
            let src_hwctx = vaapi_frames_priv(src_ctx);
            let nb_surfaces = src_hwctx.nb_surfaces;
            let ids = src_hwctx
                .surface_ids
                .as_ref()
                .map(|m| m.lock().expect("surface_ids lock").clone())
                .unwrap_or_default();
            let handle_pairs_internal: HandlePairArray =
                Arc::new(Mutex::new(vec![MfxHDLPair::default(); n]));
            let surfaces_internal: SurfaceArray =
                Arc::new(Mutex::new(vec![MfxFrameSurface1::default(); n]));
            {
                let mut pairs = handle_pairs_internal.lock().expect("pairs lock");
                let mut surfaces = surfaces_internal.lock().expect("surfaces lock");
                for i in 0..nb_surfaces.max(0) as usize {
                    let ret = qsv_init_surface(dst_ctx, &mut surfaces[i]);
                    if ret < 0 {
                        return ret;
                    }
                    let id = ids.get(i).copied().unwrap_or(0);
                    pairs[i].first = MfxHDL::VaSurfaceId(Arc::new(Mutex::new(id)));
                    pairs[i].second = MfxMemId::Infinite;
                    surfaces[i].data.mem_id =
                        MfxMemId::Pair(Arc::new(Mutex::new(pairs[i].clone())));
                }
            }
            let f = frames_priv_mut(dst_ctx);
            f.handle_pairs_internal = Some(handle_pairs_internal);
            f.surfaces_internal = Some(surfaces_internal.clone());
            f.p.surfaces = Some(surfaces_internal);
            f.p.nb_surfaces = nb_surfaces;
            f.p.frame_type = MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET;
        }
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => {
            let src_hwctx = d3d11va_frames_priv(src_ctx);
            let nb_surfaces = src_ctx.initial_pool_size;
            let bind_flags = src_hwctx.bind_flags;
            let texture_infos = src_hwctx.texture_infos.clone().unwrap_or_default();
            let handle_pairs_internal: HandlePairArray =
                Arc::new(Mutex::new(vec![MfxHDLPair::default(); n]));
            let surfaces_internal: SurfaceArray =
                Arc::new(Mutex::new(vec![MfxFrameSurface1::default(); n]));
            {
                let mut pairs = handle_pairs_internal.lock().expect("pairs lock");
                let mut surfaces = surfaces_internal.lock().expect("surfaces lock");
                for i in 0..nb_surfaces.max(0) as usize {
                    let ret = qsv_init_surface(dst_ctx, &mut surfaces[i]);
                    if ret < 0 {
                        return ret;
                    }
                    let ti = texture_infos.get(i).copied().unwrap_or_default();
                    pairs[i].first = MfxHDL::D3D(ti.texture as u64);
                    if bind_flags & D3D11_BIND_RENDER_TARGET != 0 {
                        pairs[i].second = MfxMemId::Infinite;
                    } else {
                        pairs[i].second = MfxMemId::Raw(ti.index as u64);
                    }
                    surfaces[i].data.mem_id =
                        MfxMemId::Pair(Arc::new(Mutex::new(pairs[i].clone())));
                }
            }
            let f = frames_priv_mut(dst_ctx);
            f.handle_pairs_internal = Some(handle_pairs_internal);
            f.surfaces_internal = Some(surfaces_internal.clone());
            f.p.surfaces = Some(surfaces_internal);
            f.p.nb_surfaces = nb_surfaces;
            if bind_flags & D3D11_BIND_RENDER_TARGET != 0 {
                f.p.frame_type |= MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET;
            } else {
                f.p.frame_type |= MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET;
            }
        }
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => {
            let src_hwctx = dxva2_frames_priv(src_ctx);
            let nb_surfaces = src_hwctx.nb_surfaces;
            let surfaces_arr = src_hwctx.surfaces.clone().unwrap_or_default();
            let handle_pairs_internal: HandlePairArray =
                Arc::new(Mutex::new(vec![MfxHDLPair::default(); n]));
            let surfaces_internal: SurfaceArray =
                Arc::new(Mutex::new(vec![MfxFrameSurface1::default(); n]));
            {
                let mut pairs = handle_pairs_internal.lock().expect("pairs lock");
                let mut surfaces = surfaces_internal.lock().expect("surfaces lock");
                for i in 0..nb_surfaces.max(0) as usize {
                    let ret = qsv_init_surface(dst_ctx, &mut surfaces[i]);
                    if ret < 0 {
                        return ret;
                    }
                    let s = surfaces_arr.get(i).copied().unwrap_or(0);
                    pairs[i].first = MfxHDL::D3D(s as u64);
                    pairs[i].second = MfxMemId::Infinite;
                    surfaces[i].data.mem_id =
                        MfxMemId::Pair(Arc::new(Mutex::new(pairs[i].clone())));
                }
            }
            let f = frames_priv_mut(dst_ctx);
            f.handle_pairs_internal = Some(handle_pairs_internal);
            f.surfaces_internal = Some(surfaces_internal.clone());
            f.p.surfaces = Some(surfaces_internal);
            f.p.nb_surfaces = nb_surfaces;
            if src_hwctx.surface_type == DXVA2_VideoProcessorRenderTarget {
                f.p.frame_type = MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET;
            } else {
                f.p.frame_type = MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET;
            }
        }
        _ => return AVERROR_ENOSYS,
    }
    0
}

/// `static int qsv_frames_derive_to(AVHWFramesContext *dst_ctx, AVHWFramesContext *src_ctx, int flags)`.
pub fn qsv_frames_derive_to(
    dst_ctx: &mut AVHWFramesContext,
    src_ctx: &mut AVHWFramesContext,
    flags: i32,
) -> i32 {
    if src_ctx.initial_pool_size < 0 {
        av_log(None, AV_LOG_ERROR, "Invalid src frame pool. \n");
        return AVERROR_EINVAL;
    } else if src_ctx.initial_pool_size == 0 {
        qsv_dynamic_frames_derive_to(dst_ctx, src_ctx, flags)
    } else {
        qsv_fixed_frames_derive_to(dst_ctx, src_ctx, flags)
    }
}

// ======================================================================
// libavutil/hwcontext_qsv.c — map_to
// ======================================================================

/// `static int qsv_fixed_pool_map_to(AVHWFramesContext *dst_ctx, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn qsv_fixed_pool_map_to(
    dst_ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    _flags: i32,
) -> i32 {
    let f = frames_priv(dst_ctx);
    let nb_surfaces = f.p.nb_surfaces;
    let surfaces = f.p.surfaces.clone();
    let surfaces = surfaces.expect("surfaces");
    let surfaces = surfaces.lock().expect("surfaces lock");
    let mut index: i32 = -1;
    let mut i = 0;
    while i < nb_surfaces && index < 0 {
        match src.format {
            AV_PIX_FMT_VAAPI if CONFIG_VAAPI => {
                let MfxMemId::Pair(pair) = &surfaces[i as usize].data.mem_id else {
                    i += 1;
                    continue;
                };
                let pair = pair.lock().expect("qsv mutex");
                if let MfxHDL::VaSurfaceId(cell) = &pair.first {
                    if *cell.lock().expect("va surface id") == src.data_offset[3] as VASurfaceID {
                        index = i;
                    }
                }
            }
            AV_PIX_FMT_D3D11 if CONFIG_D3D11VA => {
                let MfxMemId::Pair(pair) = &surfaces[i as usize].data.mem_id else {
                    i += 1;
                    continue;
                };
                let pair = pair.lock().expect("qsv mutex");
                let first_ok = match &pair.first {
                    MfxHDL::D3D(t) => *t as usize == src.data_offset[0],
                    _ => false,
                };
                let second_ok = match &pair.second {
                    MfxMemId::Raw(v) => *v as usize == src.data_offset[1],
                    MfxMemId::Infinite => src.data_offset[1] == 0,
                    _ => false,
                };
                if first_ok && second_ok {
                    index = i;
                }
            }
            AV_PIX_FMT_DXVA2_VLD if CONFIG_DXVA2 => {
                let MfxMemId::Pair(pair) = &surfaces[i as usize].data.mem_id else {
                    i += 1;
                    continue;
                };
                let pair = pair.lock().expect("qsv mutex");
                if let MfxHDL::D3D(t) = &pair.first {
                    if *t as usize == src.data_offset[3] {
                        index = i;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    if index < 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            "Trying to map from a surface which is not in the mapped frames context.\n",
        );
        return AVERROR_EINVAL;
    }

    // err = ff_hwframe_map_create(dst->hw_frames_ctx, dst, src, NULL, NULL);
    let dst_hw_frames_ctx = match dst.hw_frames_ctx.clone() {
        Some(b) => b,
        None => return AVERROR_EINVAL,
    };
    let ret = ff_hwframe_map_create_buffer(&dst_hw_frames_ctx, dst, src, None, None);
    if ret != 0 {
        return ret;
    }

    dst.width = src.width;
    dst.height = src.height;
    // C: dst->data[3] = (uint8_t*)&hwctx->surfaces[index];
    let surface = surfaces[index as usize].clone();
    let surface_rc = Arc::new(Mutex::new(surface));
    if let Some(m) = dst.opaque.0.as_ref() {
        if let Some(m) = m.downcast_ref::<HWMapDescriptor>() {
            let _ = m;
        }
    }
    // Store the surface in the map descriptor's private data (the C pointer
    // aliasing is modeled with an Rc; see QsvMapPriv).
    dst.opaque = AVOpaque::new(HWMapDescriptor {
        source: src.clone(),
        hw_frames_ctx: None,
        unmap: None,
        priv_: Some(Box::new(QsvMapPriv { surface: surface_rc })),
    });
    0
}

/// `static void qsv_dynamic_pool_unmap(AVHWFramesContext *ctx, HWMapDescriptor *hwmap)`.
pub fn qsv_dynamic_pool_unmap(_ctx: &mut AVHWFramesContext, _hwmap: &mut HWMapDescriptor) {
    // C frees the internal surface + handle pair (VAAPI also frees the
    // surface-id cell).  The port owns them in the descriptor's private
    // data; dropping the descriptor frees them (deviation 3).
}

/// `static int qsv_dynamic_pool_map_to(AVHWFramesContext *dst_ctx, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn qsv_dynamic_pool_map_to(
    dst_ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    _flags: i32,
) -> i32 {
    let mut surface = MfxFrameSurface1::default();
    let ret = qsv_init_surface(dst_ctx, &mut surface);
    if ret < 0 {
        return ret;
    }

    let mut handle_pair = MfxHDLPair::default();
    match src.format {
        AV_PIX_FMT_VAAPI if CONFIG_VAAPI => {
            let surface_id = src.data_offset[3] as VASurfaceID;
            handle_pair.first = MfxHDL::VaSurfaceId(Arc::new(Mutex::new(surface_id)));
            handle_pair.second = MfxMemId::Infinite;
        }
        AV_PIX_FMT_D3D11 if CONFIG_D3D11VA => {
            // C: AVHWFramesContext *src_ctx = (AVHWFramesContext*)src->hw_frames_ctx->data;
            //    AVD3D11VAFramesContext *src_hwctx = src_ctx->hwctx;
            let bind_flags = src
                .hw_frames_ctx
                .as_ref()
                .and_then(frames_ctx_from_hw_frames_ctx)
                .and_then(|src_ctx| {
                    src_ctx
                        .hwctx
                        .as_ref()
                        .and_then(|h| h.downcast_ref::<AVD3D11VAFramesContext>())
                        .map(|h| h.bind_flags)
                })
                .unwrap_or(0);
            handle_pair.first = MfxHDL::D3D(src.data_offset[0] as u64);
            if bind_flags & D3D11_BIND_RENDER_TARGET != 0 {
                handle_pair.second = MfxMemId::Infinite;
            } else {
                handle_pair.second = MfxMemId::Raw(src.data_offset[1] as u64);
            }
        }
        _ => return AVERROR_ENOSYS,
    }

    surface.data.mem_id = MfxMemId::Pair(Arc::new(Mutex::new(handle_pair)));
    let surface_rc = Arc::new(Mutex::new(surface));

    // ret = ff_hwframe_map_create(dst->hw_frames_ctx, dst, src, qsv_dynamic_pool_unmap, surfaces_internal);
    let dst_hw_frames_ctx = match dst.hw_frames_ctx.clone() {
        Some(b) => b,
        None => return AVERROR_EINVAL,
    };
    let ret = ff_hwframe_map_create_buffer(
        &dst_hw_frames_ctx,
        dst,
        src,
        Some(qsv_dynamic_pool_unmap),
        Some(Box::new(QsvMapPriv {
            surface: surface_rc,
        }) as Box<dyn Any + Send + Sync>),
    );
    if ret != 0 {
        return ret;
    }

    dst.width = src.width;
    dst.height = src.height;
    0
}

/// `static int qsv_map_to(AVHWFramesContext *dst_ctx, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn qsv_map_to(
    dst_ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    let nb_surfaces = frames_priv(dst_ctx).p.nb_surfaces;
    if nb_surfaces != 0 {
        qsv_fixed_pool_map_to(dst_ctx, dst, src, flags)
    } else {
        qsv_dynamic_pool_map_to(dst_ctx, dst, src, flags)
    }
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_frames_get_constraints
// ======================================================================

/// `static int qsv_frames_get_constraints(AVHWDeviceContext *ctx, const void *hwconfig, AVHWFramesConstraints *constraints)`.
pub fn qsv_frames_get_constraints(
    _ctx: &mut AVHWDeviceContext,
    _hwconfig: Option<&(dyn Any + Send + Sync)>,
    constraints: &mut AVHWFramesConstraints,
) -> i32 {
    let mut fmts: Vec<i32> = Vec::with_capacity(SUPPORTED_PIXEL_FORMATS.len() + 1);
    for entry in SUPPORTED_PIXEL_FORMATS.iter() {
        fmts.push(entry.pix_fmt);
    }
    fmts.push(AV_PIX_FMT_NONE);
    constraints.valid_sw_formats = Some(fmts);
    constraints.valid_hw_formats = Some(vec![AV_PIX_FMT_QSV, AV_PIX_FMT_NONE]);
    0
}

// ======================================================================
// libavutil/hwcontext_qsv.c — qsv_device_free
// ======================================================================

/// `static void qsv_device_free(AVHWDeviceContext *ctx)`.
pub fn qsv_device_free(ctx: &mut AVHWDeviceContext) {
    let d = device_priv_mut(ctx);
    if d.p.session != 0 {
        d.mfx.close(d.p.session);
    }
    if d.p.loader != 0 {
        d.mfx.unload(d.p.loader);
    }
    let device_priv_box = ctx.user_opaque.take();
    drop(device_priv_box);
    // av_buffer_unref(&priv->child_device_ctx) — the QSVDevicePriv is
    // dropped, releasing the child device reference.
}

// ======================================================================
// libavutil/hwcontext_qsv.c — choose_implementation
// ======================================================================

/// C `strtol(s, NULL, 0)` (base 0: `0x` hex, leading `0` octal, else
/// decimal; optional sign; leading whitespace skipped; overflow saturates
/// like the MSVC CRT).
fn c_strtol(s: &str) -> i64 {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut base = 10u32;
    if i + 1 < b.len() && b[i] == b'0' && (b[i + 1] == b'x' || b[i + 1] == b'X') {
        base = 16;
        i += 2;
    } else if i < b.len() && b[i] == b'0' {
        base = 8;
    }
    let mut val: i64 = 0;
    let mut any = false;
    while i < b.len() {
        let d = match b[i] {
            b'0'..=b'9' => (b[i] - b'0') as u32,
            b'a'..=b'f' => (b[i] - b'a' + 10) as u32,
            b'A'..=b'F' => (b[i] - b'A' + 10) as u32,
            _ => break,
        };
        if d >= base {
            break;
        }
        any = true;
        val = val.saturating_mul(base as i64).saturating_add(d as i64);
        i += 1;
    }
    if !any {
        return 0;
    }
    if neg {
        val.saturating_neg()
    } else {
        val
    }
}

/// `static mfxIMPL choose_implementation(const char *device, enum AVHWDeviceType child_device_type)`.
#[must_use]
pub fn choose_implementation(
    device: Option<&str>,
    child_device_type: AVHWDeviceType,
) -> MfxIMPL {
    let impl_map: [(&str, MfxIMPL); 8] = [
        ("auto", MFX_IMPL_AUTO),
        ("sw", MFX_IMPL_SOFTWARE),
        ("hw", MFX_IMPL_HARDWARE),
        ("auto_any", MFX_IMPL_AUTO_ANY),
        ("hw_any", MFX_IMPL_HARDWARE_ANY),
        ("hw2", MFX_IMPL_HARDWARE2),
        ("hw3", MFX_IMPL_HARDWARE3),
        ("hw4", MFX_IMPL_HARDWARE4),
    ];

    let mut impl_ = MFX_IMPL_AUTO_ANY;
    if let Some(device) = device {
        let mut found = false;
        for (name, value) in impl_map.iter() {
            if *name == device {
                impl_ = *value;
                found = true;
                break;
            }
        }
        if !found {
            impl_ = c_strtol(device) as MfxIMPL;
        }
    }

    if impl_ != MFX_IMPL_SOFTWARE {
        if child_device_type == AV_HWDEVICE_TYPE_D3D11VA {
            impl_ |= MFX_IMPL_VIA_D3D11;
        } else if child_device_type == AV_HWDEVICE_TYPE_DXVA2 {
            impl_ |= MFX_IMPL_VIA_D3D9;
        }
    }
    impl_
}

// ======================================================================
// libavutil/hwcontext_qsv.c — device derive / create
// ======================================================================

/// `static int qsv_device_derive_from_child(AVHWDeviceContext *ctx, mfxIMPL implementation, AVHWDeviceContext *child_device_ctx, int flags)`.
pub fn qsv_device_derive_from_child(
    ctx: &mut AVHWDeviceContext,
    implementation: MfxIMPL,
    child_device_ctx: &mut AVHWDeviceContext,
    _flags: i32,
) -> i32 {
    let ver = MfxVersion::new(3, 1);
    let handle;
    let handle_type;
    let ret;

    match child_device_ctx.type_ {
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => {
            let hwctx = vaapi_device_priv(child_device_ctx);
            handle_type = MFX_HANDLE_VA_DISPLAY;
            handle = MfxHDL::Device(hwctx.display as u64);
        }
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => {
            let hwctx = d3d11va_device_priv(child_device_ctx);
            handle_type = MFX_HANDLE_D3D11_DEVICE;
            handle = MfxHDL::Device(hwctx.device as u64);
        }
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => {
            let hwctx = dxva2_device_priv(child_device_ctx);
            handle_type = MFX_HANDLE_D3D9_DEVICE_MANAGER;
            handle = MfxHDL::Device(hwctx.devmgr as u64);
        }
        _ => {
            ret = AVERROR_ENOSYS;
            return fail_derive(ctx, ret);
        }
    }

    let mfx = device_priv(ctx).mfx.clone();
    let mut loader = 0u64;
    let session = match qsv_create_mfx_session(
        None,
        handle.clone(),
        handle_type,
        implementation,
        &ver,
        mfx.as_ref(),
        &mut loader,
    ) {
        Ok(s) => s,
        Err(e) => {
            ret = e;
            return fail_derive(ctx, ret);
        }
    };

    let err = mfx.video_core_set_handle(session, handle_type, handle);
    if err != MFX_ERR_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Error setting child device handle: {}\n", err),
        );
        mfx.close(session);
        ret = AVERROR_UNKNOWN;
        return fail_derive(ctx, ret);
    }

    {
        let d = device_priv_mut(ctx);
        d.p.session = session;
        d.p.loader = loader;
    }
    0
}

/// The `fail:` tail of [`qsv_device_derive_from_child`].
fn fail_derive(ctx: &mut AVHWDeviceContext, ret: i32) -> i32 {
    let d = device_priv_mut(ctx);
    if d.p.session != 0 {
        d.mfx.close(d.p.session);
    }
    if d.p.loader != 0 {
        d.mfx.unload(d.p.loader);
    }
    d.p.session = 0;
    d.p.loader = 0;
    ret
}

/// `static int qsv_device_derive(AVHWDeviceContext *ctx, AVHWDeviceContext *child_device_ctx, AVDictionary *opts, int flags)`.
pub fn qsv_device_derive(
    ctx: &mut AVHWDeviceContext,
    child_device_ctx: &mut AVHWDeviceContext,
    _opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    ctx.user_opaque = Some(Box::new(QSVDevicePriv::default()));
    ctx.free = Some(qsv_device_free);
    let impl_ = choose_implementation(Some("hw_any"), child_device_ctx.type_);
    qsv_device_derive_from_child(ctx, impl_, child_device_ctx, flags)
}

/// `static int qsv_device_create(AVHWDeviceContext *ctx, const char *device, AVDictionary *opts, int flags)`.
pub fn qsv_device_create(
    ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    ctx.user_opaque = Some(Box::new(QSVDevicePriv::default()));
    ctx.free = Some(qsv_device_free);

    let mut child_device_type = AV_HWDEVICE_TYPE_NONE;
    let mut user_specified = false;
    if let Some(e) = av_dict_get(opts, "child_device_type", None, 0) {
        user_specified = true;
        let value = e.value.clone().unwrap_or_default();
        child_device_type = av_hwdevice_find_type_by_name(&value);
        if child_device_type == AV_HWDEVICE_TYPE_NONE {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Unknown child device type \"{}\".\n", value),
            );
            return AVERROR_EINVAL;
        }
    } else if QSV_ONEVPL {
        if CONFIG_D3D11VA {
            av_log(
                None,
                AV_LOG_VERBOSE,
                "Defaulting child_device_type to AV_HWDEVICE_TYPE_D3D11VA for oneVPL.Please explicitly set child device type via \"-init_hw_device\" option if needed.\n",
            );
            child_device_type = AV_HWDEVICE_TYPE_D3D11VA;
        } else if CONFIG_DXVA2 {
            child_device_type = AV_HWDEVICE_TYPE_DXVA2;
        }
    } else if CONFIG_DXVA2 {
        av_log(
            None,
            AV_LOG_WARNING,
            "WARNING: defaulting child_device_type to AV_HWDEVICE_TYPE_DXVA2 for compatibility with old commandlines. This behaviour will be removed in the future. Please explicitly set device type via \"-init_hw_device\" option.\n",
        );
        child_device_type = AV_HWDEVICE_TYPE_DXVA2;
    } else if CONFIG_D3D11VA {
        child_device_type = AV_HWDEVICE_TYPE_D3D11VA;
    } else if CONFIG_VAAPI {
        child_device_type = AV_HWDEVICE_TYPE_VAAPI;
    } else {
        av_log(None, AV_LOG_ERROR, "No supported child device type is enabled\n");
        return AVERROR_ENOSYS;
    }

    if CONFIG_VAAPI && cfg!(windows) {
        // AV_HWDEVICE_TYPE_VAAPI on Windows/Libva-win32 not supported
        if child_device_type == AV_HWDEVICE_TYPE_VAAPI {
            av_log(
                None,
                AV_LOG_ERROR,
                "VAAPI child device type not supported for oneVPL on Windows\n",
            );
            return AVERROR_EINVAL;
        }
    }

    let mut child_device_opts: Option<AVDictionary> = None;
    match child_device_type {
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => {
            // libmfx depends on the iHD driver behaviour; pick it by default.
            let _ = av_dict_set(&mut child_device_opts, Some("vendor_id"), Some("0x8086"), 0);
            let _ = av_dict_set(&mut child_device_opts, Some("driver"), Some("iHD"), 0);
        }
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => {
            let _ = av_dict_set(&mut child_device_opts, Some("vendor_id"), Some("0x8086"), 0);
        }
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => {
            if QSV_ONEVPL {
                av_log(
                    None,
                    AV_LOG_VERBOSE,
                    "d3d11va is not available or child device type is set to dxva2 explicitly for oneVPL.\n",
                );
            }
        }
        _ => {
            av_log(None, AV_LOG_ERROR, "No supported child device type is enabled\n");
            return AVERROR_ENOSYS;
        }
    }

    let child_device_name = av_dict_get(opts, "child_device", None, 0)
        .and_then(|e| e.value.clone());
    let mut child_device_ctx = None;
    let ret = av_hwdevice_ctx_create(
        &mut child_device_ctx,
        child_device_type,
        child_device_name.as_deref(),
        child_device_opts.as_ref(),
        0,
    );
    if ret < 0 {
        return ret;
    }
    let mut child_device_ctx = child_device_ctx.expect("created above");

    let impl_ = choose_implementation(device, child_device_type);
    let ret = qsv_device_derive_from_child(ctx, impl_, &mut child_device_ctx, 0);
    if ret < 0 {
        return ret;
    }
    // Store the child device reference in the QSVDevicePriv.
    if let Some(priv_) = ctx.user_opaque.as_mut() {
        if let Some(p) = priv_.downcast_mut::<QSVDevicePriv>() {
            p.child_device_ctx = Some(Arc::new(child_device_ctx));
        }
    }
    let _ = user_specified;
    0
}

/// `av_hwdevice_find_type_by_name()` (hwcontext.c) — the crate's canonical
/// port lives in `crate::hwcontext`; this local copy keeps the module
/// self-contained (hwcontext.c is not ported, see deviation 10).
fn av_hwdevice_find_type_by_name(name: &str) -> AVHWDeviceType {
    match name {
        "vdpau" => AVHWDeviceType::Vdpau,
        "cuda" => AVHWDeviceType::Cuda,
        "vaapi" => AVHWDeviceType::Vaapi,
        "dxva2" => AVHWDeviceType::Dxva2,
        "qsv" => AVHWDeviceType::Qsv,
        "videotoolbox" => AVHWDeviceType::Videotoolbox,
        "d3d11va" => AVHWDeviceType::D3d11va,
        "drm" => AVHWDeviceType::Drm,
        "opencl" => AVHWDeviceType::Opencl,
        "mediacodec" => AVHWDeviceType::Mediacodec,
        "vulkan" => AVHWDeviceType::Vulkan,
        "d3d12va" => AVHWDeviceType::D3d12va,
        "amf" => AVHWDeviceType::Amf,
        "ohcodec" => AVHWDeviceType::Ohcodec,
        _ => AV_HWDEVICE_TYPE_NONE,
    }
}

/// The one line of `av_hwframe_ctx_init` tail needed to adopt
/// `pool_internal` as the public `pool`.
pub fn qsv_frames_ctx_adopt_pool(ctx: &mut AVHWFramesContext) {
    if ctx.pool.is_none() {
        ctx.pool = ctx.pool_internal.clone();
    }
}

// ======================================================================
// Local hwdevice/hwframe layer (hwcontext.c is not ported; see deviation 10)
// ======================================================================

/// Frames-context registry for `AVFrame.hw_frames_ctx` recovery (the crate's
/// `hw_frames_ctx` is an opaque `Arc<Vec<u8>>`; the id is stored in its
/// bytes).  `Weak` so the registry does not keep contexts alive.
static FRAMES_REGISTRY: std::sync::LazyLock<Mutex<HashMap<u64, std::sync::Weak<AVHWFramesContext>>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

#[cfg(test)]
fn register_frames_ctx(ctx: &Arc<AVHWFramesContext>) {
    FRAMES_REGISTRY
        .lock()
        .expect("frames registry")
        .insert(ctx.id, Arc::downgrade(ctx));
}

fn frames_ctx_by_id(id: u64) -> Option<Arc<AVHWFramesContext>> {
    FRAMES_REGISTRY
        .lock()
        .expect("frames registry")
        .get(&id)
        .and_then(std::sync::Weak::upgrade)
}

fn hw_frames_ctx_id(buf: &AVBuffer) -> Option<u64> {
    let b = buf.as_slice();
    if b.len() < 8 {
        return None;
    }
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[..8]);
    Some(u64::from_le_bytes(a))
}

/// The frames context referenced by an `AVFrame.hw_frames_ctx` buffer.
#[must_use]
pub fn frames_ctx_from_hw_frames_ctx(buf: &AVBuffer) -> Option<Arc<AVHWFramesContext>> {
    let id = hw_frames_ctx_id(buf)?;
    frames_ctx_by_id(id)
}

/// `AVBufferRef *av_hwdevice_ctx_alloc(enum AVHWDeviceType type)` — the
/// self-contained shell (returns the plain context; the caller shares it
/// with `Arc`).
pub fn av_hwdevice_ctx_alloc(type_: AVHWDeviceType) -> Option<AVHWDeviceContext> {
    let mut ctx = AVHWDeviceContext::new(type_);
    ctx.hwctx = match type_ {
        AVHWDeviceType::Qsv => Some(Box::new(QSVDeviceContext::default())),
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => Some(Box::new(AVVAAPIDeviceContext::default())),
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => {
            Some(Box::new(AVD3D11VADeviceContext::default()))
        }
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => Some(Box::new(AVDXVA2DeviceContext::default())),
        _ => return None,
    };
    Some(ctx)
}

/// `int av_hwdevice_ctx_init(AVBufferRef *ref)`.
pub fn av_hwdevice_ctx_init(ctx: &mut AVHWDeviceContext) -> i32 {
    match ctx.type_ {
        AVHWDeviceType::Qsv => qsv_device_init(ctx),
        _ => 0,
    }
}

/// `int av_hwdevice_ctx_create(AVBufferRef **device_ctx, enum AVHWDeviceType type, const char *device, AVDictionary *opts, int flags)`.
pub fn av_hwdevice_ctx_create(
    pdevice_ref: &mut Option<AVHWDeviceContext>,
    type_: AVHWDeviceType,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    let mut ctx = match av_hwdevice_ctx_alloc(type_) {
        Some(c) => c,
        None => {
            *pdevice_ref = None;
            return AVERROR_ENOMEM;
        }
    };
    let ret = match type_ {
        AVHWDeviceType::Qsv => qsv_device_create(&mut ctx, device, opts, flags),
        _ => 0,
    };
    if ret < 0 {
        *pdevice_ref = None;
        return ret;
    }
    let ret = av_hwdevice_ctx_init(&mut ctx);
    if ret < 0 {
        *pdevice_ref = None;
        return ret;
    }
    *pdevice_ref = Some(ctx);
    0
}

/// `AVBufferRef *av_hwframe_ctx_alloc(AVBufferRef *device_ctx)`.
pub fn av_hwframe_ctx_alloc(device: &Arc<AVHWDeviceContext>) -> Option<AVHWFramesContext> {
    let mut ctx = AVHWFramesContext::default();
    ctx.device_ref = Some(device.clone());
    ctx.device_ctx = Some(device.clone());
    ctx.id = next_frames_id();
    ctx.hwctx = match device.type_ {
        AVHWDeviceType::Qsv => Some(Box::new(QSVFramesContext::new())),
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => Some(Box::new(AVVAAPIFramesContext::default())),
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => {
            Some(Box::new(AVD3D11VAFramesContext::default()))
        }
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => Some(Box::new(AVDXVA2FramesContext::default())),
        _ => return None,
    };
    Some(ctx)
}

/// `int av_hwframe_ctx_init(AVBufferRef *ref)`.
pub fn av_hwframe_ctx_init(ctx: &mut AVHWFramesContext) -> i32 {
    let device = ctx.device_ctx.clone().expect("device_ctx must be set");
    let ret = match device.type_ {
        AVHWDeviceType::Qsv => qsv_frames_init(ctx),
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => vaapi_frames_init(ctx),
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => d3d11va_frames_init(ctx),
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => dxva2_frames_init(ctx),
        _ => AVERROR_ENOSYS,
    };
    if ret < 0 {
        return ret;
    }
    if ctx.pool_internal.is_some() && ctx.pool.is_none() {
        ctx.pool = ctx.pool_internal.clone();
    }
    0
}

/// `int av_hwframe_get_buffer(AVBufferRef *hwframe_ctx, AVFrame *frame, int flags)`.
pub fn av_hwframe_get_buffer(
    hwframe_ctx: &Arc<AVHWFramesContext>,
    frame: &mut AVFrame,
    _flags: i32,
) -> i32 {
    let device = match hwframe_ctx.device_ctx.clone() {
        Some(d) => d,
        None => return AVERROR_EINVAL,
    };
    let ret = match device.type_ {
        AVHWDeviceType::Vaapi if CONFIG_VAAPI => vaapi_get_buffer(hwframe_ctx, frame),
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => d3d11va_get_buffer(hwframe_ctx, frame),
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => dxva2_get_buffer(hwframe_ctx, frame),
        _ => AVERROR_ENOSYS,
    };
    if ret < 0 {
        return ret;
    }
    frame.hw_frames_ctx = Some(AVBuffer::from_bytes(&hwframe_ctx.id.to_le_bytes()));
    0
}

/// `int av_hwframe_transfer_data(AVFrame *dst, const AVFrame *src, int flags)`.
///
/// The C function recovers the frames context from `src->hw_frames_ctx`;
/// the port uses the explicit-context variants internally and this public
/// entry for API completeness (deviation 10).
pub fn av_hwframe_transfer_data(dst: &mut AVFrame, src: &AVFrame, _flags: i32) -> i32 {
    if let Some(src_ctx) = src
        .hw_frames_ctx
        .as_ref()
        .and_then(frames_ctx_from_hw_frames_ctx)
    {
        if src.hw_frames_ctx.is_some() && dst.hw_frames_ctx.is_none() {
            return child_transfer_data_from(&src_ctx, dst, src);
        }
    }
    if let Some(dst_ctx) = dst
        .hw_frames_ctx
        .as_ref()
        .and_then(frames_ctx_from_hw_frames_ctx)
    {
        return child_transfer_data_to(&dst_ctx, dst, src);
    }
    AVERROR_ENOSYS
}

/// `int av_hwframe_transfer_get_formats(AVBufferRef *hwframe_ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats, int flags)`.
pub fn av_hwframe_transfer_get_formats(
    hwframe_ctx: &Arc<AVHWFramesContext>,
    dir: AVHWFrameTransferDirection,
    formats: &mut Option<Vec<i32>>,
    _flags: i32,
) -> i32 {
    match hwframe_ctx
        .device_ctx
        .as_ref()
        .map(|d| d.type_)
        .unwrap_or(AV_HWDEVICE_TYPE_NONE)
    {
        AVHWDeviceType::Qsv => qsv_transfer_get_formats(
            &mut {
                // The QSV frames context is not mutably reachable through
                // the Arc; the format list only reads sw_format.
                let mut c = AVHWFramesContext::default();
                c.sw_format = hwframe_ctx.sw_format;
                c
            },
            dir,
            formats,
        ),
        _ => AVERROR_ENOSYS,
    }
}

/// `int av_hwframe_map(AVFrame *dst, const AVFrame *src, int flags)`.
pub fn av_hwframe_map(dst: &mut AVFrame, src: &AVFrame, flags: i32) -> i32 {
    // The C function dispatches map_from on the source frames context (or
    // map_to on the destination).  The destination QSV frames context is not
    // mutably reachable through the crate's opaque hw_frames_ctx, so only the
    // source-side dispatch is implemented (deviation 10).
    if let Some(src_ctx) = src
        .hw_frames_ctx
        .as_ref()
        .and_then(frames_ctx_from_hw_frames_ctx)
    {
        if src_ctx.format == src.format {
            return child_map_from(&src_ctx, dst, src, flags);
        }
    }
    let _ = dst;
    AVERROR_ENOSYS
}

/// The frames-context reference buffer (the C `hwframe_ref` `AVBufferRef`).
fn frames_ctx_buffer(ctx: &Arc<AVHWFramesContext>) -> AVBuffer {
    AVBuffer::from_bytes(&ctx.id.to_le_bytes())
}

/// `int ff_hwframe_map_create(AVBufferRef *hwframe_ref, AVFrame *dst, const AVFrame *src, void (*unmap)(...), void *priv)`.
///
/// The descriptor rides in `dst.opaque` (the crate's `AVBuffer` has no drop
/// callback; deviation 3).
pub fn ff_hwframe_map_create(
    hw_frames_ctx: &AVBuffer,
    dst: &mut AVFrame,
    src: &AVFrame,
    unmap: Option<HwMapUnmapFn>,
    priv_: Option<Box<dyn Any + Send + Sync>>,
) -> i32 {
    let mut hwmap = HWMapDescriptor {
        source: av_frame_alloc(),
        hw_frames_ctx: None,
        unmap,
        priv_,
    };
    let ret = av_frame_ref(&mut hwmap.source, src);
    if ret < 0 {
        return ret;
    }
    hwmap.hw_frames_ctx = Some(hw_frames_ctx.clone());
    // C: dst->buf[0] = av_buffer_create((uint8_t*)hwmap, sizeof(*hwmap),
    //   &ff_hwframe_unmap, ctx, 0);  The descriptor rides in dst.opaque;
    // buf[0] is a placeholder so the mapped frame has a buffer (C's
    // qsv_map_from reads src->buf[0]).
    dst.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 8]));
    dst.opaque = AVOpaque::new(hwmap);
    0
}

/// `ff_hwframe_map_create` taking the frames-context `AVBufferRef` (the C
/// `hwframe_ref` is the `dst->hw_frames_ctx` buffer).
pub fn ff_hwframe_map_create_buffer(
    hw_frames_ctx: &AVBuffer,
    dst: &mut AVFrame,
    src: &AVFrame,
    unmap: Option<HwMapUnmapFn>,
    priv_: Option<Box<dyn Any + Send + Sync>>,
) -> i32 {
    ff_hwframe_map_create(hw_frames_ctx, dst, src, unmap, priv_)
}

// ----------------------------------------------------------------------
// Child device frames contexts (simulated surfaces; deviation 10)
// ----------------------------------------------------------------------

/// Next dummy child-surface token.
static NEXT_CHILD_SURFACE: AtomicUsize = AtomicUsize::new(0x1000);

fn next_child_surface() -> usize {
    NEXT_CHILD_SURFACE.fetch_add(1, Ordering::Relaxed)
}

/// `static int vaapi_frames_init(AVHWFramesContext *ctx)` (simulated).
fn vaapi_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    let n = ctx.initial_pool_size;
    let surface_ids = if n > 0 {
        Some(Arc::new(Mutex::new(
            (0..n as usize)
                .map(|i| 0x100 + i as VASurfaceID)
                .collect::<Vec<_>>(),
        )))
    } else {
        None
    };
    ctx.hwctx = Some(Box::new(AVVAAPIFramesContext {
        surface_ids,
        nb_surfaces: n,
    }));
    0
}

/// `static int d3d11va_frames_init(AVHWFramesContext *ctx)` (simulated).
fn d3d11va_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    let n = ctx.initial_pool_size;
    let (bind_flags, misc_flags) = ctx
        .hwctx
        .as_ref()
        .and_then(|h| h.downcast_ref::<AVD3D11VAFramesContext>())
        .map(|h| (h.bind_flags, h.misc_flags))
        .unwrap_or((0, 0));
    let texture_infos = if n > 0 {
        Some(
            (0..n as usize)
                .map(|i| AVD3D11FrameDescriptor {
                    texture: 0x200 + i,
                    index: 0,
                })
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };
    ctx.hwctx = Some(Box::new(AVD3D11VAFramesContext {
        texture: 0,
        bind_flags,
        misc_flags,
        texture_infos,
    }));
    0
}

/// `static int dxva2_frames_init(AVHWFramesContext *ctx)` (simulated).
fn dxva2_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    let n = ctx.initial_pool_size;
    let surface_type = ctx
        .hwctx
        .as_ref()
        .and_then(|h| h.downcast_ref::<AVDXVA2FramesContext>())
        .map(|h| h.surface_type)
        .unwrap_or(0);
    let surfaces = if n > 0 {
        Some((0..n as usize).map(|i| 0x300 + i).collect::<Vec<_>>())
    } else {
        None
    };
    ctx.hwctx = Some(Box::new(AVDXVA2FramesContext {
        surface_type,
        surfaces,
        nb_surfaces: n,
        decoder_to_release: 0,
    }));
    0
}

/// `static int vaapi_get_buffer(AVHWFramesContext *ctx, AVFrame *frame)` (simulated).
fn vaapi_get_buffer(ctx: &Arc<AVHWFramesContext>, frame: &mut AVFrame) -> i32 {
    let id = next_child_surface() as VASurfaceID;
    frame.buf[0] = Some(AVBuffer::from_bytes(&id.to_le_bytes()));
    frame.data_offset[3] = id as usize;
    frame.format = AV_PIX_FMT_VAAPI;
    frame.width = ctx.width;
    frame.height = ctx.height;
    0
}

/// `static int d3d11va_get_buffer(AVHWFramesContext *ctx, AVFrame *frame)` (simulated).
fn d3d11va_get_buffer(ctx: &Arc<AVHWFramesContext>, frame: &mut AVFrame) -> i32 {
    let t = next_child_surface();
    frame.buf[0] = Some(AVBuffer::from_bytes(&(t as u64).to_le_bytes()));
    frame.buf[1] = Some(AVBuffer::from_bytes(&0u64.to_le_bytes()));
    frame.data_offset[0] = t;
    frame.data_offset[1] = 0;
    frame.format = AV_PIX_FMT_D3D11;
    frame.width = ctx.width;
    frame.height = ctx.height;
    0
}

/// `static int dxva2_get_buffer(AVHWFramesContext *ctx, AVFrame *frame)` (simulated).
fn dxva2_get_buffer(ctx: &Arc<AVHWFramesContext>, frame: &mut AVFrame) -> i32 {
    let s = next_child_surface();
    frame.buf[0] = Some(AVBuffer::from_bytes(&(s as u64).to_le_bytes()));
    frame.data_offset[3] = s;
    frame.format = AV_PIX_FMT_DXVA2_VLD;
    frame.width = ctx.width;
    frame.height = ctx.height;
    0
}

/// The child frames context's `map_from` (simulated: the child surfaces are
/// dummy tokens with no pixel data; the mapping is a field setup).
fn child_map_from(
    child_frames_ref: &Arc<AVHWFramesContext>,
    dst: &mut AVFrame,
    src: &AVFrame,
    _flags: i32,
) -> i32 {
    dst.format = child_frames_ref.format;
    dst.width = src.width;
    dst.height = src.height;
    dst.hw_frames_ctx = Some(AVBuffer::from_bytes(&child_frames_ref.id.to_le_bytes()));
    0
}

/// The child frames context's `transfer_data_from` (simulated).
fn child_transfer_data_from(
    child_frames_ref: &Arc<AVHWFramesContext>,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    // No real GPU: the child surface carries no pixel data.  Validate the
    // shapes and report success (the C path would copy pixels).
    if dst.width != src.width || dst.height != src.height {
        return AVERROR_EINVAL;
    }
    let _ = child_frames_ref;
    0
}

/// The child frames context's `transfer_data_to` (simulated).
fn child_transfer_data_to(
    child_frames_ref: &Arc<AVHWFramesContext>,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    if dst.width != src.width || dst.height != src.height {
        return AVERROR_EINVAL;
    }
    let _ = child_frames_ref;
    0
}

// ======================================================================
// const HWContextType ff_hwcontext_type_qsv
// ======================================================================

/// `const HWContextType ff_hwcontext_type_qsv` (hwcontext_qsv.c).
///
/// Field-for-field the C designated initializer.
pub static FF_HWCONTEXT_TYPE_QSV: HWContextType = HWContextType {
    type_: AV_HWDEVICE_TYPE_QSV,
    name: "QSV",
    pix_fmts: &[AV_PIX_FMT_QSV, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<QSVDeviceContext>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: core::mem::size_of::<QSVFramesContext>(),
    device_create: Some(qsv_device_create),
    device_derive: Some(qsv_device_derive),
    device_init: Some(qsv_device_init),
    device_uninit: None,
    frames_get_constraints: Some(qsv_frames_get_constraints),
    frames_init: Some(qsv_frames_init),
    frames_uninit: Some(qsv_frames_uninit),
    frames_get_buffer: Some(qsv_get_buffer),
    transfer_buffer_alloc: None,
    transfer_get_formats: Some(qsv_transfer_get_formats),
    transfer_data_to: Some(qsv_transfer_data_to),
    transfer_data_from: Some(qsv_transfer_data_from),
    map_to: Some(qsv_map_to),
    map_from: Some(qsv_map_from),
    frames_derive_to: Some(qsv_frames_derive_to),
    frames_derive_from: Some(qsv_frames_derive_from),
};

// PART6



// ======================================================================
// Unit tests (the functional oracle lives in
// tests/oracle_util_hwcontext_qsv.rs)
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::AVFrame;
    use crate::pixfmt::AV_PIX_FMT_GRAY8;

    fn qsv_device() -> AVHWDeviceContext {
        let mut ctx = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_QSV);
        ctx.hwctx = Some(Box::new(QSVDeviceContext::default()));
        ctx
    }

    /// A QSV device with an initialized D3D11VA session (so the non-opaque
    /// frame pools can create their child device context).
    fn qsv_device_hw() -> AVHWDeviceContext {
        let mut device = qsv_device();
        {
            let d = device_priv_mut(&mut device);
            let mfx = SimulatedMfxApi::new();
            let session = mfx
                .init(MFX_IMPL_HARDWARE | MFX_IMPL_VIA_D3D11, &MfxVersion::new(1, 25))
                .expect("session");
            d.mfx = Arc::new(mfx);
            d.p.session = session;
        }
        assert_eq!(qsv_device_init(&mut device), 0);
        device
    }

    fn qsv_frames(
        device: &Arc<AVHWDeviceContext>,
        sw_format: i32,
        w: i32,
        h: i32,
        pool: i32,
    ) -> AVHWFramesContext {
        let mut ctx = AVHWFramesContext::default();
        ctx.device_ref = Some(device.clone());
        ctx.device_ctx = Some(device.clone());
        ctx.id = next_frames_id();
        ctx.hwctx = Some(Box::new(QSVFramesContext::new()));
        ctx.sw_format = sw_format;
        ctx.format = AV_PIX_FMT_QSV;
        ctx.width = w;
        ctx.height = h;
        ctx.initial_pool_size = pool;
        ctx
    }

    #[test]
    fn version_macros() {
        assert!(qsv_version_at_least(1, 0));
        assert!(qsv_version_at_least(1, 31));
        assert!(qsv_version_at_least(2, 0));
        assert!(!qsv_version_at_least(3, 0));
        assert!(QSV_ONEVPL);
        assert!(!QSV_HAVE_OPAQUE);
        let v = MfxVersion::new(1, 25);
        assert!(qsv_runtime_version_at_least(&v, 1, 25));
        assert!(qsv_runtime_version_at_least(&v, 1, 0));
        assert!(!qsv_runtime_version_at_least(&v, 1, 26));
        assert!(!qsv_runtime_version_at_least(&v, 2, 0));
        assert_eq!(
            mfx_impl_via_mask(MFX_IMPL_HARDWARE | MFX_IMPL_VIA_D3D11),
            MFX_IMPL_VIA_D3D11
        );
        assert_eq!(mfx_impl_via_mask(MFX_IMPL_AUTO_ANY), 0);
    }

    #[test]
    fn mfx_version_union() {
        let v = MfxVersion::new(3, 1);
        assert_eq!(v.major(), 3);
        assert_eq!(v.minor(), 1);
        assert_eq!(v.version(), (3 << 16) | 1);
        let w = MfxVersion::from_version((3 << 16) | 1);
        assert_eq!(w, v);
        assert_eq!(MfxVersion::from_version(0x0002_0000), MfxVersion::new(2, 0));
    }

    #[test]
    fn fourcc_values() {
        assert_eq!(MFX_FOURCC_NV12, 0x3231_564E);
        assert_eq!(MFX_FOURCC_YUY2, 0x3259_5559);
        assert_eq!(MFX_FOURCC_RGB4, 0x3442_4752);
        assert_eq!(MFX_FOURCC_P8, 41);
        assert_eq!(MFX_FOURCC_P010, 0x3031_3050);
        assert_eq!(MFX_FOURCC_UYVY, 0x5956_5955);
        assert_eq!(MFX_FOURCC_Y210, 0x3031_3259);
        assert_eq!(MFX_FOURCC_AYUV, 0x5655_5941);
        assert_eq!(MFX_FOURCC_Y410, 0x3031_3459);
        assert_eq!(MFX_FOURCC_P016, 0x3631_3050);
        assert_eq!(MFX_FOURCC_Y216, 0x3631_3259);
        assert_eq!(MFX_FOURCC_Y416, 0x3631_3459);
        assert_eq!(mfx_makefourcc(b'N', b'V', b'1', b'2'), MFX_FOURCC_NV12);
    }

    #[test]
    fn supported_pixel_formats_table() {
        assert_eq!(SUPPORTED_PIXEL_FORMATS.len(), 12);
        let expected: [(i32, u32, u16); 12] = [
            (AV_PIX_FMT_NV12, MFX_FOURCC_NV12, 0),
            (AV_PIX_FMT_BGRA, MFX_FOURCC_RGB4, 0),
            (AV_PIX_FMT_P010LE, MFX_FOURCC_P010, 1),
            (AV_PIX_FMT_PAL8, MFX_FOURCC_P8, 0),
            (AV_PIX_FMT_YUYV422, MFX_FOURCC_YUY2, 0),
            (AV_PIX_FMT_UYVY422, MFX_FOURCC_UYVY, 0),
            (AV_PIX_FMT_Y210LE, MFX_FOURCC_Y210, 1),
            (AV_PIX_FMT_VUYX, MFX_FOURCC_AYUV, 0),
            (AV_PIX_FMT_XV30LE, MFX_FOURCC_Y410, 0),
            (AV_PIX_FMT_P012LE, MFX_FOURCC_P016, 1),
            (AV_PIX_FMT_Y212LE, MFX_FOURCC_Y216, 1),
            (AV_PIX_FMT_XV36LE, MFX_FOURCC_Y416, 1),
        ];
        for (entry, exp) in SUPPORTED_PIXEL_FORMATS.iter().zip(expected.iter()) {
            assert_eq!((entry.pix_fmt, entry.fourcc, entry.mfx_shift), *exp);
            assert_eq!(qsv_fourcc_from_pix_fmt(entry.pix_fmt), entry.fourcc);
            assert_eq!(qsv_shift_from_pix_fmt(entry.pix_fmt), entry.mfx_shift);
        }
        assert_eq!(qsv_fourcc_from_pix_fmt(AV_PIX_FMT_NONE), 0);
        assert_eq!(qsv_shift_from_pix_fmt(AV_PIX_FMT_NONE), 0);
        assert_eq!(qsv_fourcc_from_pix_fmt(AV_PIX_FMT_YUV420P), 0);
    }

    #[test]
    fn d3d11va_bind_flags() {
        assert_eq!(
            qsv_get_d3d11va_bind_flags(
                MFX_MEMTYPE_VIDEO_MEMORY_ENCODER_TARGET | MFX_MEMTYPE_INTERNAL_FRAME
            ),
            D3D11_BIND_DECODER | D3D11_BIND_VIDEO_ENCODER
        );
        assert_eq!(
            qsv_get_d3d11va_bind_flags(MFX_MEMTYPE_VIDEO_MEMORY_ENCODER_TARGET),
            D3D11_BIND_DECODER
        );
        assert_eq!(
            qsv_get_d3d11va_bind_flags(MFX_MEMTYPE_INTERNAL_FRAME),
            D3D11_BIND_DECODER
        );
        assert_eq!(qsv_get_d3d11va_bind_flags(0), D3D11_BIND_DECODER);
        assert_eq!(
            qsv_get_d3d11va_bind_flags(MFX_MEMTYPE_FROM_VPPOUT),
            D3D11_BIND_RENDER_TARGET
        );
        assert_eq!(
            qsv_get_d3d11va_bind_flags(MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET),
            D3D11_BIND_RENDER_TARGET
        );
        assert_eq!(
            qsv_get_d3d11va_bind_flags(
                MFX_MEMTYPE_VIDEO_MEMORY_ENCODER_TARGET
                    | MFX_MEMTYPE_INTERNAL_FRAME
                    | MFX_MEMTYPE_FROM_VPPOUT
            ),
            D3D11_BIND_RENDER_TARGET
        );
    }

    #[test]
    fn choose_implementation_map() {
        assert_eq!(
            choose_implementation(Some("auto"), AV_HWDEVICE_TYPE_NONE),
            MFX_IMPL_AUTO
        );
        assert_eq!(
            choose_implementation(Some("sw"), AV_HWDEVICE_TYPE_NONE),
            MFX_IMPL_SOFTWARE
        );
        assert_eq!(
            choose_implementation(Some("hw"), AV_HWDEVICE_TYPE_NONE),
            MFX_IMPL_HARDWARE
        );
        assert_eq!(
            choose_implementation(Some("auto_any"), AV_HWDEVICE_TYPE_NONE),
            MFX_IMPL_AUTO_ANY
        );
        assert_eq!(
            choose_implementation(Some("hw_any"), AV_HWDEVICE_TYPE_NONE),
            MFX_IMPL_HARDWARE_ANY
        );
        assert_eq!(
            choose_implementation(Some("hw2"), AV_HWDEVICE_TYPE_NONE),
            MFX_IMPL_HARDWARE2
        );
        assert_eq!(
            choose_implementation(Some("hw3"), AV_HWDEVICE_TYPE_NONE),
            MFX_IMPL_HARDWARE3
        );
        assert_eq!(
            choose_implementation(Some("hw4"), AV_HWDEVICE_TYPE_NONE),
            MFX_IMPL_HARDWARE4
        );
        assert_eq!(
            choose_implementation(None, AV_HWDEVICE_TYPE_NONE),
            MFX_IMPL_AUTO_ANY
        );
        // numeric strings (strtol base 0)
        assert_eq!(
            choose_implementation(Some("0x100"), AV_HWDEVICE_TYPE_NONE),
            0x100
        );
        assert_eq!(
            choose_implementation(Some("256"), AV_HWDEVICE_TYPE_NONE),
            256
        );
        assert_eq!(
            choose_implementation(Some("0x10"), AV_HWDEVICE_TYPE_NONE),
            0x10
        );
        // VIA flags ORed in for D3D child devices (but not for sw)
        assert_eq!(
            choose_implementation(Some("hw_any"), AV_HWDEVICE_TYPE_D3D11VA),
            MFX_IMPL_HARDWARE_ANY | MFX_IMPL_VIA_D3D11
        );
        assert_eq!(
            choose_implementation(Some("hw_any"), AV_HWDEVICE_TYPE_DXVA2),
            MFX_IMPL_HARDWARE_ANY | MFX_IMPL_VIA_D3D9
        );
        assert_eq!(
            choose_implementation(Some("sw"), AV_HWDEVICE_TYPE_D3D11VA),
            MFX_IMPL_SOFTWARE
        );
        assert_eq!(
            choose_implementation(Some("hw_any"), AV_HWDEVICE_TYPE_VAAPI),
            MFX_IMPL_HARDWARE_ANY
        );
    }

    #[test]
    fn c_strtol_semantics() {
        assert_eq!(c_strtol("123"), 123);
        assert_eq!(c_strtol("0x1f"), 31);
        assert_eq!(c_strtol("0x1F"), 31);
        assert_eq!(c_strtol("0777"), 511); // octal
        assert_eq!(c_strtol("-42"), -42);
        assert_eq!(c_strtol("+42"), 42);
        assert_eq!(c_strtol("  12"), 12);
        assert_eq!(c_strtol("12abc"), 12);
        assert_eq!(c_strtol("abc"), 0);
        assert_eq!(c_strtol(""), 0);
        assert_eq!(c_strtol("0x"), 0);
    }

    #[test]
    fn qsv_init_surface_all_formats() {
        let device = Arc::new(qsv_device());
        let cases: [(i32, u32, u16, u16, i32, i32); 12] = [
            (AV_PIX_FMT_NV12, MFX_FOURCC_NV12, 0, 8, 1, 1),
            (AV_PIX_FMT_BGRA, MFX_FOURCC_RGB4, 0, 8, 0, 0),
            (AV_PIX_FMT_P010LE, MFX_FOURCC_P010, 1, 10, 1, 1),
            (AV_PIX_FMT_PAL8, MFX_FOURCC_P8, 0, 8, 0, 0),
            (AV_PIX_FMT_YUYV422, MFX_FOURCC_YUY2, 0, 8, 1, 0),
            (AV_PIX_FMT_UYVY422, MFX_FOURCC_UYVY, 0, 8, 1, 0),
            (AV_PIX_FMT_Y210LE, MFX_FOURCC_Y210, 1, 10, 1, 0),
            (AV_PIX_FMT_VUYX, MFX_FOURCC_AYUV, 0, 8, 0, 0),
            (AV_PIX_FMT_XV30LE, MFX_FOURCC_Y410, 0, 10, 0, 0),
            (AV_PIX_FMT_P012LE, MFX_FOURCC_P016, 1, 12, 1, 1),
            (AV_PIX_FMT_Y212LE, MFX_FOURCC_Y216, 1, 12, 1, 0),
            (AV_PIX_FMT_XV36LE, MFX_FOURCC_Y416, 1, 12, 0, 0),
        ];
        for (fmt, fourcc, shift, depth, l2w, l2h) in cases {
            let mut ctx = qsv_frames(&device, fmt, 1920, 1080, 4);
            let mut surf = MfxFrameSurface1::default();
            let ret = qsv_init_surface(&ctx, &mut surf);
            assert_eq!(ret, 0, "format {fmt}");
            assert_eq!(surf.info.four_cc, fourcc, "format {fmt}");
            assert_eq!(surf.info.shift, shift, "format {fmt}");
            assert_eq!(surf.info.bit_depth_luma, depth, "format {fmt}");
            assert_eq!(surf.info.bit_depth_chroma, depth, "format {fmt}");
            let chroma = if l2w != 0 && l2h != 0 {
                MFX_CHROMAFORMAT_YUV420
            } else if l2w != 0 {
                MFX_CHROMAFORMAT_YUV422
            } else {
                MFX_CHROMAFORMAT_YUV444
            };
            assert_eq!(surf.info.chroma_format, chroma, "format {fmt}");
            assert_eq!(surf.info.width, 1920);
            assert_eq!(surf.info.crop_w, 1920);
            assert_eq!(surf.info.height, 1088); // FFALIGN(1080, 16)
            assert_eq!(surf.info.crop_h, 1080);
            assert_eq!(surf.info.frame_rate_ext_n, 25);
            assert_eq!(surf.info.frame_rate_ext_d, 1);
            assert_eq!(surf.info.pic_struct, MFX_PICSTRUCT_PROGRESSIVE);
        }
        // unsupported format -> EINVAL
        let mut ctx = qsv_frames(&device, AV_PIX_FMT_YUV420P, 16, 16, 4);
        let mut surf = MfxFrameSurface1::default();
        assert_eq!(qsv_init_surface(&ctx, &mut surf), AVERROR_EINVAL);
        // NONE format -> EINVAL (no descriptor)
        let mut ctx = qsv_frames(&device, AV_PIX_FMT_NONE, 16, 16, 4);
        assert_eq!(qsv_init_surface(&ctx, &mut surf), AVERROR_EINVAL);
    }

    #[test]
    fn qsv_fill_border_nv12() {
        // src 32x32 NV12, dst 64x64 NV12 (16-aligned copy)
        let mut src = AVFrame::new();
        src.format = AV_PIX_FMT_NV12;
        src.width = 32;
        src.height = 32;
        assert_eq!(av_frame_get_buffer(&mut src, 0), 0);
        let ls0 = src.linesize[0];
        let ls1 = src.linesize[1];
        for y in 0..32 {
            for x in 0..32 {
                src.plane_mut(0)[y * ls0 as usize + x] = (x + y) as u8;
            }
        }
        for y in 0..16 {
            for x in 0..32 {
                src.plane_mut(1)[y * ls1 as usize + x] = (x * 2 + y) as u8;
            }
        }
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_NV12;
        dst.width = 64;
        dst.height = 64;
        assert_eq!(av_frame_get_buffer(&mut dst, 0), 0);
        assert_eq!(av_frame_copy(&mut dst, &src), 0);
        assert_eq!(qsv_fill_border(&mut dst, &src), 0);
        // right padding of the luma plane repeats the last visible pixel
        for y in 0..32 {
            let last = src.plane(0)[y * src.linesize[0] as usize + 31];
            for x in 32..64 {
                assert_eq!(
                    dst.plane(0)[y * dst.linesize[0] as usize + x],
                    last,
                    "luma y={y} x={x}"
                );
            }
        }
        // bottom padding copies the last visible row
        for y in 32..64 {
            for x in 0..32 {
                assert_eq!(
                    dst.plane(0)[y * dst.linesize[0] as usize + x],
                    src.plane(0)[31 * src.linesize[0] as usize + x],
                    "luma bottom y={y} x={x}"
                );
            }
        }
        // chroma: 16 rows visible, 32 wide; right padding repeats
        for y in 0..16 {
            let last = src.plane(1)[y * src.linesize[1] as usize + 31];
            for x in 32..64 {
                assert_eq!(
                    dst.plane(1)[y * dst.linesize[1] as usize + x],
                    last,
                    "chroma y={y} x={x}"
                );
            }
        }
        for y in 16..32 {
            for x in 0..32 {
                assert_eq!(
                    dst.plane(1)[y * dst.linesize[1] as usize + x],
                    src.plane(1)[15 * src.linesize[1] as usize + x],
                    "chroma bottom y={y} x={x}"
                );
            }
        }
        // format mismatch -> EINVAL
        let mut bad = AVFrame::new();
        bad.format = AV_PIX_FMT_YUV420P;
        bad.width = 64;
        bad.height = 64;
        assert_eq!(av_frame_get_buffer(&mut bad, 0), 0);
        assert_eq!(qsv_fill_border(&mut bad, &src), AVERROR_EINVAL);
    }

    #[test]
    fn map_frame_to_surface_offsets() {
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_BGRA;
        frame.width = 16;
        frame.height = 16;
        assert_eq!(av_frame_get_buffer(&mut frame, 0), 0);
        frame.pts = 12345;
        let mut surf = MfxFrameSurface1::default();
        assert_eq!(map_frame_to_surface(&frame, &mut surf), 0);
        let base = frame.buf[0].as_ref().unwrap().data_ptr() as usize;
        assert_eq!(surf.data.v, base); // B
        assert_eq!(surf.data.uv, base + 1); // G
        assert_eq!(surf.data.y, base + 2); // R
        assert_eq!(surf.data.a, base + 3); // A
        assert_eq!(surf.data.pitch, frame.linesize[0] as u16);
        assert_eq!(surf.data.time_stamp, 12345);
        // unsupported format
        let mut f2 = AVFrame::new();
        f2.format = AV_PIX_FMT_GRAY8;
        f2.width = 16;
        f2.height = 16;
        assert_eq!(av_frame_get_buffer(&mut f2, 0), 0);
        assert_eq!(map_frame_to_surface(&f2, &mut surf), MFX_ERR_UNSUPPORTED);
    }

    #[test]
    fn frame_get_hdl_pair() {
        let pair = Arc::new(Mutex::new(MfxHDLPair {
            first: MfxHDL::D3D(0x1111),
            second: MfxMemId::Infinite,
        }));
        let mut hdl = MfxHDLPair::default();
        assert_eq!(frame_get_hdl(0, MfxMemId::Pair(pair), &mut hdl), MFX_ERR_NONE);
        assert_eq!(hdl.first, MfxHDL::D3D(0x1111));
        assert_eq!(hdl.second, MfxMemId::Null); // not copied when MFX_INFINITE
        let pair2 = Arc::new(Mutex::new(MfxHDLPair {
            first: MfxHDL::D3D(0x2222),
            second: MfxMemId::Raw(7),
        }));
        let mut hdl2 = MfxHDLPair::default();
        assert_eq!(frame_get_hdl(0, MfxMemId::Pair(pair2), &mut hdl2), MFX_ERR_NONE);
        assert_eq!(hdl2.first, MfxHDL::D3D(0x2222));
        assert_eq!(hdl2.second, MfxMemId::Raw(7));
        // non-pair mid -> UNSUPPORTED (safe degradation)
        let mut hdl3 = MfxHDLPair::default();
        assert_eq!(frame_get_hdl(0, MfxMemId::Infinite, &mut hdl3), MFX_ERR_UNSUPPORTED);
    }

    #[test]
    fn surface_base_handle() {
        let mut surf = MfxFrameSurface1::default();
        let pair = Arc::new(Mutex::new(MfxHDLPair {
            first: MfxHDL::D3D(0x3333),
            second: MfxMemId::Raw(9),
        }));
        surf.data.mem_id = MfxMemId::Pair(pair);
        let mut base = vec![MfxHDL::Null; 2];
        assert_eq!(
            ff_qsv_get_surface_base_handle(&surf, AV_HWDEVICE_TYPE_D3D11VA, &mut base),
            0
        );
        assert_eq!(base[0], MfxHDL::D3D(0x3333));
        assert_eq!(base[1], MfxHDL::D3D(9));
        let mut base1 = vec![MfxHDL::Null; 1];
        assert_eq!(
            ff_qsv_get_surface_base_handle(&surf, AV_HWDEVICE_TYPE_VAAPI, &mut base1),
            0
        );
        assert_eq!(
            ff_qsv_get_surface_base_handle(&surf, AV_HWDEVICE_TYPE_DXVA2, &mut base1),
            0
        );
        assert_eq!(
            ff_qsv_get_surface_base_handle(&surf, AVHWDeviceType::Cuda, &mut base1),
            AVERROR_EINVAL
        );
    }

    #[test]
    fn simulated_mfx_session_lifecycle() {
        let mfx = SimulatedMfxApi::new();
        let ver = MfxVersion::new(1, 25);
        let session = mfx
            .init(MFX_IMPL_HARDWARE | MFX_IMPL_VIA_D3D11, &ver)
            .unwrap();
        assert_ne!(session, 0);
        let mut impl_ = 0;
        assert_eq!(mfx.query_impl(session, &mut impl_), MFX_ERR_NONE);
        assert_eq!(impl_, MFX_IMPL_HARDWARE | MFX_IMPL_VIA_D3D11);
        let mut v = MfxVersion::default();
        assert_eq!(mfx.query_version(session, &mut v), MFX_ERR_NONE);
        assert_eq!(v, ver);
        // get_handle before set returns the runtime's default device handle
        // for the implementation's VIA (a real MFX session has one).
        let mut hdl = MfxHDL::Null;
        assert_eq!(
            mfx.video_core_get_handle(session, MFX_HANDLE_D3D11_DEVICE, &mut hdl),
            MFX_ERR_NONE
        );
        assert_eq!(hdl, MfxHDL::Device(0x1000 + MFX_HANDLE_D3D11_DEVICE as u64));
        // a non-matching handle type -> UNSUPPORTED
        assert_eq!(
            mfx.video_core_get_handle(session, MFX_HANDLE_VA_DISPLAY, &mut hdl),
            MFX_ERR_UNSUPPORTED
        );
        // set_handle then get_handle
        assert_eq!(
            mfx.video_core_set_handle(
                session,
                MFX_HANDLE_D3D11_DEVICE,
                MfxHDL::Device(0xABCD)
            ),
            MFX_ERR_NONE
        );
        assert_eq!(
            mfx.video_core_get_handle(session, MFX_HANDLE_D3D11_DEVICE, &mut hdl),
            MFX_ERR_NONE
        );
        assert_eq!(hdl, MfxHDL::Device(0xABCD));
        // VPP init + async request + sync
        let mut par = MfxVideoParam::default();
        par.io_pattern = MFX_IOPATTERN_IN_SYSTEM_MEMORY | MFX_IOPATTERN_OUT_VIDEO_MEMORY;
        par.async_depth = 1;
        assert_eq!(mfx.video_vpp_init(session, &par), MFX_ERR_NONE);
        let in_surf = MfxFrameSurface1::default();
        let out_surf = MfxFrameSurface1::default();
        let mut sync = 0;
        assert_eq!(
            mfx.video_vpp_run_frame_async(session, &in_surf, &out_surf, &mut sync),
            MFX_ERR_NONE
        );
        assert_ne!(sync, 0);
        assert!(mfx.vpp_last_request(session).is_some());
        assert_eq!(mfx.video_core_sync_operation(session, sync, 1000), MFX_ERR_NONE);
        // close
        mfx.close(session);
        let mut impl2 = 0;
        assert_eq!(mfx.query_impl(session, &mut impl2), MFX_ERR_INVALID_HANDLE);
    }

    #[test]
    fn simulated_mfx_loader() {
        let mfx = SimulatedMfxApi::new();
        let loader = mfx.load();
        assert_ne!(loader, 0);
        let cfg = mfx.create_config(loader);
        assert_ne!(cfg, 0);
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
        assert!(matches!(
            mfx.enum_implementations(loader, 1, MFX_IMPLCAPS_IMPLDESCSTRUCTURE),
            Err(MFX_ERR_NOT_FOUND)
        ));
        let session = mfx.create_session_from_loader(loader, 0).unwrap();
        assert_ne!(session, 0);
        mfx.disp_release_impl_description(loader);
        mfx.unload(loader);
        assert!(matches!(
            mfx.enum_implementations(loader, 0, MFX_IMPLCAPS_IMPLDESCSTRUCTURE),
            Err(MFX_ERR_INVALID_HANDLE)
        ));
    }

    #[test]
    fn device_init_and_constraints() {
        let mut device = qsv_device();
        {
            let d = device_priv_mut(&mut device);
            let mfx = SimulatedMfxApi::new();
            d.mfx = Arc::new(mfx);
            let session = d
                .mfx
                .init(
                    MFX_IMPL_HARDWARE | MFX_IMPL_VIA_D3D11,
                    &MfxVersion::new(1, 25),
                )
                .unwrap();
            d.p.session = session;
        }
        assert_eq!(qsv_device_init(&mut device), 0);
        {
            let d = device_priv(&device);
            assert_eq!(d.handle_type, MFX_HANDLE_D3D11_DEVICE);
            assert_eq!(d.child_device_type, AV_HWDEVICE_TYPE_D3D11VA);
            assert_eq!(d.child_pix_fmt, AV_PIX_FMT_D3D11);
            assert_eq!(d.impl_, MFX_IMPL_HARDWARE | MFX_IMPL_VIA_D3D11);
            assert_eq!(d.ver, MfxVersion::new(1, 25));
        }
        // constraints
        let mut constraints = AVHWFramesConstraints::default();
        assert_eq!(
            qsv_frames_get_constraints(&mut device, None, &mut constraints),
            0
        );
        let sw = constraints.valid_sw_formats.unwrap();
        assert_eq!(sw.len(), 13);
        assert_eq!(sw[12], AV_PIX_FMT_NONE);
        assert_eq!(sw[0], AV_PIX_FMT_NV12);
        let hw = constraints.valid_hw_formats.unwrap();
        assert_eq!(hw, vec![AV_PIX_FMT_QSV, AV_PIX_FMT_NONE]);
    }

    #[test]
    fn frames_init_fixed_pool_and_get_buffer() {
        let device = Arc::new(qsv_device_hw());
        let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 4);
        assert_eq!(qsv_frames_init(&mut ctx), 0);
        qsv_frames_ctx_adopt_pool(&mut ctx);
        {
            let f = frames_priv(&ctx);
            assert_eq!(f.p.nb_surfaces, 4);
            assert!(f.p.surfaces.is_some());
            assert!(f.mem_ids.is_some());
            assert_eq!(f.mem_ids.as_ref().unwrap().lock().unwrap().len(), 4);
        }
        // get 4 buffers
        let mut frames = Vec::new();
        for _ in 0..4 {
            let mut frame = AVFrame::new();
            assert_eq!(qsv_get_buffer(&mut ctx, &mut frame), 0);
            assert_eq!(frame.format, AV_PIX_FMT_QSV);
            assert_eq!(frame.width, 64);
            assert_eq!(frame.height, 64);
            assert!(frame.buf[0].is_some());
            assert!(qsv_frame_surface(&frame).is_some());
            frames.push(frame);
        }
        // 5th -> ENOMEM (pool exhausted)
        let mut frame5 = AVFrame::new();
        assert_eq!(qsv_get_buffer(&mut ctx, &mut frame5), AVERROR_ENOMEM);
        // transfer formats
        let mut formats = None;
        assert_eq!(
            qsv_transfer_get_formats(
                &mut ctx,
                AV_HWFRAME_TRANSFER_DIRECTION_FROM,
                &mut formats
            ),
            0
        );
        assert_eq!(formats, Some(vec![AV_PIX_FMT_NV12, AV_PIX_FMT_NONE]));
        // drop the frames -> the pool buffers are returned; a new get succeeds
        drop(frames);
        let mut frame6 = AVFrame::new();
        assert_eq!(qsv_get_buffer(&mut ctx, &mut frame6), 0);
        // uninit
        qsv_frames_uninit(&mut ctx);
    }

    #[test]
    fn frames_init_dynamic_pool() {
        let device = Arc::new(qsv_device_hw());
        // attach a child frames context so the dynamic pool can allocate
        let mut child = AVHWFramesContext::default();
        child.id = next_frames_id();
        child.device_ref = Some(device.clone());
        child.device_ctx = Some(device.clone());
        child.hwctx = Some(Box::new(AVVAAPIFramesContext::default()));
        child.format = AV_PIX_FMT_VAAPI;
        child.sw_format = AV_PIX_FMT_NV12;
        child.width = 64;
        child.height = 64;
        child.initial_pool_size = 0;
        let child = Arc::new(child);
        register_frames_ctx(&child);
        let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 0);
        {
            let f = frames_priv_mut(&mut ctx);
            f.child_frames_ref = Some(child);
        }
        assert_eq!(qsv_frames_init(&mut ctx), 0);
        qsv_frames_ctx_adopt_pool(&mut ctx);
        {
            let f = frames_priv(&ctx);
            assert_eq!(f.p.nb_surfaces, 0);
            assert!(f.p.surfaces.is_none());
        }
        let mut frame = AVFrame::new();
        assert_eq!(qsv_get_buffer(&mut ctx, &mut frame), 0);
        assert!(qsv_frame_surface(&frame).is_some());
        // transfer formats
        let mut formats = None;
        assert_eq!(
            qsv_transfer_get_formats(
                &mut ctx,
                AV_HWFRAME_TRANSFER_DIRECTION_TO,
                &mut formats
            ),
            0
        );
        assert_eq!(formats, Some(vec![AV_PIX_FMT_NV12, AV_PIX_FMT_NONE]));
    }

    #[test]
    fn internal_session_and_transfer() {
        let device = Arc::new(qsv_device_hw());
        let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 4);
        assert_eq!(qsv_frames_init(&mut ctx), 0);
        qsv_frames_ctx_adopt_pool(&mut ctx);
        // upload session init
        assert_eq!(qsv_internal_session_check_init(&mut ctx, true), 0);
        {
            let f = frames_priv(&ctx);
            assert_ne!(f.session_upload, 0);
            assert_eq!(f.session_upload_init.load(Ordering::SeqCst), 1);
        }
        // second call is a no-op (already initialized)
        assert_eq!(qsv_internal_session_check_init(&mut ctx, true), 0);
        // download session init
        assert_eq!(qsv_internal_session_check_init(&mut ctx, false), 0);
        {
            let f = frames_priv(&ctx);
            assert_ne!(f.session_download, 0);
        }
        // software frame -> upload
        let mut src = AVFrame::new();
        src.format = AV_PIX_FMT_NV12;
        src.width = 64;
        src.height = 64;
        assert_eq!(av_frame_get_buffer(&mut src, 0), 0);
        for i in 0..src.plane(0).len() {
            src.plane_mut(0)[i] = (i % 251) as u8;
        }
        let mut dst = AVFrame::new();
        assert_eq!(qsv_get_buffer(&mut ctx, &mut dst), 0);
        assert_eq!(qsv_transfer_data_to(&mut ctx, &mut dst, &src), 0);
        // the VPP request was recorded
        {
            let f = frames_priv(&ctx);
            let req = f
                .mfx
                .vpp_last_request(f.session_upload)
                .expect("vpp request");
            assert_eq!(req.in_surface.info.four_cc, MFX_FOURCC_NV12);
            assert_eq!(req.out_surface.info.four_cc, MFX_FOURCC_NV12);
        }
        // download back into a software frame
        let mut down = AVFrame::new();
        down.format = AV_PIX_FMT_NV12;
        down.width = 64;
        down.height = 64;
        assert_eq!(av_frame_get_buffer(&mut down, 0), 0);
        assert_eq!(qsv_transfer_data_from(&mut ctx, &mut down, &dst), 0);
        // realigned upload (odd dimensions)
        let mut src2 = AVFrame::new();
        src2.format = AV_PIX_FMT_NV12;
        src2.width = 63;
        src2.height = 63;
        assert_eq!(av_frame_get_buffer(&mut src2, 0), 0);
        let mut dst2 = AVFrame::new();
        assert_eq!(qsv_get_buffer(&mut ctx, &mut dst2), 0);
        assert_eq!(qsv_transfer_data_to(&mut ctx, &mut dst2, &src2), 0);
    }

    #[test]
    fn fixed_pool_map_to_and_from() {
        let device = Arc::new(qsv_device_hw());
        let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 2);
        assert_eq!(qsv_frames_init(&mut ctx), 0);
        qsv_frames_ctx_adopt_pool(&mut ctx);
        // qsv_init_surface doesn't set MemId; give the fixed-pool surfaces
        // VAAPI handle pairs so map_to can match them.
        {
            let f = frames_priv(&ctx);
            let surfaces = f.p.surfaces.as_ref().unwrap();
            let mut surfaces = surfaces.lock().unwrap();
            for (i, s) in surfaces.iter_mut().enumerate() {
                s.data.mem_id = MfxMemId::Pair(Arc::new(Mutex::new(MfxHDLPair {
                    first: MfxHDL::VaSurfaceId(Arc::new(Mutex::new(0x100 + i as VASurfaceID))),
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
        assert_eq!(qsv_map_to(&mut ctx, &mut dst, &src, 0), 0);
        assert_eq!(dst.width, 64);
        assert_eq!(dst.height, 64);
        assert!(qsv_frame_surface(&dst).is_some());
        // map_from back
        let mut back = AVFrame::new();
        assert_eq!(qsv_map_from(&mut ctx, &mut back, &dst, 0), 0);
        assert_eq!(back.width, 64);
        // unknown surface -> EINVAL
        let mut src2 = AVFrame::new();
        src2.format = AV_PIX_FMT_VAAPI;
        src2.width = 64;
        src2.height = 64;
        src2.buf[0] = Some(AVBuffer::from_bytes(&0x999u32.to_le_bytes()));
        src2.data_offset[3] = 0x999;
        let mut dst2 = AVFrame::new();
        dst2.hw_frames_ctx = Some(AVBuffer::new(8));
        assert_eq!(qsv_map_to(&mut ctx, &mut dst2, &src2, 0), AVERROR_EINVAL);
    }

    #[test]
    fn frames_derive_to_from() {
        let device = Arc::new(qsv_device_hw());
        // source: a VAAPI fixed pool (the derive dispatch reads the source
        // device type, so the source device must be VAAPI)
        let vaapi_device = Arc::new(AVHWDeviceContext {
            hwctx: Some(Box::new(AVVAAPIDeviceContext::default())),
            ..AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VAAPI)
        });
        let mut src = AVHWFramesContext::default();
        src.id = next_frames_id();
        src.device_ref = Some(vaapi_device.clone());
        src.device_ctx = Some(vaapi_device.clone());
        src.hwctx = Some(Box::new(AVVAAPIFramesContext {
            surface_ids: Some(Arc::new(Mutex::new(vec![0x200, 0x201]))),
            nb_surfaces: 2,
        }));
        src.format = AV_PIX_FMT_VAAPI;
        src.sw_format = AV_PIX_FMT_NV12;
        src.width = 64;
        src.height = 64;
        src.initial_pool_size = 2;
        // destination: a QSV context
        let mut dst = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 0);
        assert_eq!(qsv_frames_derive_to(&mut dst, &mut src, 0), 0);
        {
            let f = frames_priv(&dst);
            assert_eq!(f.p.nb_surfaces, 2);
            assert_eq!(
                f.p.frame_type,
                MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET
            );
            assert!(f.p.surfaces.is_some());
        }
        // derive_from (QSV -> VAAPI): the destination device must be VAAPI
        // (the derive dispatch reads the destination device type)
        let mut dst2 = AVHWFramesContext::default();
        dst2.id = next_frames_id();
        dst2.device_ref = Some(vaapi_device.clone());
        dst2.device_ctx = Some(vaapi_device.clone());
        dst2.hwctx = Some(Box::new(AVVAAPIFramesContext::default()));
        dst2.format = AV_PIX_FMT_VAAPI;
        dst2.sw_format = AV_PIX_FMT_NV12;
        dst2.width = 64;
        dst2.height = 64;
        let mut src2 = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 2);
        assert_eq!(qsv_frames_init(&mut src2), 0);
        assert_eq!(qsv_frames_derive_from(&mut dst2, &mut src2, 0), 0);
        {
            let h = vaapi_frames_priv(&dst2);
            assert_eq!(h.nb_surfaces, 2);
            assert_eq!(
                h.surface_ids.as_ref().unwrap().lock().unwrap().len(),
                2
            );
        }
        // invalid src pool size
        let mut src3 = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, -1);
        let mut dst3 = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 0);
        assert_eq!(qsv_frames_derive_to(&mut dst3, &mut src3, 0), AVERROR_EINVAL);
    }

    #[test]
    fn device_create_and_derive() {
        // derive from a D3D11VA child device
        let mut device = qsv_device();
        let mut child = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_D3D11VA);
        child.hwctx = Some(Box::new(AVD3D11VADeviceContext {
            device: 0x1234,
            ..Default::default()
        }));
        let impl_ = choose_implementation(Some("hw_any"), AV_HWDEVICE_TYPE_D3D11VA);
        assert_eq!(
            qsv_device_derive_from_child(&mut device, impl_, &mut child, 0),
            0
        );
        {
            let d = device_priv(&device);
            assert_ne!(d.p.session, 0);
            // qsv_device_derive_from_child sets the session handle via
            // MFXVideoCORE_SetHandle; handle_type is only filled by
            // qsv_device_init (which queries the session impl).
            assert_eq!(d.handle_type, 0);
        }
        // qsv_device_derive (the vtable entry)
        let mut device2 = qsv_device();
        let mut child2 = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_D3D11VA);
        child2.hwctx = Some(Box::new(AVD3D11VADeviceContext {
            device: 0x5678,
            ..Default::default()
        }));
        assert_eq!(qsv_device_derive(&mut device2, &mut child2, None, 0), 0);
        // unknown child device type -> ENOSYS
        let mut device3 = qsv_device();
        let mut child3 = AVHWDeviceContext::new(AVHWDeviceType::Cuda);
        child3.hwctx = Some(Box::new(()));
        assert_eq!(
            qsv_device_derive_from_child(&mut device3, MFX_IMPL_AUTO_ANY, &mut child3, 0),
            AVERROR_ENOSYS
        );
    }

    #[test]
    fn vtable() {
        assert_eq!(FF_HWCONTEXT_TYPE_QSV.type_, AV_HWDEVICE_TYPE_QSV);
        assert_eq!(FF_HWCONTEXT_TYPE_QSV.name, "QSV");
        assert_eq!(
            FF_HWCONTEXT_TYPE_QSV.pix_fmts,
            &[AV_PIX_FMT_QSV, AV_PIX_FMT_NONE]
        );
        assert!(FF_HWCONTEXT_TYPE_QSV.device_create.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.device_derive.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.device_init.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.frames_get_constraints.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.frames_init.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.frames_uninit.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.frames_get_buffer.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.transfer_get_formats.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.transfer_data_to.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.transfer_data_from.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.map_to.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.map_from.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.frames_derive_to.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.frames_derive_from.is_some());
        assert!(FF_HWCONTEXT_TYPE_QSV.device_uninit.is_none());
        assert!(FF_HWCONTEXT_TYPE_QSV.transfer_buffer_alloc.is_none());
    }
}
