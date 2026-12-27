//! `libavutil/hwcontext_d3d12va.c` (FFmpeg release/9.1) — clean-room Rust port.
//!
//! Every function is a literal port of its upstream C counterpart: the
//! supported-format table (`NV12`/`P010`/`P016` -> `nv12`/`p010le`/`p012le`),
//! the device/frames context lifecycle, the internal surface pool
//! (`d3d12va_pool_alloc` / `d3d12va_pool_alloc_texture_array` /
//! `free_texture`), the software <-> hardware transfer path (staging buffers,
//! `ID3D12GraphicsCommandList` barriers + `CopyTextureRegion`, fence/event
//! synchronization, `Map`/`Unmap`, `av_image_fill_pointers` +
//! `av_image_copy2`) and the device creation option handling (`debug`, `UAV`,
//! `RTV`, `SHARED`).
//!
//! # Safe-Rust model (the crate is `#![forbid(unsafe_code)]`)
//!
//! Upstream talks to Direct3D 12 through COM (`ID3D12Device`,
//! `ID3D12Resource`, `ID3D12CommandQueue`, `ID3D12Fence`,
//! `ID3D12GraphicsCommandList`, `IDXGIFactory2`, ...).  Safe Rust cannot make
//! those vtable calls, so the interfaces are modelled as traits and every COM
//! pointer becomes an `Option<Arc<dyn Trait>>`:
//!
//! | C | Rust |
//! |---|------|
//! | `ID3D12Device *device` | `Option<Arc<dyn ID3D12Device>>` |
//! | `AddRef` / `Release` | `Arc` clone / drop (the refcount *is* `Arc`'s) |
//! | `HRESULT` out-param + `FAILED(hr)` / `DX_CHECK` | `Result<T, HRESULT>` (`HRESULT = i32`) |
//! | `ID3D12Resource_Map` out `void **` | `Arc<Mutex<Vec<u8>>>` (shared, guarded) |
//! | `void *opaque` (pool) | `Box<dyn Any + Send + Sync>` |
//! | `dlopen` / `GetProcAddress` | [`FnTable`] of `Arc<dyn Fn>` installed by [`set_d3d12_functions`] |
//! | `AVD3D12VAFrame *` (pool data) | the frame struct lives in the buffer *opaque*; the buffer's `data` is a zeroed `size_of::<AVD3D12VAFrame>()` placeholder |
//! | `void (*lock)(void *)` / `void *lock_ctx` | `fn(Option<&dyn Any + Send + Sync>)` / `Option<Box<dyn Any + Send + Sync>>` |
//! | `HANDLE` (event / mutex) | [`D3D12Event`] / [`D3D12VALockCtx`] (CPU models) |
//!
//! The COM traits are the seam where `rustmpeg-ffi` (the crate allowed to use
//! `unsafe`) will wrap the real Direct3D 12 calls; [`software`] is a CPU-backed
//! reference implementation used by the tests.
//!
//! # Rust-only ownership decisions
//!
//! * **`AVHWFramesContext.hwctx` is `Arc<Mutex<D3D12VAFramesContext>>`.**  C
//!   shares the `D3D12VAFramesContext` between the frames functions and the
//!   internal pool allocator (the pool opaque is the `AVHWFramesContext *`
//!   itself, reached through `ctx->hwctx`).  `Arc<Mutex<..>>` is the sound
//!   equivalent; the C struct itself is preserved verbatim.
//! * **`AVHWFramesContext.id` / `AVHWDeviceContext.id`.**  C compares
//!   `frame->hw_frames_ctx->data != (uint8_t *)ctx` (pointer identity); the
//!   port compares a process-unique `u64` id stored in the frame's
//!   `hw_frames_ctx` buffer (little-endian, like the D3D11VA port).
//! * **`AVD3D12VAFrame`.**  C stores the frame descriptor as the pool buffer's
//!   `data` bytes and the texture pointer inside it.  The descriptor (which
//!   holds `Arc`s) lives in the buffer *opaque*; the buffer's `data` is a
//!   zeroed `size_of::<AVD3D12VAFrame>()` placeholder.  The frame keeps an
//!   [`AVD3D12VAFrameRef`] (descriptor clone + the pool `AVBufferRef`) in
//!   `AVFrame.opaque`: the `AVBufferRef` keeps the pool buffer alive so the
//!   pool cannot recycle it while the frame lives, exactly like C's
//!   `frame->buf[0]` ownership.
//! * **`AVHWFramesContext.pool_internal`** is the flattened
//!   `FFHWFramesContext.pool_internal` field; [`d3d12va_frames_ctx_wire_pool`]
//!   performs the generic `av_hwframe_ctx_init()` wiring
//!   (`if (pool_internal && !pool) pool = pool_internal`).
//! * **`D3D12VADevicePriv`** is flattened into `AVHWDeviceContext.hwctx`
//!   (the public `AVD3D12VADeviceContext` is the first C field, so the C
//!   `&priv->p` cast is the identity).  The `d3d12lib` / `dxgilib` `HANDLE`s
//!   are modelled by the process-global [`FnTable`] (C loads the DLLs once).
//!
//! # Documented deviations from C
//!
//! * **`av_log` context.**  C logs with `ctx` (the `AVHWDeviceContext` /
//!   `AVHWFramesContext`); the port calls `av_log(None, ..)` like the sibling
//!   `hwcontext_d3d11va` port (the classes are not wired into the log system).
//!   Message text, level and order are preserved.
//! * **`atoi`.**  The C `atoi(device)` is ported with the crate's
//!   `opt::c_strtol(s, 10)` cast to `i32` (C `int`), matching the sibling
//!   D3D11VA port.
//! * **`HWContextType` sizes** (`device_hwctx_size`, `frames_hwctx_size`) are
//!   `size_of` of the Rust structs, which differ from the C structs (they
//!   contain `Arc`/`Option` fields).  The generic dispatcher is not ported
//!   yet, so no ABI depends on them.
//! * **`CreateMutex` failure check.**  C compares the `CreateMutex` result
//!   against `INVALID_HANDLE_VALUE` (it actually returns `NULL` on failure, so
//!   the check is dead code).  The port's recursive mutex is infallible.
//! * **`device_uninit` sets `lock_ctx = INVALID_HANDLE_VALUE`** in C; the port
//!   uses `None` (there is no non-null sentinel handle).  C also leaves
//!   `unlock` set; the port does the same.
//! * **`av_image_fill_pointers` / `av_image_copy2` / `av_image_check_size`**
//!   are private helpers ported from `imgutils.c` / `imgutils.h` (the crate's
//!   `imgutils` module does not export them yet).  `av_image_fill_plane_sizes`
//!   reuses the crate's `imgutils` port (equivalent for every format this
//!   backend handles).
//! * **Texture-array subresource index.**  Upstream 9.1 hardcodes
//!   `SubresourceIndex = 0` / `1` in `d3d12va_transfer_data()` and never uses
//!   `AVD3D12VAFrame.subresource_index`, so texture arrays with
//!   `initial_pool_size > 1` only ever touch the first array slice (an
//!   upstream quirk).  The port reproduces this literally; the software model
//!   implements the documented `D3D12CalcSubresource` ordering
//!   (`mip + arraySlice*mipLevels + planeSlice*mipLevels*arraySize`).
//! * **`ID3D12Device_CheckFeatureSupport`** is typed to
//!   `D3D12_FEATURE_DATA_FORMAT_SUPPORT` (the only feature this file queries).
//!
//! # Limits
//!
//! * No real Direct3D 12 device is created: the dynamic loader
//!   (`d3d12va_load_functions`) is modelled by [`set_d3d12_functions`], the FFI
//!   seam.  Without an installed [`FnTable`], `d3d12va_device_create` takes the
//!   C "Failed to load D3D12 library or its functions" path.
//! * The software model executes command-list commands synchronously at
//!   recording time (the C code's GPU execution is instantaneous in the model);
//!   `ID3D12CommandQueue_ExecuteCommandLists` is therefore a no-op and the
//!   fence `Signal` completes immediately.  Resource barriers are tracked as
//!   no-ops (the model has a single memory space).
//! * The software frame copy honours the standard single-allocation video
//!   layout (`buf[0]` + `data_offset`, as produced by `av_frame_get_buffer`)
//!   and per-plane `buf[i]` layouts.  Negative linesizes are handled with
//!   signed stride arithmetic.
//! * `D3D12_RESOURCE_DESC` models the fields this file uses; the software
//!   texture layout is ROW_MAJOR with `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`
//!   (256-byte) row pitch (real D3D12 layouts are implementation-defined).
//! * `DXGI_ADAPTER_DESC` models the fields read here (`Description` is a Rust
//!   string, not `WCHAR[128]`).
//! * The software model supports the three pixel formats of
//!   `supported_formats[]` (`NV12`, `P010`, `P016`) plus buffer resources;
//!   other `DXGI_FORMAT`s are rejected with `E_INVALIDARG`.

// The `IID_*` / `DXGI_*` / `D3D12_*` constants mirror the C identifiers
// (which are not SCREAMING_CASE); keep the C names.
#![allow(non_upper_case_globals)]

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::buffer::{
    av_buffer_create, av_buffer_pool_buffer_get_opaque, av_buffer_pool_get, av_buffer_pool_init2,
    AVBufferPool, AVBufferRef,
};
use crate::error::averror;
use crate::frame::{AVBuffer as FrameBuffer, AVFrame, AVOpaque, AV_NUM_DATA_POINTERS};
use crate::log::{av_log, AV_LOG_ERROR, AV_LOG_INFO, AV_LOG_WARNING};
use crate::opt::{av_dict_get, c_strtol, AVDictionary, AVClass};
use crate::pixdesc_data::av_pix_fmt_desc_get;
use crate::pixfmt::{av_pix_fmt_name, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_P010LE};

// ======================================================================
// Error codes (POSIX errno via AVERROR(e) = -(e); error.h)
// ======================================================================

const EINVAL: i32 = averror(22);
const ENOMEM: i32 = averror(12);
/// `AVERROR_UNKNOWN` = `FFERRTAG('U','N','K','N')`.
const AVERROR_UNKNOWN: i32 = averror(0x534E554E_u32 as i32);

/// `HRESULT` (Win32, `i32`; `SUCCEEDED(hr) = hr >= 0`).
pub type HRESULT = i32;

/// `SUCCEEDED(hr)`.
#[inline]
pub const fn succeeded(hr: HRESULT) -> bool {
    hr >= 0
}

/// `FAILED(hr)`.
#[inline]
pub const fn failed(hr: HRESULT) -> bool {
    hr < 0
}

/// `S_OK`.
pub const S_OK: HRESULT = 0;
/// `E_FAIL` (`MAKE_HRESULT(SEVERITY_ERROR, FACILITY_ITF, 0)`).
pub const E_FAIL: HRESULT = 0x8000_4005u32 as i32;
/// `E_POINTER` (`MAKE_HRESULT(SEVERITY_ERROR, FACILITY_NULL, 5)`).
pub const E_POINTER: HRESULT = 0x8000_4003u32 as i32;
/// `E_OUTOFMEMORY` (`MAKE_HRESULT(SEVERITY_ERROR, FACILITY_WIN32, ERROR_NOT_ENOUGH_MEMORY)`).
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000Eu32 as i32;
/// `E_INVALIDARG` (`MAKE_HRESULT(SEVERITY_ERROR, FACILITY_WIN32, ERROR_INVALID_PARAMETER)`).
pub const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
/// `DXGI_ERROR_NOT_FOUND` (`MAKE_HRESULT(SEVERITY_ERROR, FACILITY_DXGI, 0x2)`,
/// dxgitype.h / winerror.h: `0x887A0002`).
pub const DXGI_ERROR_NOT_FOUND: HRESULT = 0x887A_0002u32 as i32;

// ======================================================================
// dxgiformat.h — DXGI_FORMAT (verified against Windows SDK 10.0.16299.0)
// ======================================================================

/// `DXGI_FORMAT` (dxgiformat.h), the subset this backend uses.
pub type DxgiFormat = u32;

pub const DXGI_FORMAT_UNKNOWN: DxgiFormat = 0;
pub const DXGI_FORMAT_R16G16_UNORM: DxgiFormat = 0x23;
pub const DXGI_FORMAT_R8G8_UNORM: DxgiFormat = 0x31;
pub const DXGI_FORMAT_R16_UNORM: DxgiFormat = 0x38;
pub const DXGI_FORMAT_R8_UNORM: DxgiFormat = 0x3D;
pub const DXGI_FORMAT_NV12: DxgiFormat = 0x67;
pub const DXGI_FORMAT_P010: DxgiFormat = 0x68;
pub const DXGI_FORMAT_P016: DxgiFormat = 0x69;

/// `DXGI_SAMPLE_DESC` (dxgitype.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DxgiSampleDesc {
    pub count: u32,
    pub quality: u32,
}

/// `DXGI_ADAPTER_DESC` (dxgitype.h), the fields this file reads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DxgiAdapterDesc {
    /// `WCHAR Description[128]` (UTF-16; modelled as a Rust string).
    pub description: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub sub_sys_id: u32,
    pub revision: u32,
    pub dedicated_video_memory: usize,
    pub dedicated_system_memory: usize,
    pub shared_system_memory: usize,
}

/// `DXGI_CREATE_FACTORY_DEBUG` (dxgi1_3.h, 0x1).
pub const DXGI_CREATE_FACTORY_DEBUG: u32 = 0x1;

// ======================================================================
// d3d12.h / d3dcommon.h — flags, enums, structs
// ======================================================================

/// `D3D12_HEAP_TYPE` (d3d12.h).
pub type D3D12HeapType = u32;
pub const D3D12_HEAP_TYPE_DEFAULT: D3D12HeapType = 1;
pub const D3D12_HEAP_TYPE_UPLOAD: D3D12HeapType = 2;
pub const D3D12_HEAP_TYPE_READBACK: D3D12HeapType = 3;
pub const D3D12_HEAP_TYPE_CUSTOM: D3D12HeapType = 4;

/// `D3D12_HEAP_FLAGS` (d3d12.h).
pub const D3D12_HEAP_FLAG_NONE: u32 = 0x0;
pub const D3D12_HEAP_FLAG_SHARED: u32 = 0x1;

/// `D3D12_RESOURCE_FLAGS` (d3d12.h).
pub const D3D12_RESOURCE_FLAG_NONE: u32 = 0x0;
pub const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
pub const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;

/// `D3D12_RESOURCE_DIMENSION` (d3d12.h).
pub type D3D12ResourceDimension = u32;
pub const D3D12_RESOURCE_DIMENSION_UNKNOWN: D3D12ResourceDimension = 0;
pub const D3D12_RESOURCE_DIMENSION_BUFFER: D3D12ResourceDimension = 1;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE1D: D3D12ResourceDimension = 2;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE2D: D3D12ResourceDimension = 3;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE3D: D3D12ResourceDimension = 4;

/// `D3D12_TEXTURE_LAYOUT` (d3d12.h).
pub type D3D12TextureLayout = u32;
pub const D3D12_TEXTURE_LAYOUT_UNKNOWN: D3D12TextureLayout = 0;
pub const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: D3D12TextureLayout = 1;

/// `D3D12_RESOURCE_STATES` (d3d12.h), the subset this backend uses.
pub type D3D12ResourceStates = u32;
pub const D3D12_RESOURCE_STATE_COMMON: D3D12ResourceStates = 0;
pub const D3D12_RESOURCE_STATE_COPY_DEST: D3D12ResourceStates = 0x400;
pub const D3D12_RESOURCE_STATE_COPY_SOURCE: D3D12ResourceStates = 0x800;
pub const D3D12_RESOURCE_STATE_GENERIC_READ: D3D12ResourceStates = 0xAC3;

/// `D3D12_RESOURCE_BARRIER_TYPE` (d3d12.h).
pub const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;
/// `D3D12_RESOURCE_BARRIER_FLAGS` (d3d12.h).
pub const D3D12_RESOURCE_BARRIER_FLAG_NONE: u32 = 0;
/// `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES` (d3d12.h, `0xffffffff`).
pub const D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES: u32 = 0xFFFF_FFFF;

/// `D3D12_TEXTURE_COPY_TYPE` (d3d12.h).
pub const D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX: u32 = 0;
pub const D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT: u32 = 1;

/// `D3D12_COMMAND_LIST_TYPE` (d3d12.h).
pub type D3D12CommandListType = u32;
pub const D3D12_COMMAND_LIST_TYPE_DIRECT: D3D12CommandListType = 0;
pub const D3D12_COMMAND_LIST_TYPE_BUNDLE: D3D12CommandListType = 1;
pub const D3D12_COMMAND_LIST_TYPE_COMPUTE: D3D12CommandListType = 2;
pub const D3D12_COMMAND_LIST_TYPE_COPY: D3D12CommandListType = 3;

/// `D3D12_COMMAND_QUEUE_FLAGS` (d3d12.h).
pub const D3D12_COMMAND_QUEUE_FLAG_NONE: u32 = 0;

/// `D3D12_FENCE_FLAGS` (d3d12.h).
pub const D3D12_FENCE_FLAG_NONE: u32 = 0;

/// `D3D12_FEATURE` (d3d12.h), the subset this backend queries.
pub const D3D12_FEATURE_D3D12_OPTIONS: u32 = 0;
pub const D3D12_FEATURE_FORMAT_SUPPORT: u32 = 3;

/// `D3D12_FORMAT_SUPPORT1_FLAGS` (d3d12.h, `0x20`).
pub const D3D12_FORMAT_SUPPORT1_TEXTURE2D: u32 = 0x20;

/// `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` (d3d12.h, 256).
pub const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: i32 = 256;

/// `D3D_FEATURE_LEVEL_12_0` (d3dcommon.h, `0xc000`).
pub const D3D_FEATURE_LEVEL_12_0: i32 = 0xC000;

/// `D3D12_HEAP_PROPERTIES` (d3d12.h), field order as in the C struct.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12HeapProperties {
    pub type_: D3D12HeapType,
    pub cpu_page_property: u32,
    pub memory_pool_preference: u32,
    pub creation_node_mask: u32,
    pub visible_node_mask: u32,
}

/// `D3D12_RESOURCE_DESC` (d3d12.h), field order as in the C struct
/// (`DepthOrArraySize` / `MipLevels` are `UINT16`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12ResourceDesc {
    pub dimension: D3D12ResourceDimension,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: DxgiFormat,
    pub sample_desc: DxgiSampleDesc,
    pub layout: D3D12TextureLayout,
    pub flags: u32,
}

/// `D3D12_SUBRESOURCE_FOOTPRINT` (d3d12.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12SubresourceFootprint {
    pub format: DxgiFormat,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` (d3d12.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12PlacedSubresourceFootprint {
    pub offset: u64,
    pub footprint: D3D12SubresourceFootprint,
}

/// `D3D12_TEXTURE_COPY_LOCATION` (d3d12.h).
///
/// The C union (`SubresourceIndex` / `PlacedFootprint`) is modelled by both
/// fields; only the one selected by `type_` is read (as in C).
#[derive(Clone, Default)]
pub struct D3D12TextureCopyLocation {
    pub p_resource: Option<Arc<dyn ID3D12Resource>>,
    pub type_: u32,
    pub subresource_index: u32,
    pub placed_footprint: D3D12PlacedSubresourceFootprint,
}

impl std::fmt::Debug for D3D12TextureCopyLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3D12TextureCopyLocation")
            .field("has_resource", &self.p_resource.is_some())
            .field("type_", &self.type_)
            .field("subresource_index", &self.subresource_index)
            .field("placed_footprint", &self.placed_footprint)
            .finish()
    }
}

/// `D3D12_RESOURCE_TRANSITION_BARRIER` (d3d12.h).
#[derive(Clone, Default)]
pub struct D3D12ResourceTransitionBarrier {
    pub p_resource: Option<Arc<dyn ID3D12Resource>>,
    pub subresource: u32,
    pub state_before: D3D12ResourceStates,
    pub state_after: D3D12ResourceStates,
}

impl std::fmt::Debug for D3D12ResourceTransitionBarrier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3D12ResourceTransitionBarrier")
            .field("has_resource", &self.p_resource.is_some())
            .field("subresource", &self.subresource)
            .field("state_before", &self.state_before)
            .field("state_after", &self.state_after)
            .finish()
    }
}

/// `D3D12_RESOURCE_BARRIER` (d3d12.h).
///
/// The C union (`Transition` / `Aliasing` / `UAV`) is modelled by the
/// `Transition` field only (the only variant this file uses).
#[derive(Clone, Debug, Default)]
pub struct D3D12ResourceBarrier {
    pub type_: u32,
    pub flags: u32,
    pub transition: D3D12ResourceTransitionBarrier,
}

/// `D3D12_COMMAND_QUEUE_DESC` (d3d12.h), field order as in the C struct
/// (`Flags` precedes `NodeMask`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12CommandQueueDesc {
    pub type_: D3D12CommandListType,
    pub priority: i32,
    pub flags: u32,
    pub node_mask: u32,
}

/// `D3D12_FEATURE_DATA_FORMAT_SUPPORT` (d3d12.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12FeatureDataFormatSupport {
    pub format: DxgiFormat,
    pub support1: u32,
    pub support2: u32,
}

/// `D3D12_BOX` (d3d12.h): the optional source box of `CopyTextureRegion`
/// (`NULL` = the whole source subresource).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

// ======================================================================
// GUID / IID (d3d12.h, d3d12video.h, d3d12sdklayers.h, dxgi1_2.h) — kept
// for the FFI seam; the trait model uses typed QueryInterface equivalents.
// ======================================================================

/// Win32 `GUID`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub const IID_ID3D12Device: Guid = Guid {
    data1: 0x1898_19F1,
    data2: 0x1DB6,
    data3: 0x4B57,
    data4: [0xBE, 0x54, 0x18, 0x21, 0x33, 0x9B, 0x85, 0xF7],
};
pub const IID_ID3D12Resource: Guid = Guid {
    data1: 0x6964_42BE,
    data2: 0xA72E,
    data3: 0x4059,
    data4: [0xBC, 0x79, 0x5B, 0x5C, 0x98, 0x04, 0x0F, 0xAD],
};
pub const IID_ID3D12Fence: Guid = Guid {
    data1: 0x0A75_3DCF,
    data2: 0xC4D8,
    data3: 0x4B91,
    data4: [0xAD, 0xF6, 0xBE, 0x5A, 0x60, 0xD9, 0x5A, 0x76],
};
pub const IID_ID3D12CommandAllocator: Guid = Guid {
    data1: 0x6102_DEE4,
    data2: 0xAF59,
    data3: 0x4B09,
    data4: [0xB9, 0x99, 0xB4, 0x4D, 0x73, 0xF0, 0x9B, 0x24],
};
pub const IID_ID3D12GraphicsCommandList: Guid = Guid {
    data1: 0x5B16_0D0F,
    data2: 0xAC1B,
    data3: 0x4185,
    data4: [0x8B, 0xA8, 0xB3, 0xAE, 0x42, 0xA5, 0xA4, 0x55],
};
pub const IID_ID3D12CommandQueue: Guid = Guid {
    data1: 0x0EC8_70A6,
    data2: 0x5D7E,
    data3: 0x4C22,
    data4: [0x8C, 0xFC, 0x5B, 0xAA, 0xE0, 0x76, 0x16, 0xED],
};
pub const IID_ID3D12VideoDevice: Guid = Guid {
    data1: 0x1F05_2807,
    data2: 0x0B46,
    data3: 0x4ACC,
    data4: [0x8A, 0x89, 0x36, 0x4F, 0x79, 0x37, 0x18, 0xA4],
};
pub const IID_ID3D12Debug: Guid = Guid {
    data1: 0x3444_88B7,
    data2: 0x6846,
    data3: 0x474B,
    data4: [0xB9, 0x89, 0xF0, 0x27, 0x44, 0x82, 0x45, 0xE0],
};
pub const IID_IDXGIFactory2: Guid = Guid {
    data1: 0x50C8_3A1C,
    data2: 0xE072,
    data3: 0x4C48,
    data4: [0x87, 0xB0, 0x36, 0x30, 0xFA, 0x36, 0xA6, 0xD0],
};
pub const IID_IDXGIAdapter2: Guid = Guid {
    data1: 0x0AA1_AE0A,
    data2: 0xFA0E,
    data3: 0x4B84,
    data4: [0x86, 0x44, 0xE0, 0x5F, 0xF8, 0xE5, 0xAC, 0xB5],
};

// ======================================================================
// COM interface model (the rustmpeg-ffi seam)
// ======================================================================

/// `ID3D12Resource` (the subset used by hwcontext_d3d12va.c).
pub trait ID3D12Resource: Send + Sync {
    /// `ID3D12Resource_Map(subresource, NULL, &data)`: the mapped region.
    fn map(&self, subresource: u32) -> Result<Arc<Mutex<Vec<u8>>>, HRESULT>;
    /// `ID3D12Resource_Unmap(subresource, NULL)`.
    fn unmap(&self, subresource: u32);
    /// Downcast seam (C: the COM pointer *is* the object; Rust needs `Any`
    /// to recover the concrete type, e.g. in the [`software`] model).
    fn as_any(&self) -> &dyn Any;
}

/// `ID3D12Fence` (the subset used by hwcontext_d3d12va.c).
pub trait ID3D12Fence: Send + Sync {
    /// `ID3D12Fence_GetCompletedValue`.
    fn get_completed_value(&self) -> u64;
    /// `ID3D12Fence_SetEventOnCompletion(value, event)`.
    fn set_event_on_completion(&self, value: u64, event: &Arc<D3D12Event>) -> Result<(), HRESULT>;
    /// Downcast seam (see [`ID3D12Resource::as_any`]).
    fn as_any(&self) -> &dyn Any;
}

/// `ID3D12CommandQueue` (the subset used by hwcontext_d3d12va.c).
pub trait ID3D12CommandQueue: Send + Sync {
    /// `ID3D12CommandQueue_Signal(fence, value)`.
    fn signal(&self, fence: &Arc<dyn ID3D12Fence>, value: u64) -> Result<(), HRESULT>;
    /// `ID3D12CommandQueue_Wait(fence, value)`.
    fn wait(&self, fence: &Arc<dyn ID3D12Fence>, value: u64) -> Result<(), HRESULT>;
    /// `ID3D12CommandQueue_ExecuteCommandLists(num, lists)`.
    fn execute_command_lists(&self, lists: &[Arc<dyn ID3D12CommandList>]);
}

/// `ID3D12CommandAllocator` (the subset used by hwcontext_d3d12va.c).
pub trait ID3D12CommandAllocator: Send + Sync {
    /// `ID3D12CommandAllocator_Reset`.
    fn reset(&self) -> Result<(), HRESULT>;
}

/// `ID3D12CommandList` (marker; the file only stores/releases the list).
pub trait ID3D12CommandList: Send + Sync {}

/// `ID3D12GraphicsCommandList` (the subset used by hwcontext_d3d12va.c).
pub trait ID3D12GraphicsCommandList: ID3D12CommandList + Send + Sync {
    /// `ID3D12GraphicsCommandList_Reset(allocator, initial_state)`.
    fn reset(
        &self,
        command_allocator: Option<&Arc<dyn ID3D12CommandAllocator>>,
        initial_state: Option<&Arc<dyn ID3D12Resource>>,
    ) -> Result<(), HRESULT>;
    /// `ID3D12GraphicsCommandList_Close`.
    fn close(&self) -> Result<(), HRESULT>;
    /// `ID3D12GraphicsCommandList_ResourceBarrier(num, barriers)`.
    fn resource_barrier(&self, barriers: &[D3D12ResourceBarrier]);
    /// `ID3D12GraphicsCommandList_CopyTextureRegion(dst, x, y, z, src, box)`.
    #[allow(clippy::too_many_arguments)]
    fn copy_texture_region(
        &self,
        dst: &D3D12TextureCopyLocation,
        dst_x: u32,
        dst_y: u32,
        dst_z: u32,
        src: &D3D12TextureCopyLocation,
        src_box: Option<&D3D12Box>,
    );
}

/// `ID3D12Device` (the subset used by hwcontext_d3d12va.c).
pub trait ID3D12Device: Send + Sync {
    /// `ID3D12Device_CreateCommittedResource(props, flags, desc, state, NULL, IID, &res)`.
    fn create_committed_resource(
        &self,
        heap_properties: &D3D12HeapProperties,
        heap_flags: u32,
        desc: &D3D12ResourceDesc,
        initial_state: D3D12ResourceStates,
    ) -> Result<Arc<dyn ID3D12Resource>, HRESULT>;
    /// `ID3D12Device_CreateFence(initial_value, flags, IID, &fence)`.
    fn create_fence(&self, initial_value: u64, flags: u32) -> Result<Arc<dyn ID3D12Fence>, HRESULT>;
    /// `ID3D12Device_CreateCommandQueue(desc, IID, &queue)`.
    fn create_command_queue(
        &self,
        desc: &D3D12CommandQueueDesc,
    ) -> Result<Arc<dyn ID3D12CommandQueue>, HRESULT>;
    /// `ID3D12Device_CreateCommandAllocator(type, IID, &allocator)`.
    fn create_command_allocator(
        &self,
        type_: D3D12CommandListType,
    ) -> Result<Arc<dyn ID3D12CommandAllocator>, HRESULT>;
    /// `ID3D12Device_CreateCommandList(node_mask, type, allocator, initial, IID, &list)`.
    fn create_command_list(
        &self,
        node_mask: u32,
        type_: D3D12CommandListType,
        command_allocator: Option<&Arc<dyn ID3D12CommandAllocator>>,
        initial_state: Option<&Arc<dyn ID3D12Resource>>,
    ) -> Result<Arc<dyn ID3D12GraphicsCommandList>, HRESULT>;
    /// `ID3D12Device_CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &data, sizeof)`.
    ///
    /// Typed to `D3D12_FEATURE_DATA_FORMAT_SUPPORT` (the only feature this
    /// file queries).
    fn check_feature_support(
        &self,
        feature: u32,
        data: &mut D3D12FeatureDataFormatSupport,
    ) -> Result<(), HRESULT>;
    /// `ID3D12Device_QueryInterface(IID_ID3D12VideoDevice)`.
    fn query_video_device(&self) -> Result<Arc<dyn ID3D12VideoDevice>, HRESULT>;
}

/// `ID3D12VideoDevice`: marker (the file only QI's, stores and releases it).
pub trait ID3D12VideoDevice: Send + Sync {}

/// `ID3D12Debug` (the subset used by hwcontext_d3d12va.c).
pub trait ID3D12Debug: Send + Sync {
    /// `ID3D12Debug_EnableDebugLayer`.
    fn enable_debug_layer(&self);
}

/// `IDXGIAdapter2` (the subset used by hwcontext_d3d12va.c).
pub trait IDXGIAdapter2: Send + Sync {
    /// `IDXGIAdapter2_GetDesc`.
    fn get_desc(&self) -> Result<DxgiAdapterDesc, HRESULT>;
}

/// `IDXGIFactory2` (the subset used by hwcontext_d3d12va.c).
pub trait IDXGIFactory2: Send + Sync {
    /// `IDXGIFactory2_EnumAdapters(index)`; `DXGI_ERROR_NOT_FOUND` when
    /// exhausted.
    fn enum_adapters(&self, index: u32) -> Result<Arc<dyn IDXGIAdapter2>, HRESULT>;
}

/// Win32 event handle model (`CreateEvent(NULL, FALSE, FALSE, NULL)`):
/// auto-reset, initially non-signaled.  `wait` models
/// `WaitForSingleObjectEx(event, INFINITE, FALSE)` (the software model's GPU
/// is synchronous, so the event is always signaled by the time the port
/// waits; the call is recorded for tests).
#[derive(Debug, Default)]
pub struct D3D12Event {
    signaled: AtomicBool,
    waited: AtomicBool,
}

impl D3D12Event {
    /// `CreateEvent(NULL, FALSE, FALSE, NULL)`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `SetEvent(event)`.
    pub fn set(&self) {
        self.signaled.store(true, Ordering::SeqCst);
    }

    /// `WaitForSingleObjectEx(event, INFINITE, FALSE)` (auto-reset).
    pub fn wait(&self) {
        self.waited.store(true, Ordering::SeqCst);
        self.signaled.store(false, Ordering::SeqCst);
    }

    /// `CloseHandle(event)` (the `Arc` drop is the close; kept for the C
    /// call sites).
    pub fn close(&self) {}

    /// Current signaled state (test inspection).
    #[must_use]
    pub fn is_signaled(&self) -> bool {
        self.signaled.load(Ordering::SeqCst)
    }

    /// Whether `wait` was called (test inspection).
    #[must_use]
    pub fn was_waited(&self) -> bool {
        self.waited.load(Ordering::SeqCst)
    }
}

// ======================================================================
// Pixel formats (pixfmt.h).  The crate's `pixfmt` module exports only a
// subset of the enum as named constants; the rest are defined here with
// their exact upstream integer values (release/9.1).  The native-endian
// aliases (AV_PIX_FMT_NE) resolve to the LE variant on this host.
// ======================================================================

/// `AV_PIX_FMT_D3D12` (227).
pub const AV_PIX_FMT_D3D12: i32 = 227;
/// `AV_PIX_FMT_P012` = `AV_PIX_FMT_P012LE` (209) on LE.
pub const AV_PIX_FMT_P012: i32 = 209;

/// `supported_formats[]` (hwcontext_d3d12va.c): `(DXGI_FORMAT, AV_PIX_FMT)`.
/// The 12-bit AV format reuses the 16-bit DXGI format (there is no 12-bit
/// DXGI format).
pub const SUPPORTED_FORMATS: &[(DxgiFormat, i32)] = &[
    (DXGI_FORMAT_NV12, AV_PIX_FMT_NV12),
    (DXGI_FORMAT_P010, AV_PIX_FMT_P010LE),
    (DXGI_FORMAT_P016, AV_PIX_FMT_P012),
];

// ======================================================================
// hwcontext.h / hwcontext_internal.h — context structs & vtable
// (self-contained, mirroring the C headers; see the module docs)
// ======================================================================

/// `enum AVHWDeviceType` (hwcontext.h), declaration order.
pub mod hwdevice_type {
    pub const NONE: i32 = 0;
    pub const VDPAU: i32 = 1;
    pub const CUDA: i32 = 2;
    pub const VAAPI: i32 = 3;
    pub const DXVA2: i32 = 4;
    pub const QSV: i32 = 5;
    pub const VIDEOTOOLBOX: i32 = 6;
    pub const D3D11VA: i32 = 7;
    pub const DRM: i32 = 8;
    pub const OPENCL: i32 = 9;
    pub const MEDIACODEC: i32 = 10;
    pub const VULKAN: i32 = 11;
    pub const D3D12VA: i32 = 12;
    pub const AMF: i32 = 13;
    pub const OHCODEC: i32 = 14;
}

/// `enum AVHWFrameTransferDirection` (hwcontext.h).
pub mod hwframe_transfer_direction {
    pub const FROM: i32 = 0;
    pub const TO: i32 = 1;
}

/// C `void (*lock)(void *lock_ctx)` / `void (*unlock)(void *lock_ctx)`.
///
/// The context is passed as a shared `&dyn Any` (the default implementation
/// uses interior mutability); a user callback that needs `&mut` must provide
/// its own interior mutability, exactly like C's `void *`.
pub type D3D12VADeviceLockFn = fn(Option<&(dyn Any + Send + Sync)>);

/// C `int (*device_create)(AVHWDeviceContext *ctx, const char *device, AVDictionary *opts, int flags)`.
pub type DeviceCreateFn =
    fn(&mut AVHWDeviceContext, Option<&str>, Option<&AVDictionary>, i32) -> i32;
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
/// C `int (*transfer_get_formats)(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub type TransferGetFormatsFn = fn(&mut AVHWFramesContext, i32, &mut Option<Vec<i32>>) -> i32;
/// C `int (*transfer_data_to)(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub type TransferDataToFn = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32;
/// C `int (*transfer_data_from)(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub type TransferDataFromFn = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32;

/// `HWContextType` (hwcontext_internal.h), field-for-field (the subset of
/// callbacks this backend implements; the rest are `None`).
#[derive(Debug)]
pub struct HWContextType {
    pub type_: i32,
    pub name: &'static str,
    /// Supported hardware pixel formats, `AV_PIX_FMT_NONE`-terminated (C array).
    pub pix_fmts: &'static [i32],
    pub device_hwctx_size: usize,
    pub device_hwconfig_size: usize,
    pub frames_hwctx_size: usize,
    pub device_create: Option<DeviceCreateFn>,
    pub device_derive:
        Option<fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32>,
    pub device_init: Option<DeviceInitFn>,
    pub device_uninit: Option<DeviceUninitFn>,
    pub frames_get_constraints: Option<FramesGetConstraintsFn>,
    pub frames_init: Option<FramesInitFn>,
    pub frames_uninit: Option<FramesUninitFn>,
    pub frames_get_buffer: Option<FramesGetBufferFn>,
    pub transfer_buffer_alloc: Option<fn(&AVBufferRef, usize) -> Option<AVBufferRef>>,
    pub transfer_get_formats: Option<TransferGetFormatsFn>,
    pub transfer_data_to: Option<TransferDataToFn>,
    pub transfer_data_from: Option<TransferDataFromFn>,
    pub map_to: Option<fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32>,
    pub map_from: Option<fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32>,
    pub frames_derive_to:
        Option<fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32>,
    pub frames_derive_from:
        Option<fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32>,
}

/// `AVHWDeviceContext` (hwcontext.h): aggregates the hardware-specific state.
pub struct AVHWDeviceContext {
    /// A class for logging (C: `const AVClass *av_class`).
    pub av_class: Option<Arc<AVClass>>,
    /// The underlying API (C: `enum AVHWDeviceType type`).
    pub type_: i32,
    /// Format-specific data (C: `void *hwctx` = `D3D12VADevicePriv *`, the
    /// public `AVD3D12VADeviceContext` is the first C field).
    pub hwctx: AVD3D12VADeviceContext,
    /// C: `void (*free)(struct AVHWDeviceContext *ctx)`.
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// C: `void *user_opaque`.
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
    /// Rust-only unique id (models C pointer identity).
    pub id: u64,
}

impl Default for AVHWDeviceContext {
    fn default() -> Self {
        Self {
            av_class: None,
            type_: hwdevice_type::D3D12VA,
            hwctx: AVD3D12VADeviceContext::default(),
            free: None,
            user_opaque: None,
            id: next_id(),
        }
    }
}

impl std::fmt::Debug for AVHWDeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWDeviceContext")
            .field("type", &self.type_)
            .field("hwctx", &self.hwctx)
            .field("has_free", &self.free.is_some())
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// `AVHWFramesContext` (hwcontext.h): a pool of hardware frames.
///
/// `hwctx` is `Arc<Mutex<D3D12VAFramesContext>>` (see the module docs).
pub struct AVHWFramesContext {
    /// A class for logging (C: `const AVClass *av_class`).
    pub av_class: Option<Arc<AVClass>>,
    /// Reference to the parent device (C: `AVBufferRef *device_ref`).
    pub device_ref: Option<AVBufferRef>,
    /// The parent device (C: `AVHWDeviceContext *device_ctx`).
    pub device_ctx: Option<Arc<AVHWDeviceContext>>,
    /// Format-specific data (C: `void *hwctx`), shared + mutex-guarded.
    pub hwctx: Arc<Mutex<D3D12VAFramesContext>>,
    /// C: `void (*free)(struct AVHWFramesContext *ctx)`.
    pub free: Option<fn(&mut AVHWFramesContext)>,
    /// C: `void *user_opaque`.
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
    /// C: `AVBufferPool *pool`.
    pub pool: Option<AVBufferPool>,
    /// C: `FFHWFramesContext.pool_internal` (flattened).
    pub pool_internal: Option<AVBufferPool>,
    /// C: `int initial_pool_size`.
    pub initial_pool_size: i32,
    /// C: `enum AVPixelFormat format` (the HW surface format).
    pub format: i32,
    /// C: `enum AVPixelFormat sw_format` (the software data layout).
    pub sw_format: i32,
    /// C: `int width`.
    pub width: i32,
    /// C: `int height`.
    pub height: i32,
    /// Rust-only unique id (models C pointer identity).
    pub id: u64,
}

impl Default for AVHWFramesContext {
    fn default() -> Self {
        Self {
            av_class: None,
            device_ref: None,
            device_ctx: None,
            hwctx: Arc::new(Mutex::new(D3D12VAFramesContext::default())),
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

impl std::fmt::Debug for AVHWFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWFramesContext")
            .field("device_ctx", &self.device_ctx.as_ref().map(|d| d.id))
            .field("format", &self.format)
            .field("sw_format", &self.sw_format)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// `AVHWFramesConstraints` (hwcontext.h).
///
/// The C arrays are `AV_PIX_FMT_NONE`-terminated; the port stores the
/// terminator as the last `Vec` element (matching what C writes).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AVHWFramesConstraints {
    pub valid_hw_formats: Option<Vec<i32>>,
    pub valid_sw_formats: Option<Vec<i32>>,
    pub min_width: i32,
    pub min_height: i32,
    pub max_width: i32,
    pub max_height: i32,
}

/// Monotonic id counter (starts at 1 so 0 can mean NULL).
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

// ======================================================================
// Dynamic loader model (d3d12va_load_functions).  C dlopen()s d3d12.dll +
// dxgi.dll once; safe Rust cannot, so the FFI layer installs the table
// before the first device creation (the C control flow is preserved).
// ======================================================================

/// C `PFN_CREATE_DXGI_FACTORY2`:
/// `CreateDXGIFactory2(UINT Flags, REFIID riid, void **ppFactory)`.
pub type CreateDxgiFactory2Fn =
    Arc<dyn Fn(u32, Guid) -> Result<Arc<dyn IDXGIFactory2>, HRESULT> + Send + Sync>;
/// C `PFN_D3D12_CREATE_DEVICE`:
/// `D3D12CreateDevice(IUnknown *pAdapter, D3D_FEATURE_LEVEL MinimumFeatureLevel, REFIID riid, void **ppDevice)`.
/// The port fixes `riid` to `IID_ID3D12Device` (the only value the C file
/// uses) and models the adapter as a typed `IDXGIAdapter2`.
pub type D3D12CreateDeviceFn =
    Arc<dyn Fn(Option<Arc<dyn IDXGIAdapter2>>, i32) -> Result<Arc<dyn ID3D12Device>, HRESULT> + Send + Sync>;
/// C `PFN_D3D12_GET_DEBUG_INTERFACE`:
/// `D3D12GetDebugInterface(REFIID riid, void **ppDebugInterface)`.
/// The port fixes `riid` to `IID_ID3D12Debug`.
pub type GetDebugInterfaceFn =
    Arc<dyn Fn(Guid) -> Result<Arc<dyn ID3D12Debug>, HRESULT> + Send + Sync>;

/// The three function pointers C loads from d3d12.dll / dxgi.dll.
#[derive(Clone)]
pub struct FnTable {
    pub create_dxgi_factory2: CreateDxgiFactory2Fn,
    pub create_device: D3D12CreateDeviceFn,
    pub get_debug_interface: GetDebugInterfaceFn,
}

/// C `static AVOnce functions_loaded` + the `static PFN_*` globals.
static FUNCTIONS: OnceLock<Option<FnTable>> = OnceLock::new();

/// C `static av_cold void load_functions(void)` (via `ff_thread_once`).
///
/// Safe-Rust model: the table is installed by [`set_d3d12_functions`] before
/// the first [`d3d12va_device_create`] call; without it the C failure path
/// ("Failed to load D3D12 library or its functions") is taken.  Once
/// initialised, the table is frozen (C loads the DLLs exactly once).
fn load_functions() -> Option<&'static FnTable> {
    FUNCTIONS.get_or_init(|| None).as_ref()
}

/// Install the D3D12 entry points (the `rustmpeg-ffi` / test seam).
///
/// Mirrors C's `load_functions()` having run: the first installation wins and
/// later calls are no-ops (the C `AVOnce` semantics).  Returns `false` if a
/// table was already initialised.
pub fn set_d3d12_functions(table: FnTable) -> bool {
    FUNCTIONS.get_or_init(|| Some(table)).is_none()
}

// ======================================================================
// Default lock (CreateMutex / WaitForSingleObjectEx / ReleaseMutex)
// ======================================================================

thread_local! {
    static THREAD_TID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
static NEXT_TID: AtomicU64 = AtomicU64::new(1);

fn thread_tid() -> u64 {
    THREAD_TID.with(|t| {
        let mut id = t.get();
        if id == 0 {
            id = NEXT_TID.fetch_add(1, Ordering::Relaxed);
            t.set(id);
        }
        id
    })
}

#[derive(Debug, Default)]
struct LockInner {
    owner: Option<u64>,
    count: u32,
}

/// Recursive mutex modelling the Windows mutex created by `CreateMutex`
/// (the C contract requires a recursive lock).  Acquire/release happen in
/// separate `lock()` / `unlock()` calls, so the ownership state lives in the
/// shared `LockInner` (a `std::sync::Mutex` guard cannot span the pair).
#[derive(Debug, Default)]
pub struct D3D12VALockCtx {
    inner: Mutex<LockInner>,
    cv: Condvar,
}

impl D3D12VALockCtx {
    /// `CreateMutex(NULL, 0, NULL)`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `WaitForSingleObjectEx(ctx, INFINITE, FALSE)`.
    pub fn lock(&self) {
        let tid = thread_tid();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(owner) = inner.owner {
            if owner == tid {
                inner.count += 1;
                return;
            }
            inner = self.cv.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
        inner.owner = Some(tid);
        inner.count = 1;
    }

    /// `ReleaseMutex(ctx)`.
    pub fn unlock(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.count > 0 {
            inner.count -= 1;
        }
        if inner.count == 0 {
            inner.owner = None;
            self.cv.notify_one();
        }
    }
}

/// C `d3d12va_default_lock`: `WaitForSingleObjectEx(ctx, INFINITE, FALSE)`.
pub fn d3d12va_default_lock(lock_ctx: Option<&(dyn Any + Send + Sync)>) {
    if let Some(ctx) = lock_ctx {
        if let Some(mutex) = ctx.downcast_ref::<D3D12VALockCtx>() {
            mutex.lock();
        }
    }
}

/// C `d3d12va_default_unlock`: `ReleaseMutex(ctx)`.
pub fn d3d12va_default_unlock(lock_ctx: Option<&(dyn Any + Send + Sync)>) {
    if let Some(ctx) = lock_ctx {
        if let Some(mutex) = ctx.downcast_ref::<D3D12VALockCtx>() {
            mutex.unlock();
        }
    }
}

// ======================================================================
// imgutils.c / imgutils.h helpers (not exported by the crate yet)
// ======================================================================

/// `FFALIGN(x, a)` on C `int` (wrapping, like the C macro's arithmetic when
/// it overflows; `a == 0` yields 0 exactly like upstream).
#[inline]
fn ffalign_i32(x: i32, a: i32) -> i32 {
    x.wrapping_add(a).wrapping_sub(1) & !a.wrapping_sub(1)
}

/// `av_image_check_size(w, h, 0, NULL)` (imgutils.c): the
/// `av_image_check_size2(..., INT64_MAX, AV_PIX_FMT_NONE, ...)` wrapper.
fn av_image_check_size(w: u32, h: u32) -> i32 {
    let mut stride: i64 = match crate::imgutils::av_image_get_linesize(AV_PIX_FMT_NONE, w as i32, 0) {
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
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Picture size {w}x{h} is invalid\n"),
        );
        return EINVAL;
    }
    0
}

/// `av_image_fill_pointers` (imgutils.c).  Returns the plane offsets
/// (relative to the buffer base; C fills `data[4]` with pointers) and the
/// total size.  `av_image_fill_plane_sizes` reuses the crate's `imgutils`
/// port (equivalent for every format this backend handles).
fn av_image_fill_pointers(
    pix_fmt: i32,
    height: i32,
    linesizes: &[i32; 4],
) -> Result<([usize; 4], usize), i32> {
    let sizes = crate::imgutils::av_image_fill_plane_sizes(pix_fmt, height, linesizes)
        .map_err(|e| e.0)?;
    let mut ret: i64 = 0;
    for &s in sizes.iter() {
        if s > i32::MAX as i64 - ret {
            return Err(EINVAL);
        }
        ret += s;
    }
    let mut data = [0usize; 4];
    // C: for (i = 1; i < 4 && sizes[i]; i++) data[i] = data[i-1] + sizes[i-1];
    let mut i = 1;
    while i < 4 && sizes[i] != 0 {
        data[i] = data[i - 1] + sizes[i - 1] as usize;
        i += 1;
    }
    Ok((data, ret as usize))
}

/// `av_image_fill_arrays(dst_data, dst_linesize, NULL, pix_fmt, w, h, align)`
/// (imgutils.c): check size, fill + align linesizes, fill pointers.  The C
/// `src == NULL` case leaves `data[4]` zeroed; the port returns the offsets
/// (the caller of the NULL variant ignores them).
fn av_image_fill_arrays(
    pix_fmt: i32,
    width: i32,
    height: i32,
    align: i32,
) -> Result<([i32; 4], [usize; 4]), i32> {
    if av_image_check_size(width as u32, height as u32) < 0 {
        return Err(EINVAL);
    }
    let mut linesizes = crate::imgutils::av_image_fill_linesizes(pix_fmt, width).map_err(|e| e.0)?;
    for l in linesizes.iter_mut() {
        *l = ffalign_i32(*l, align);
    }
    let (offsets, _) = av_image_fill_pointers(pix_fmt, height, &linesizes)?;
    Ok((linesizes, offsets))
}

/// C `image_copy_plane` (imgutils.c, static): row-by-row `memcpy` with
/// signed strides.  Panics on out-of-bounds (C `memcpy` would be UB).
fn image_copy_plane(
    dst: &mut [u8],
    dst_start: usize,
    dst_linesize: i32,
    src: &[u8],
    src_start: usize,
    src_linesize: i32,
    bytewidth: usize,
    height: i32,
) {
    // C: av_assert0(FFABS(src_linesize) >= bytewidth);
    // C: av_assert0(FFABS(dst_linesize) >= bytewidth);
    debug_assert!(src_linesize.unsigned_abs() as u64 >= bytewidth as u64);
    debug_assert!(dst_linesize.unsigned_abs() as u64 >= bytewidth as u64);
    let mut d = dst_start as isize;
    let mut s = src_start as isize;
    let mut h = height;
    while h > 0 {
        let (d0, s0) = (d as usize, s as usize);
        dst[d0..d0 + bytewidth].copy_from_slice(&src[s0..s0 + bytewidth]);
        d += dst_linesize as isize;
        s += src_linesize as isize;
        h -= 1;
    }
}

/// Plane geometry for `av_image_copy`: `(bytewidth, height)` of plane `i`
/// (C `image_copy`: `av_image_get_linesize` + `AV_CEIL_RSHIFT`).
fn plane_geometry(pix_fmt: i32, width: i32, height: i32, i: usize) -> Option<(usize, i32)> {
    let desc = av_pix_fmt_desc_get(pix_fmt)?;
    let bwidth = crate::imgutils::av_image_get_linesize(pix_fmt, width, i).ok()?;
    if bwidth < 0 {
        return None;
    }
    let mut h = height;
    if i == 1 || i == 2 {
        h = if desc.log2_chroma_h == 0 {
            height
        } else {
            (height + (1 << desc.log2_chroma_h) - 1) >> desc.log2_chroma_h
        };
    }
    Some((bwidth as usize, h))
}

/// Number of planes written by `image_copy` (C: `FFMAX(planes_nb, comp[i].plane + 1)`).
fn image_copy_planes_nb(pix_fmt: i32) -> Option<(usize, bool)> {
    let desc = av_pix_fmt_desc_get(pix_fmt)?;
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return None;
    }
    let pal = desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_PALETTE != 0;
    let mut planes_nb = 0usize;
    for comp in desc.comp.iter() {
        planes_nb = planes_nb.max(comp.plane as usize + 1);
    }
    Some((planes_nb, pal))
}

// ======================================================================
// hwcontext_d3d12va.h — public context structs
// ======================================================================

/// `AVD3D12VASyncContext` (hwcontext_d3d12va.h): syncs D3D12 execution.
#[derive(Clone, Default)]
pub struct AVD3D12VASyncContext {
    /// D3D12 fence object (C: `ID3D12Fence *fence`).
    pub fence: Option<Arc<dyn ID3D12Fence>>,
    /// Event raised when the fence reaches a value (C: `HANDLE event`).
    pub event: Option<Arc<D3D12Event>>,
    /// The fence value used for sync (C: `uint64_t fence_value`).
    pub fence_value: u64,
}

impl std::fmt::Debug for AVD3D12VASyncContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVD3D12VASyncContext")
            .field("has_fence", &self.fence.is_some())
            .field("has_event", &self.event.is_some())
            .field("fence_value", &self.fence_value)
            .finish()
    }
}

/// `AVD3D12VAFrameFlags` (hwcontext_d3d12va.h).
pub mod d3d12va_frame_flags {
    /// `AV_D3D12VA_FRAME_FLAG_NONE`.
    pub const NONE: u32 = 0;
    /// `AV_D3D12VA_FRAME_FLAG_TEXTURE_ARRAY` (`1 << 1`).
    pub const TEXTURE_ARRAY: u32 = 1 << 1;
}

/// `AVD3D12VAFrame` (hwcontext_d3d12va.h): one pool-allocated frame.
#[derive(Clone)]
pub struct AVD3D12VAFrame {
    /// The texture in which the frame is located (C: `ID3D12Resource *texture`).
    pub texture: Option<Arc<dyn ID3D12Resource>>,
    /// Index of the subresource within the texture (C: `int subresource_index`).
    pub subresource_index: i32,
    /// The sync context for the texture (C: `AVD3D12VASyncContext sync_ctx`).
    pub sync_ctx: AVD3D12VASyncContext,
    /// A combination of `AVD3D12VAFrameFlags` (C: `AVD3D12VAFrameFlags flags`).
    pub flags: u32,
}

impl Default for AVD3D12VAFrame {
    fn default() -> Self {
        Self {
            texture: None,
            subresource_index: 0,
            sync_ctx: AVD3D12VASyncContext::default(),
            flags: d3d12va_frame_flags::NONE,
        }
    }
}

impl std::fmt::Debug for AVD3D12VAFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVD3D12VAFrame")
            .field("has_texture", &self.texture.is_some())
            .field("subresource_index", &self.subresource_index)
            .field("sync_ctx", &self.sync_ctx)
            .field("flags", &self.flags)
            .finish()
    }
}

/// The frame-side handle for a pool-allocated hardware frame (C:
/// `frame->buf[0]` is the `AVBufferRef` whose `data` points at the
/// `AVD3D12VAFrame`, and `frame->data[0]` is that pointer).
///
/// Safe Rust cannot type-pun the buffer data into a struct pointer, so the
/// descriptor is carried in `AVFrame.opaque` together with the pool buffer
/// reference that keeps it alive: C's pool recycles the buffer only when the
/// frame unrefs it, and dropping the `AVBufferRef` here reproduces exactly
/// that (the static-pool exhaustion path depends on it).
#[derive(Clone)]
pub struct AVD3D12VAFrameRef {
    /// The frame descriptor (a clone of the pool buffer's opaque; the `Arc`
    /// fields share the texture / fence / event with the pool buffer).
    pub desc: AVD3D12VAFrame,
    /// The pool buffer reference (C: `frame->buf[0]`).
    buf: AVBufferRef,
}

impl std::fmt::Debug for AVD3D12VAFrameRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVD3D12VAFrameRef")
            .field("desc", &self.desc)
            .field("buf", &self.buf)
            .finish()
    }
}

/// `AVD3D12VAFramesContext` (hwcontext_d3d12va.h): the public part of the
/// frames context, allocated as `AVHWFramesContext.hwctx`.
#[derive(Default)]
pub struct AVD3D12VAFramesContext {
    /// DXGI_FORMAT format (C: `DXGI_FORMAT format`).
    pub format: DxgiFormat,
    /// Resource flags (C: `D3D12_RESOURCE_FLAGS resource_flags`).
    pub resource_flags: u32,
    /// Heap flags (C: `D3D12_HEAP_FLAGS heap_flags`).
    pub heap_flags: u32,
    /// The shared texture array (C: `ID3D12Resource *texture_array`).
    pub texture_array: Option<Arc<dyn ID3D12Resource>>,
    /// A combination of `AVD3D12VAFrameFlags` (C: `AVD3D12VAFrameFlags flags`).
    pub flags: u32,
}

impl std::fmt::Debug for AVD3D12VAFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVD3D12VAFramesContext")
            .field("format", &self.format)
            .field("resource_flags", &self.resource_flags)
            .field("heap_flags", &self.heap_flags)
            .field("has_texture_array", &self.texture_array.is_some())
            .field("flags", &self.flags)
            .finish()
    }
}

/// `AVD3D12VADeviceContext` (hwcontext_d3d12va.h): allocated as
/// `AVHWDeviceContext.hwctx`.
#[derive(Default)]
pub struct AVD3D12VADeviceContext {
    /// Device used for object creation and access (C: `ID3D12Device *device`).
    pub device: Option<Arc<dyn ID3D12Device>>,
    /// Video device, QI'd from `device` (C: `ID3D12VideoDevice *video_device`).
    pub video_device: Option<Arc<dyn ID3D12VideoDevice>>,
    /// Lock callback (C: `void (*lock)(void *lock_ctx)`).
    pub lock: Option<D3D12VADeviceLockFn>,
    /// Unlock callback (C: `void (*unlock)(void *lock_ctx)`).
    pub unlock: Option<D3D12VADeviceLockFn>,
    /// Lock context (C: `void *lock_ctx`).
    pub lock_ctx: Option<Box<dyn Any + Send + Sync>>,
    /// Resource flags applied to allocated resources (C: `D3D12_RESOURCE_FLAGS resource_flags`).
    pub resource_flags: u32,
    /// Heap flags applied to allocated resources (C: `D3D12_HEAP_FLAGS heap_flags`).
    pub heap_flags: u32,
}

impl std::fmt::Debug for AVD3D12VADeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVD3D12VADeviceContext")
            .field("has_device", &self.device.is_some())
            .field("has_video_device", &self.video_device.is_some())
            .field("has_lock", &self.lock.is_some())
            .field("resource_flags", &self.resource_flags)
            .field("heap_flags", &self.heap_flags)
            .finish()
    }
}

/// `D3D12VAFramesContext` (the static struct in hwcontext_d3d12va.c).
pub struct D3D12VAFramesContext {
    /// The public `AVD3D12VAFramesContext` (C: `AVD3D12VAFramesContext p`).
    pub p: AVD3D12VAFramesContext,
    /// Staging buffer for downloads (C: `ID3D12Resource *staging_download_buffer`).
    pub staging_download_buffer: Option<Arc<dyn ID3D12Resource>>,
    /// Staging buffer for uploads (C: `ID3D12Resource *staging_upload_buffer`).
    pub staging_upload_buffer: Option<Arc<dyn ID3D12Resource>>,
    /// C: `ID3D12CommandQueue *command_queue`.
    pub command_queue: Option<Arc<dyn ID3D12CommandQueue>>,
    /// C: `ID3D12CommandAllocator *command_allocator`.
    pub command_allocator: Option<Arc<dyn ID3D12CommandAllocator>>,
    /// C: `ID3D12GraphicsCommandList *command_list`.
    pub command_list: Option<Arc<dyn ID3D12GraphicsCommandList>>,
    /// C: `AVD3D12VASyncContext sync_ctx`.
    pub sync_ctx: AVD3D12VASyncContext,
    /// C: `UINT luma_component_size`.
    pub luma_component_size: u32,
    /// C: `int nb_surfaces_used`.
    pub nb_surfaces_used: i32,
}

impl Default for D3D12VAFramesContext {
    fn default() -> Self {
        Self {
            p: AVD3D12VAFramesContext::default(),
            staging_download_buffer: None,
            staging_upload_buffer: None,
            command_queue: None,
            command_allocator: None,
            command_list: None,
            sync_ctx: AVD3D12VASyncContext::default(),
            luma_component_size: 0,
            nb_surfaces_used: 0,
        }
    }
}

impl std::fmt::Debug for D3D12VAFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3D12VAFramesContext")
            .field("p", &self.p)
            .field("has_staging_download_buffer", &self.staging_download_buffer.is_some())
            .field("has_staging_upload_buffer", &self.staging_upload_buffer.is_some())
            .field("has_command_queue", &self.command_queue.is_some())
            .field("has_command_allocator", &self.command_allocator.is_some())
            .field("has_command_list", &self.command_list.is_some())
            .field("sync_ctx", &self.sync_ctx)
            .field("luma_component_size", &self.luma_component_size)
            .field("nb_surfaces_used", &self.nb_surfaces_used)
            .finish()
    }
}

// ======================================================================
// Surface pool (free_texture / d3d12va_pool_alloc_texture_array /
// d3d12va_pool_alloc)
// ======================================================================

/// C `free_texture` (static, the `av_buffer_create` free callback):
/// releases the frame's D3D12 objects and frees the data.
///
/// Rust: the frame descriptor lives in the buffer *opaque* (the data is a
/// zeroed placeholder); the release happens here when the pool finally frees
/// the buffer (recycled buffers keep the descriptor).
fn free_texture(opaque: Option<&mut (dyn Any + Send + Sync)>, _data: Vec<u8>) {
    // C: AVD3D12VAFrame *frame = (AVD3D12VAFrame *)data;
    let Some(frame) = opaque.and_then(|o| o.downcast_mut::<AVD3D12VAFrame>()) else {
        return;
    };
    // C: if (!(frame->flags & AV_D3D12VA_FRAME_FLAG_TEXTURE_ARRAY))
    // C:     D3D12_OBJECT_RELEASE(frame->texture);
    // (With Arc handles the release is implicit; the flag only documents
    // ownership — texture-array frames share the context's resource.)
    frame.texture = None;
    // C: D3D12_OBJECT_RELEASE(frame->sync_ctx.fence);
    frame.sync_ctx.fence = None;
    // C: if (frame->sync_ctx.event) CloseHandle(frame->sync_ctx.event);
    if let Some(event) = frame.sync_ctx.event.take() {
        event.close();
    }
    // C: av_freep(&data);
}

/// The pool opaque: C passes the `AVHWFramesContext *` itself as the pool
/// opaque and reaches `ctx->hwctx`, `ctx->width`, `ctx->height` and
/// `ctx->device_ctx` through it.  The port shares the locked hwctx plus the
/// read-only fields the allocator needs.
struct PoolOpaque {
    hwctx: Arc<Mutex<D3D12VAFramesContext>>,
    width: i32,
    height: i32,
    device: Arc<AVHWDeviceContext>,
    initial_pool_size: i32,
}

/// C `d3d12va_pool_alloc_texture_array` (static): allocate one frame that
/// references the shared texture array.  `hwctx` is the locked frames
/// context (C reaches it through `ctx->hwctx`).
fn d3d12va_pool_alloc_texture_array(
    hwctx: &mut D3D12VAFramesContext,
    device_hwctx: &AVD3D12VADeviceContext,
    initial_pool_size: i32,
) -> Option<AVBufferRef> {
    // C: AVD3D12VAFrame *frame = av_mallocz(sizeof(*frame));
    let mut frame = AVD3D12VAFrame::default();

    // C: frame->flags |= AV_D3D12VA_FRAME_FLAG_TEXTURE_ARRAY;
    frame.flags |= d3d12va_frame_flags::TEXTURE_ARRAY;

    // C: DX_CHECK(ID3D12Device_CreateFence(device_hwctx->device, 0, D3D12_FENCE_FLAG_NONE,
    // C:     &IID_ID3D12Fence, (void **)&frame->sync_ctx.fence));
    let device = device_hwctx.device.as_ref()?;
    match device.create_fence(0, D3D12_FENCE_FLAG_NONE) {
        Ok(fence) => frame.sync_ctx.fence = Some(fence),
        Err(_) => {
            free_texture(Some(&mut frame), Vec::new());
            return None;
        }
    }
    // C: frame->sync_ctx.event = CreateEvent(NULL, FALSE, FALSE, NULL);
    // C: if (!frame->sync_ctx.event) goto fail;
    frame.sync_ctx.event = Some(Arc::new(D3D12Event::new()));

    // C: if (s->nb_surfaces_used >= ctx->initial_pool_size) {
    // C:     av_log(ctx, AV_LOG_ERROR, "Static surface pool size exceeded.\n");
    // C:     goto fail;
    // C: }
    if hwctx.nb_surfaces_used >= initial_pool_size {
        av_log(None, AV_LOG_ERROR, "Static surface pool size exceeded.\n");
        free_texture(Some(&mut frame), Vec::new());
        return None;
    }
    // C: frame->texture = hwctx->texture_array;
    frame.texture = hwctx.p.texture_array.clone();
    // C: frame->subresource_index = s->nb_surfaces_used;
    frame.subresource_index = hwctx.nb_surfaces_used;

    // C: buf = av_buffer_create((uint8_t *)frame, sizeof(*frame), free_texture, NULL, 0);
    // C: if (!buf) goto fail;
    let data = vec![0u8; core::mem::size_of::<AVD3D12VAFrame>()];
    let opaque: Option<crate::buffer::AVBufferOpaque> = Some(Box::new(frame));
    let buf = av_buffer_create(data, Some(free_texture), opaque, 0)?;

    // C: s->nb_surfaces_used++;
    hwctx.nb_surfaces_used += 1;
    Some(buf)
}

/// C `d3d12va_pool_alloc` (static, the `av_buffer_pool_init2` allocator).
fn d3d12va_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    _size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let pool_opaque = opaque.downcast_mut::<PoolOpaque>()?;
    let device = pool_opaque.device.clone();
    let width = pool_opaque.width;
    let height = pool_opaque.height;
    let initial_pool_size = pool_opaque.initial_pool_size;
    let mut hwctx = pool_opaque
        .hwctx
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // C: if (ctx->initial_pool_size > 0 && hwctx->flags & AV_D3D12VA_FRAME_FLAG_TEXTURE_ARRAY)
    // C:     return d3d12va_pool_alloc_texture_array(ctx);
    if initial_pool_size > 0 && hwctx.p.flags & d3d12va_frame_flags::TEXTURE_ARRAY != 0 {
        return d3d12va_pool_alloc_texture_array(&mut hwctx, &device.hwctx, initial_pool_size);
    }

    // C: D3D12_HEAP_PROPERTIES props = { .Type = D3D12_HEAP_TYPE_DEFAULT };
    let props = D3D12HeapProperties {
        type_: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // C: D3D12_RESOURCE_DESC desc = { ... };
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: width as u64,
        height: height as u32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: hwctx.p.format,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: hwctx.p.resource_flags,
        ..Default::default()
    };

    // C: frame = av_mallocz(sizeof(AVD3D12VAFrame));
    // C: if (!frame) return NULL;
    let mut frame = AVD3D12VAFrame::default();

    // C: if (FAILED(ID3D12Device_CreateCommittedResource(device_hwctx->device, &props,
    // C:     hwctx->heap_flags, &desc, D3D12_RESOURCE_STATE_COMMON, NULL,
    // C:     &IID_ID3D12Resource, (void **)&frame->texture))) {
    // C:     av_log(ctx, AV_LOG_ERROR, "Could not create the texture\n");
    // C:     goto fail;
    // C: }
    let device = match device.hwctx.device.as_ref() {
        Some(d) => d,
        None => {
            free_texture(Some(&mut frame), Vec::new());
            return None;
        }
    };
    match device.create_committed_resource(
        &props,
        hwctx.p.heap_flags,
        &desc,
        D3D12_RESOURCE_STATE_COMMON,
    ) {
        Ok(texture) => frame.texture = Some(texture),
        Err(_) => {
            av_log(None, AV_LOG_ERROR, "Could not create the texture\n");
            free_texture(Some(&mut frame), Vec::new());
            return None;
        }
    }

    // C: DX_CHECK(ID3D12Device_CreateFence(device_hwctx->device, 0, D3D12_FENCE_FLAG_NONE,
    // C:     &IID_ID3D12Fence, (void **)&frame->sync_ctx.fence));
    match device.create_fence(0, D3D12_FENCE_FLAG_NONE) {
        Ok(fence) => frame.sync_ctx.fence = Some(fence),
        Err(_) => {
            free_texture(Some(&mut frame), Vec::new());
            return None;
        }
    }
    // C: frame->sync_ctx.event = CreateEvent(NULL, FALSE, FALSE, NULL);
    // C: if (!frame->sync_ctx.event) goto fail;
    frame.sync_ctx.event = Some(Arc::new(D3D12Event::new()));

    // C: buf = av_buffer_create((uint8_t *)frame, sizeof(*frame), free_texture, NULL, 0);
    // C: if (!buf) goto fail;
    let data = vec![0u8; core::mem::size_of::<AVD3D12VAFrame>()];
    let opaque: Option<crate::buffer::AVBufferOpaque> = Some(Box::new(frame));
    av_buffer_create(data, Some(free_texture), opaque, 0)
}

// ======================================================================
// d3d12va_fence_completion / d3d12va_wait_queue_idle
// ======================================================================

/// C `d3d12va_fence_completion` (static).
pub fn d3d12va_fence_completion(psync_ctx: &AVD3D12VASyncContext) -> i32 {
    // C: uint64_t completion = ID3D12Fence_GetCompletedValue(psync_ctx->fence);
    let fence = match psync_ctx.fence.as_ref() {
        Some(f) => f,
        // C dereferences the fence unconditionally (it is set by
        // d3d12va_create_helper_objects / the pool allocator); the safe port
        // returns EINVAL instead of crashing.
        None => return EINVAL,
    };
    let completion = fence.get_completed_value();
    // C: if (completion < psync_ctx->fence_value) {
    if completion < psync_ctx.fence_value {
        let event = match psync_ctx.event.as_ref() {
            Some(e) => e,
            None => return EINVAL,
        };
        // C: if (FAILED(ID3D12Fence_SetEventOnCompletion(psync_ctx->fence, psync_ctx->fence_value, psync_ctx->event)))
        // C:     return AVERROR(EINVAL);
        if fence
            .set_event_on_completion(psync_ctx.fence_value, event)
            .is_err()
        {
            return EINVAL;
        }
        // C: WaitForSingleObjectEx(psync_ctx->event, INFINITE, FALSE);
        event.wait();
    }
    0
}

/// C `d3d12va_wait_queue_idle` (static inline).
pub fn d3d12va_wait_queue_idle(
    psync_ctx: &mut AVD3D12VASyncContext,
    command_queue: &Arc<dyn ID3D12CommandQueue>,
) -> i32 {
    // C: DX_CHECK(ID3D12CommandQueue_Signal(command_queue, psync_ctx->fence, ++psync_ctx->fence_value));
    let fence = match psync_ctx.fence.as_ref() {
        Some(f) => f.clone(),
        None => return EINVAL,
    };
    // C: ++psync_ctx->fence_value (pre-increment)
    psync_ctx.fence_value = psync_ctx.fence_value.wrapping_add(1);
    if command_queue
        .signal(&fence, psync_ctx.fence_value)
        .is_err()
    {
        // C: fail: return AVERROR(EINVAL);
        return EINVAL;
    }
    // C: return d3d12va_fence_completion(psync_ctx);
    d3d12va_fence_completion(psync_ctx)
}

// ======================================================================
// d3d12va_create_staging_buffer_resource / d3d12va_create_helper_objects
// ======================================================================

/// C `d3d12va_create_staging_buffer_resource` (static).
fn d3d12va_create_staging_buffer_resource(
    hwctx: &D3D12VAFramesContext,
    device_hwctx: &AVD3D12VADeviceContext,
    states: D3D12ResourceStates,
    download: bool,
) -> Result<Arc<dyn ID3D12Resource>, i32> {
    // C: D3D12_HEAP_PROPERTIES props = { .Type = download ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_UPLOAD };
    let props = D3D12HeapProperties {
        type_: if download {
            D3D12_HEAP_TYPE_READBACK
        } else {
            D3D12_HEAP_TYPE_UPLOAD
        },
        ..Default::default()
    };
    // C: D3D12_RESOURCE_DESC desc = { ... .Width = s->luma_component_size + (s->luma_component_size >> 1) ... };
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: hwctx
            .luma_component_size
            .wrapping_add(hwctx.luma_component_size >> 1) as u64,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };

    // C: if (FAILED(ID3D12Device_CreateCommittedResource(device_hwctx->device, &props,
    // C:     D3D12_HEAP_FLAG_NONE, &desc, states, NULL, &IID_ID3D12Resource, (void **)ppResource))) {
    // C:     av_log(ctx, AV_LOG_ERROR, "Could not create the staging buffer resource\n");
    // C:     return AVERROR_UNKNOWN;
    // C: }
    let device = match device_hwctx.device.as_ref() {
        Some(d) => d,
        None => return Err(AVERROR_UNKNOWN),
    };
    match device.create_committed_resource(&props, D3D12_HEAP_FLAG_NONE, &desc, states) {
        Ok(resource) => Ok(resource),
        Err(_) => {
            av_log(
                None,
                AV_LOG_ERROR,
                "Could not create the staging buffer resource\n",
            );
            Err(AVERROR_UNKNOWN)
        }
    }
}

/// C `d3d12va_create_helper_objects` (static).
///
/// The C signature takes the `AVHWFramesContext *` and reaches `ctx->hwctx`
/// through it; the port takes the already-locked frames context (the Rust
/// `Mutex` is the model's addition — the caller holds the lock).
fn d3d12va_create_helper_objects(
    hwctx: &mut D3D12VAFramesContext,
    device_hwctx: &AVD3D12VADeviceContext,
    width: i32,
    height: i32,
) -> i32 {
    // C: D3D12_COMMAND_QUEUE_DESC queue_desc = { .Type = D3D12_COMMAND_LIST_TYPE_COPY,
    // C:     .Priority = 0, .NodeMask = 0 };
    let queue_desc = D3D12CommandQueueDesc {
        type_: D3D12_COMMAND_LIST_TYPE_COPY,
        priority: 0,
        flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
        node_mask: 0,
    };

    // C: s->luma_component_size = FFALIGN(ctx->width * (frames_hwctx->format != DXGI_FORMAT_NV12 ? 2 : 1),
    // C:     D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) * ctx->height;
    hwctx.luma_component_size = ffalign_i32(
        width.wrapping_mul(if hwctx.p.format != DXGI_FORMAT_NV12 {
            2
        } else {
            1
        }),
        D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    )
    .wrapping_mul(height) as u32;

    let device = match device_hwctx.device.as_ref() {
        Some(d) => d,
        None => return EINVAL,
    };

    // C: DX_CHECK(ID3D12Device_CreateFence(device_hwctx->device, 0, D3D12_FENCE_FLAG_NONE,
    // C:     &IID_ID3D12Fence, (void **)&s->sync_ctx.fence));
    match device.create_fence(0, D3D12_FENCE_FLAG_NONE) {
        Ok(fence) => hwctx.sync_ctx.fence = Some(fence),
        Err(_) => return EINVAL,
    }
    // C: s->sync_ctx.event = CreateEvent(NULL, FALSE, FALSE, NULL);
    // C: if (!s->sync_ctx.event) goto fail;
    hwctx.sync_ctx.event = Some(Arc::new(D3D12Event::new()));

    // C: DX_CHECK(ID3D12Device_CreateCommandQueue(device_hwctx->device, &queue_desc,
    // C:     &IID_ID3D12CommandQueue, (void **)&s->command_queue));
    match device.create_command_queue(&queue_desc) {
        Ok(queue) => hwctx.command_queue = Some(queue),
        Err(_) => return EINVAL,
    }
    // C: DX_CHECK(ID3D12Device_CreateCommandAllocator(device_hwctx->device, queue_desc.Type,
    // C:     &IID_ID3D12CommandAllocator, (void **)&s->command_allocator));
    match device.create_command_allocator(queue_desc.type_) {
        Ok(allocator) => hwctx.command_allocator = Some(allocator),
        Err(_) => return EINVAL,
    }
    // C: DX_CHECK(ID3D12Device_CreateCommandList(device_hwctx->device, 0, queue_desc.Type,
    // C:     s->command_allocator, NULL, &IID_ID3D12GraphicsCommandList, (void **)&s->command_list));
    let allocator = match hwctx.command_allocator.as_ref() {
        Some(a) => a.clone(),
        None => return EINVAL,
    };
    match device.create_command_list(0, queue_desc.type_, Some(&allocator), None) {
        Ok(list) => hwctx.command_list = Some(list),
        Err(_) => return EINVAL,
    }
    let command_list = match hwctx.command_list.as_ref() {
        Some(l) => l.clone(),
        None => return EINVAL,
    };
    let command_queue = match hwctx.command_queue.as_ref() {
        Some(q) => q.clone(),
        None => return EINVAL,
    };

    // C: DX_CHECK(ID3D12GraphicsCommandList_Close(s->command_list));
    if command_list.close().is_err() {
        return EINVAL;
    }
    // C: ID3D12CommandQueue_ExecuteCommandLists(s->command_queue, 1, (ID3D12CommandList **)&s->command_list);
    command_queue.execute_command_lists(&[command_list]);

    // C: return d3d12va_wait_queue_idle(&s->sync_ctx, s->command_queue);
    d3d12va_wait_queue_idle(&mut hwctx.sync_ctx, &command_queue)
}

// ======================================================================
// d3d12va_frames_uninit / d3d12va_frames_get_constraints
// ======================================================================

/// C `d3d12va_frames_uninit` (static).
pub fn d3d12va_frames_uninit(ctx: &mut AVHWFramesContext) {
    let mut hwctx = ctx
        .hwctx
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // C: D3D12VAFramesContext *s = ctx->hwctx;
    // C: AVD3D12VAFramesContext *hwctx = ctx->hwctx;  (same pointer: &s->p)
    // C: D3D12_OBJECT_RELEASE(s->sync_ctx.fence);
    hwctx.sync_ctx.fence = None;
    // C: if (s->sync_ctx.event) CloseHandle(s->sync_ctx.event);
    hwctx.sync_ctx.event = None;

    // C: D3D12_OBJECT_RELEASE(s->staging_download_buffer);
    hwctx.staging_download_buffer = None;
    // C: D3D12_OBJECT_RELEASE(s->staging_upload_buffer);
    hwctx.staging_upload_buffer = None;
    // C: D3D12_OBJECT_RELEASE(s->command_allocator);
    hwctx.command_allocator = None;
    // C: D3D12_OBJECT_RELEASE(s->command_list);
    hwctx.command_list = None;
    // C: D3D12_OBJECT_RELEASE(s->command_queue);
    hwctx.command_queue = None;

    // C: if (hwctx->texture_array) D3D12_OBJECT_RELEASE(hwctx->texture_array);
    hwctx.p.texture_array = None;
}

/// C `d3d12va_frames_get_constraints` (static).
pub fn d3d12va_frames_get_constraints(
    ctx: &mut AVHWDeviceContext,
    _hwconfig: Option<&[u8]>,
    constraints: &mut AVHWFramesConstraints,
) -> i32 {
    let device_hwctx = &ctx.hwctx;
    let device = match device_hwctx.device.as_ref() {
        Some(d) => d,
        // C dereferences device_hwctx->device unconditionally (it is set after
        // device_init); the safe port returns EINVAL instead of crashing.
        None => return EINVAL,
    };

    // C: constraints->valid_sw_formats = av_malloc_array(FF_ARRAY_ELEMS(supported_formats) + 1, ...);
    let mut valid_sw_formats: Vec<i32> = Vec::new();
    if valid_sw_formats
        .try_reserve_exact(SUPPORTED_FORMATS.len() + 1)
        .is_err()
    {
        return ENOMEM;
    }
    // C: for (int i = 0; i < FF_ARRAY_ELEMS(supported_formats); i++) {
    // C:     D3D12_FEATURE_DATA_FORMAT_SUPPORT format_support = { supported_formats[i].d3d_format };
    // C:     hr = ID3D12Device_CheckFeatureSupport(device_hwctx->device, D3D12_FEATURE_FORMAT_SUPPORT,
    // C:         &format_support, sizeof(format_support));
    // C:     if (SUCCEEDED(hr) && (format_support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D))
    // C:         constraints->valid_sw_formats[nb_sw_formats++] = supported_formats[i].pix_fmt;
    // C: }
    for &(d3d_format, pix_fmt) in SUPPORTED_FORMATS {
        let mut format_support = D3D12FeatureDataFormatSupport {
            format: d3d_format,
            ..Default::default()
        };
        if device
            .check_feature_support(D3D12_FEATURE_FORMAT_SUPPORT, &mut format_support)
            .is_ok()
            && format_support.support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D != 0
        {
            valid_sw_formats.push(pix_fmt);
        }
    }
    // C: constraints->valid_sw_formats[nb_sw_formats] = AV_PIX_FMT_NONE;
    valid_sw_formats.push(AV_PIX_FMT_NONE);
    constraints.valid_sw_formats = Some(valid_sw_formats);

    // C: constraints->valid_hw_formats = av_malloc_array(2, ...);
    let mut valid_hw_formats: Vec<i32> = Vec::new();
    if valid_hw_formats.try_reserve_exact(2).is_err() {
        return ENOMEM;
    }
    // C: constraints->valid_hw_formats[0] = AV_PIX_FMT_D3D12;
    // C: constraints->valid_hw_formats[1] = AV_PIX_FMT_NONE;
    valid_hw_formats.push(AV_PIX_FMT_D3D12);
    valid_hw_formats.push(AV_PIX_FMT_NONE);
    constraints.valid_hw_formats = Some(valid_hw_formats);

    0
}

// ======================================================================
// d3d12va_texture_array_init / d3d12va_frames_init
// ======================================================================

/// C `d3d12va_texture_array_init` (static).
///
/// The C signature takes the `AVHWFramesContext *`; the port takes the
/// already-locked frames context plus the fields the C body reads through
/// `ctx` (the Rust `Mutex` is the model's addition).
fn d3d12va_texture_array_init(
    hwctx: &mut D3D12VAFramesContext,
    device_hwctx: &AVD3D12VADeviceContext,
    width: i32,
    height: i32,
    initial_pool_size: i32,
) -> i32 {
    // C: D3D12_HEAP_PROPERTIES props = { .Type = D3D12_HEAP_TYPE_DEFAULT };
    let props = D3D12HeapProperties {
        type_: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // C: D3D12_RESOURCE_DESC desc = { ... .DepthOrArraySize = ctx->initial_pool_size ... };
    let desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        width: width as u64,
        height: height as u32,
        depth_or_array_size: initial_pool_size as u16,
        mip_levels: 1,
        format: hwctx.p.format,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: hwctx.p.resource_flags,
        ..Default::default()
    };

    // C: if (FAILED(ID3D12Device_CreateCommittedResource(device_hwctx->device, &props,
    // C:     hwctx->heap_flags, &desc, D3D12_RESOURCE_STATE_COMMON, NULL,
    // C:     &IID_ID3D12Resource, (void **)&hwctx->texture_array))) {
    // C:     av_log(ctx, AV_LOG_ERROR, "Could not create the texture array\n");
    // C:     return AVERROR(EINVAL);
    // C: }
    let device = match device_hwctx.device.as_ref() {
        Some(d) => d,
        None => return EINVAL,
    };
    match device.create_committed_resource(
        &props,
        hwctx.p.heap_flags,
        &desc,
        D3D12_RESOURCE_STATE_COMMON,
    ) {
        Ok(texture) => {
            hwctx.p.texture_array = Some(texture);
            0
        }
        Err(_) => {
            av_log(None, AV_LOG_ERROR, "Could not create the texture array\n");
            EINVAL
        }
    }
}

/// C `d3d12va_frames_init` (static).
pub fn d3d12va_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    let device = match ctx.device_ctx.as_ref() {
        Some(d) => d.clone(),
        None => return EINVAL,
    };
    let device_hwctx = &device.hwctx;
    let width = ctx.width;
    let height = ctx.height;
    let sw_format = ctx.sw_format;
    let initial_pool_size = ctx.initial_pool_size;
    let mut hwctx = ctx
        .hwctx
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // C: for (i = 0; i < FF_ARRAY_ELEMS(supported_formats); i++) {
    // C:     if (ctx->sw_format == supported_formats[i].pix_fmt) {
    // C:         if (hwctx->format != DXGI_FORMAT_UNKNOWN &&
    // C:             hwctx->format != supported_formats[i].d3d_format)
    // C:             av_log(ctx, AV_LOG_WARNING, "Incompatible DXGI format provided by user, will be overided\n");
    // C:         hwctx->format = supported_formats[i].d3d_format;
    // C:         break;
    // C:     }
    // C: }
    let mut format = None;
    for &(d3d_format, pix_fmt) in SUPPORTED_FORMATS {
        if sw_format == pix_fmt {
            if hwctx.p.format != DXGI_FORMAT_UNKNOWN && hwctx.p.format != d3d_format {
                av_log(
                    None,
                    AV_LOG_WARNING,
                    "Incompatible DXGI format provided by user, will be overided\n",
                );
            }
            format = Some(d3d_format);
            break;
        }
    }

    // C: if (i == FF_ARRAY_ELEMS(supported_formats)) {
    // C:     av_log(ctx, AV_LOG_ERROR, "Unsupported pixel format: %s\n",
    // C:            av_get_pix_fmt_name(ctx->sw_format));
    // C:     return AVERROR(EINVAL);
    // C: }
    let format = match format {
        Some(f) => f,
        None => {
            let name = av_pix_fmt_name(sw_format).unwrap_or("(null)");
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Unsupported pixel format: {}\n", name),
            );
            return EINVAL;
        }
    };
    hwctx.p.format = format;

    // C: hwctx->resource_flags |= device_hwctx->resource_flags;
    // C: hwctx->heap_flags     |= device_hwctx->heap_flags;
    hwctx.p.resource_flags |= device_hwctx.resource_flags;
    hwctx.p.heap_flags |= device_hwctx.heap_flags;

    // C: if (ctx->initial_pool_size > 0 && hwctx->flags & AV_D3D12VA_FRAME_FLAG_TEXTURE_ARRAY) {
    // C:     int err = d3d12va_texture_array_init(ctx);
    // C:     if (err < 0) return err;
    // C: }
    if initial_pool_size > 0 && hwctx.p.flags & d3d12va_frame_flags::TEXTURE_ARRAY != 0 {
        let err = d3d12va_texture_array_init(
            &mut hwctx,
            device_hwctx,
            width,
            height,
            initial_pool_size,
        );
        if err < 0 {
            return err;
        }
    }

    // C: ffhwframesctx(ctx)->pool_internal = av_buffer_pool_init2(sizeof(AVD3D12VAFrame),
    // C:     ctx, d3d12va_pool_alloc, NULL);
    // C: if (!ffhwframesctx(ctx)->pool_internal) return AVERROR(ENOMEM);
    let pool_opaque: Option<crate::buffer::AVBufferOpaque> = Some(Box::new(PoolOpaque {
        hwctx: ctx.hwctx.clone(),
        width,
        height,
        device: device.clone(),
        initial_pool_size,
    }));
    let alloc: crate::buffer::AVBufferPoolAlloc2 = d3d12va_pool_alloc;
    match av_buffer_pool_init2(
        core::mem::size_of::<AVD3D12VAFrame>(),
        pool_opaque,
        alloc,
        None,
    ) {
        Some(pool) => ctx.pool_internal = Some(pool),
        None => return ENOMEM,
    }

    0
}

// ======================================================================
// d3d12va_get_buffer / d3d12va_transfer_get_formats
// ======================================================================

/// C `d3d12va_get_buffer` (static).
///
/// The port additionally wires `frame.hw_frames_ctx` (C's generic
/// `av_hwframe_get_buffer()` does `frame->hw_frames_ctx = av_buffer_ref(hwframe_ref)`
/// immediately before calling `frames_get_buffer`) and stores the frame
/// descriptor in `AVFrame.opaque` (see the module docs).
pub fn d3d12va_get_buffer(ctx: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    // C: frame->buf[0] = av_buffer_pool_get(ctx->pool);
    let pool = match ctx.pool.as_ref() {
        Some(p) => p,
        // C: if (!frame->buf[0]) return AVERROR(ENOMEM);
        None => return ENOMEM,
    };
    let buf = match av_buffer_pool_get(pool) {
        Some(b) => b,
        None => return ENOMEM,
    };

    // C: AVD3D12VAFrame *f = (AVD3D12VAFrame *)frame->buf[0]->data;
    // The crate's buffer pool wraps the allocator's buffer and moves the
    // original opaque (the frame descriptor) into its internal PoolRelease,
    // so the descriptor is recovered with av_buffer_pool_buffer_get_opaque
    // (which unwraps the PoolRelease) rather than av_buffer_get_opaque.
    let desc = av_buffer_pool_buffer_get_opaque(&buf)
        .and_then(|o| o.downcast_ref::<AVD3D12VAFrame>())
        .cloned()
        .unwrap_or_default();

    // C: frame->buf[0] = ... (the pool buffer, bridged to the frame crate's AVBuffer)
    let frame_buf = FrameBuffer::from_bytes(buf.data());
    // C: frame->data[0] = frame->buf[0]->data;  (the AVD3D12VAFrame pointer;
    // modelled by frame.opaque — see the module docs).  The pool buffer
    // reference is kept alive so the pool cannot recycle the buffer while the
    // frame lives (C: the frame owns the AVBufferRef).
    frame.opaque = AVOpaque::new(AVD3D12VAFrameRef { desc, buf });
    frame.buf[0] = Some(frame_buf);
    // C: av_image_fill_arrays(frame->data, frame->linesize, NULL, ctx->sw_format,
    // C:     ctx->width, ctx->height, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    // C: if (ret < 0) return ret;
    let (linesizes, _offsets) = match av_image_fill_arrays(
        ctx.sw_format,
        ctx.width,
        ctx.height,
        D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    ) {
        Ok(v) => v,
        Err(e) => return e,
    };
    // C: the C data[4] is zeroed by av_image_fill_arrays' memset (src == NULL).
    frame.data_offset = [0; AV_NUM_DATA_POINTERS];
    for i in 0..4 {
        frame.linesize[i] = linesizes[i];
    }
    for i in 4..AV_NUM_DATA_POINTERS {
        frame.linesize[i] = 0;
    }

    // C: frame->format  = AV_PIX_FMT_D3D12;
    frame.format = AV_PIX_FMT_D3D12;
    // C: frame->width   = ctx->width;
    frame.width = ctx.width;
    // C: frame->height  = ctx->height;
    frame.height = ctx.height;

    // Generic av_hwframe_get_buffer(): frame->hw_frames_ctx = av_buffer_ref(hwframe_ref)
    frame.hw_frames_ctx = Some(FrameBuffer::from_bytes(&ctx.id.to_le_bytes()));

    0
}

/// C `d3d12va_transfer_get_formats` (static).
pub fn d3d12va_transfer_get_formats(
    ctx: &mut AVHWFramesContext,
    _dir: i32,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    // C: fmts = av_malloc_array(2, sizeof(*fmts));
    let mut fmts: Vec<i32> = Vec::new();
    if fmts.try_reserve_exact(2).is_err() {
        return ENOMEM;
    }
    // C: fmts[0] = ctx->sw_format;
    // C: fmts[1] = AV_PIX_FMT_NONE;
    fmts.push(ctx.sw_format);
    fmts.push(AV_PIX_FMT_NONE);

    // C: *formats = fmts;
    *formats = Some(fmts);
    0
}

// ======================================================================
// d3d12va_transfer_data
// ======================================================================

/// `frame->hw_frames_ctx->data != (uint8_t *)ctx` (C pointer comparison,
/// modelled by the context id stored in the frame's `hw_frames_ctx` buffer).
fn frame_matches_ctx(frame: &AVFrame, ctx_id: u64) -> bool {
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

/// Resolve the backing buffer + start offset + linesize of plane `i`
/// (C: `frame->data[i]` / `frame->buf[i]` / `frame->linesize[i]`).
fn frame_plane(frame: &AVFrame, i: usize) -> Option<(&FrameBuffer, usize, i32)> {
    let use_slot = if i < AV_NUM_DATA_POINTERS && frame.buf[i].is_some() {
        i
    } else if frame.nb_samples == 0 {
        0
    } else {
        i
    };
    let b = frame.buf[use_slot].as_ref()?;
    Some((b, frame.data_offset[i], frame.linesize[i]))
}

/// Mutable twin of [`frame_plane`] (C: `frame->data[i]` writable).
fn frame_plane_mut(frame: &mut AVFrame, i: usize) -> Option<(&mut [u8], usize, i32)> {
    let use_slot = if i < AV_NUM_DATA_POINTERS && frame.buf[i].is_some() {
        i
    } else if frame.nb_samples == 0 {
        0
    } else {
        i
    };
    let off = frame.data_offset[i];
    let ls = frame.linesize[i];
    let b = frame.buf[use_slot].as_mut()?;
    Some((b.make_mut(), off, ls))
}

/// Download copy: C `av_image_copy2(dst->data, dst->linesize, map_data, map_linesize, ...)`.
fn copy_frame_planes(
    dst: &mut AVFrame,
    src_buf: &[u8],
    src_offsets: &[usize; 4],
    src_linesizes: &[i32; 4],
    pix_fmt: i32,
    width: i32,
    height: i32,
) {
    let Some((planes_nb, pal)) = image_copy_planes_nb(pix_fmt) else {
        return;
    };
    if pal {
        // C: copy_plane(dst_data[0], ..., width, height);
        if let Some((db, doff, dls)) = frame_plane_mut(dst, 0) {
            image_copy_plane(
                db, doff, dls, src_buf, src_offsets[0], src_linesizes[0], width as usize, height,
            );
        }
        // C: memcpy(dst_data[1], src_data[1], 4*256);
        if let Some((db, _, _)) = frame_plane_mut(dst, 1) {
            let n = (4 * 256)
                .min(db.len())
                .min(src_buf.len().saturating_sub(src_offsets[1]));
            db[..n].copy_from_slice(&src_buf[src_offsets[1]..src_offsets[1] + n]);
        }
        return;
    }
    for i in 0..planes_nb {
        let Some((bwidth, ph)) = plane_geometry(pix_fmt, width, height, i) else {
            // C: av_log(NULL, AV_LOG_ERROR, "av_image_get_linesize failed\n"); return;
            av_log(None, AV_LOG_ERROR, "av_image_get_linesize failed\n");
            return;
        };
        let Some((db, doff, dls)) = frame_plane_mut(dst, i) else {
            continue;
        };
        image_copy_plane(
            db, doff, dls, src_buf, src_offsets[i], src_linesizes[i], bwidth, ph,
        );
    }
}

/// Upload copy: C `av_image_copy2(map_data, map_linesize, src->data, src->linesize, ...)`.
fn copy_frame_planes_into(
    dst_buf: &mut [u8],
    dst_offsets: &[usize; 4],
    dst_linesizes: &[i32; 4],
    src: &AVFrame,
    pix_fmt: i32,
    width: i32,
    height: i32,
) {
    let Some((planes_nb, pal)) = image_copy_planes_nb(pix_fmt) else {
        return;
    };
    if pal {
        // C: copy_plane(dst_data[0], ..., width, height);
        if let Some((sb, soff, sls)) = frame_plane(src, 0) {
            image_copy_plane(
                dst_buf, dst_offsets[0], dst_linesizes[0], sb.as_slice(), soff, sls, width as usize,
                height,
            );
        }
        // C: memcpy(dst_data[1], src_data[1], 4*256);
        if let Some((sb, soff, _)) = frame_plane(src, 1) {
            let sbuf = sb.as_slice();
            let n = (4 * 256)
                .min(sbuf.len().saturating_sub(soff))
                .min(dst_buf.len().saturating_sub(dst_offsets[1]));
            dst_buf[dst_offsets[1]..dst_offsets[1] + n].copy_from_slice(&sbuf[soff..soff + n]);
        }
        return;
    }
    for i in 0..planes_nb {
        let Some((bwidth, ph)) = plane_geometry(pix_fmt, width, height, i) else {
            av_log(None, AV_LOG_ERROR, "av_image_get_linesize failed\n");
            return;
        };
        let Some((sb, soff, sls)) = frame_plane(src, i) else {
            continue;
        };
        image_copy_plane(
            dst_buf, dst_offsets[i], dst_linesizes[i], sb.as_slice(), soff, sls, bwidth, ph,
        );
    }
}

/// C `d3d12va_transfer_data` (static, both `transfer_data_to` and
/// `transfer_data_from`).
pub fn d3d12va_transfer_data(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    // C: AVD3D12VADeviceContext *hwctx = ctx->device_ctx->hwctx;
    let device = match ctx.device_ctx.clone() {
        Some(d) => d,
        None => return EINVAL,
    };
    let device_hwctx = &device.hwctx;
    let sw_format = ctx.sw_format;
    let ctx_id = ctx.id;

    // C: int download = src->format == AV_PIX_FMT_D3D12;
    let download = src.format == AV_PIX_FMT_D3D12;
    // C: const AVFrame *frame = download ? src : dst;
    // C: const AVFrame *other = download ? dst : src;
    // (explicit reborrows: `dst` is still owned here and passed on below)
    let frame: &AVFrame = if download { src } else { &*dst };
    let other: &AVFrame = if download { &*dst } else { src };

    // C: AVD3D12VAFrame *f = (AVD3D12VAFrame *)frame->data[0];
    // C: ID3D12Resource *texture = (ID3D12Resource *)f->texture;
    let f = match frame.opaque.get::<AVD3D12VAFrameRef>() {
        Some(h) => h.desc.clone(),
        None => return EINVAL,
    };
    let texture = match f.texture.clone() {
        Some(t) => t,
        None => return EINVAL,
    };

    // C: if (frame->hw_frames_ctx->data != (uint8_t *)ctx || other->format != ctx->sw_format)
    // C:     return AVERROR(EINVAL);
    if !frame_matches_ctx(frame, ctx_id) || other.format != sw_format {
        return EINVAL;
    }

    // C: hwctx->lock(hwctx->lock_ctx);
    if let Some(lock) = device_hwctx.lock {
        lock(device_hwctx.lock_ctx.as_deref());
    }

    // C: the staging linesizes use frame->width (the hardware frame), not
    // ctx->width (the footprint dimensions below use ctx->width).
    let frame_width = frame.width;
    let ret = transfer_data_locked(
        ctx,
        device_hwctx,
        download,
        &f,
        &texture,
        frame_width,
        dst,
        src,
    );

    // C: hwctx->unlock(hwctx->lock_ctx);
    if let Some(unlock) = device_hwctx.unlock {
        unlock(device_hwctx.lock_ctx.as_deref());
    }
    ret
}

/// The locked body of `d3d12va_transfer_data` (C holds the device lock
/// across this whole region).
#[allow(clippy::too_many_arguments)]
fn transfer_data_locked(
    ctx: &mut AVHWFramesContext,
    device_hwctx: &AVD3D12VADeviceContext,
    download: bool,
    f: &AVD3D12VAFrame,
    texture: &Arc<dyn ID3D12Resource>,
    frame_width: i32,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    let width = ctx.width;
    let height = ctx.height;
    let sw_format = ctx.sw_format;
    let mut hwctx = ctx
        .hwctx
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // C: if (!s->command_queue) {
    // C:     ret = d3d12va_create_helper_objects(ctx);
    // C:     if (ret < 0) goto fail;
    // C: }
    if hwctx.command_queue.is_none() {
        let ret = d3d12va_create_helper_objects(&mut hwctx, device_hwctx, width, height);
        if ret < 0 {
            return ret;
        }
    }

    // C: AVD3D12VAFramesContext *frames_hwctx = &s->p;
    let d3d_format = hwctx.p.format;

    // C: for (int i = 0; i < 4; i++)
    // C:     linesizes[i] = FFALIGN(frame->width * (frames_hwctx->format != DXGI_FORMAT_NV12 ? 2 : 1),
    // C:                            D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let mut linesizes = [0i32; 4];
    for l in linesizes.iter_mut() {
        *l = ffalign_i32(
            frame_width.wrapping_mul(if d3d_format != DXGI_FORMAT_NV12 {
                2
            } else {
                1
            }),
            D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
        );
    }

    // C: D3D12_TEXTURE_COPY_LOCATION staging_y_location = { ... };
    let mut staging_y_location = D3D12TextureCopyLocation {
        type_: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        placed_footprint: D3D12PlacedSubresourceFootprint {
            offset: 0,
            footprint: D3D12SubresourceFootprint {
                format: if d3d_format != DXGI_FORMAT_NV12 {
                    DXGI_FORMAT_R16_UNORM
                } else {
                    DXGI_FORMAT_R8_UNORM
                },
                width: width as u32,
                height: height as u32,
                depth: 1,
                row_pitch: linesizes[0] as u32,
            },
        },
        ..Default::default()
    };
    // C: D3D12_TEXTURE_COPY_LOCATION staging_uv_location = { ... };
    let mut staging_uv_location = D3D12TextureCopyLocation {
        type_: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        placed_footprint: D3D12PlacedSubresourceFootprint {
            offset: hwctx.luma_component_size as u64,
            footprint: D3D12SubresourceFootprint {
                format: if d3d_format != DXGI_FORMAT_NV12 {
                    DXGI_FORMAT_R16G16_UNORM
                } else {
                    DXGI_FORMAT_R8G8_UNORM
                },
                width: (width >> 1) as u32,
                height: (height >> 1) as u32,
                depth: 1,
                row_pitch: linesizes[0] as u32,
            },
        },
        ..Default::default()
    };
    // C: D3D12_TEXTURE_COPY_LOCATION texture_y_location = { ... SubresourceIndex = 0 };
    // C: (upstream 9.1 hardcodes 0/1 and never uses f->subresource_index)
    let texture_y_location = D3D12TextureCopyLocation {
        p_resource: Some(texture.clone()),
        type_: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        subresource_index: 0,
        ..Default::default()
    };
    // C: D3D12_TEXTURE_COPY_LOCATION texture_uv_location = { ... SubresourceIndex = 1 };
    let texture_uv_location = D3D12TextureCopyLocation {
        p_resource: Some(texture.clone()),
        type_: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        subresource_index: 1,
        ..Default::default()
    };
    // C: D3D12_RESOURCE_BARRIER barrier = { ... };
    let mut barrier = D3D12ResourceBarrier {
        type_: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        transition: D3D12ResourceTransitionBarrier {
            p_resource: Some(texture.clone()),
            state_before: D3D12_RESOURCE_STATE_COMMON,
            state_after: if download {
                D3D12_RESOURCE_STATE_COPY_SOURCE
            } else {
                D3D12_RESOURCE_STATE_COPY_DEST
            },
            subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        },
    };

    let command_allocator = match hwctx.command_allocator.clone() {
        Some(a) => a,
        None => return EINVAL,
    };
    let command_list = match hwctx.command_list.clone() {
        Some(l) => l,
        None => return EINVAL,
    };
    let command_queue = match hwctx.command_queue.clone() {
        Some(q) => q,
        None => return EINVAL,
    };

    // C: DX_CHECK(ID3D12CommandAllocator_Reset(s->command_allocator));
    if command_allocator.reset().is_err() {
        return EINVAL;
    }
    // C: DX_CHECK(ID3D12GraphicsCommandList_Reset(s->command_list, s->command_allocator, NULL));
    if command_list
        .reset(Some(&command_allocator), None)
        .is_err()
    {
        return EINVAL;
    }

    if download {
        // C: if (!s->staging_download_buffer) {
        // C:     ret = d3d12va_create_staging_buffer_resource(ctx, D3D12_RESOURCE_STATE_COPY_DEST,
        // C:                                                  &s->staging_download_buffer, 1);
        // C:     if (ret < 0) { goto fail; }
        // C: }
        if hwctx.staging_download_buffer.is_none() {
            match d3d12va_create_staging_buffer_resource(
                &hwctx,
                device_hwctx,
                D3D12_RESOURCE_STATE_COPY_DEST,
                true,
            ) {
                Ok(resource) => hwctx.staging_download_buffer = Some(resource),
                Err(e) => return e,
            }
        }
        let staging = match hwctx.staging_download_buffer.clone() {
            Some(s) => s,
            None => return EINVAL,
        };

        // C: staging_y_location.pResource = staging_uv_location.pResource = s->staging_download_buffer;
        staging_y_location.p_resource = Some(staging.clone());
        staging_uv_location.p_resource = Some(staging.clone());

        // C: ID3D12GraphicsCommandList_ResourceBarrier(s->command_list, 1, &barrier);
        command_list.resource_barrier(&[barrier.clone()]);
        // C: ID3D12GraphicsCommandList_CopyTextureRegion(s->command_list,
        // C:     &staging_y_location, 0, 0, 0, &texture_y_location, NULL);
        command_list.copy_texture_region(&staging_y_location, 0, 0, 0, &texture_y_location, None);
        // C: ID3D12GraphicsCommandList_CopyTextureRegion(s->command_list,
        // C:     &staging_uv_location, 0, 0, 0, &texture_uv_location, NULL);
        command_list.copy_texture_region(&staging_uv_location, 0, 0, 0, &texture_uv_location, None);

        // C: barrier.Transition.StateBefore = barrier.Transition.StateAfter;
        // C: barrier.Transition.StateAfter  = D3D12_RESOURCE_STATE_COMMON;
        // C: ID3D12GraphicsCommandList_ResourceBarrier(s->command_list, 1, &barrier);
        barrier.transition.state_before = barrier.transition.state_after;
        barrier.transition.state_after = D3D12_RESOURCE_STATE_COMMON;
        command_list.resource_barrier(&[barrier.clone()]);

        // C: DX_CHECK(ID3D12GraphicsCommandList_Close(s->command_list));
        if command_list.close().is_err() {
            return EINVAL;
        }
        // C: DX_CHECK(ID3D12CommandQueue_Wait(s->command_queue, f->sync_ctx.fence, f->sync_ctx.fence_value));
        let frame_fence = match f.sync_ctx.fence.clone() {
            Some(fence) => fence,
            None => return EINVAL,
        };
        if command_queue
            .wait(&frame_fence, f.sync_ctx.fence_value)
            .is_err()
        {
            return EINVAL;
        }
        // C: ID3D12CommandQueue_ExecuteCommandLists(s->command_queue, 1, (ID3D12CommandList **)&s->command_list);
        command_queue.execute_command_lists(&[command_list]);
        // C: ret = d3d12va_wait_queue_idle(&s->sync_ctx, s->command_queue);
        // C: if (ret < 0) goto fail;
        let ret = d3d12va_wait_queue_idle(&mut hwctx.sync_ctx, &command_queue);
        if ret < 0 {
            return ret;
        }

        // C: DX_CHECK(ID3D12Resource_Map(s->staging_download_buffer, 0, NULL, (void **)&mapped_data));
        let mapped = match staging.map(0) {
            Ok(m) => m,
            Err(_) => return EINVAL,
        };
        // C: av_image_fill_pointers(data, ctx->sw_format, ctx->height, mapped_data, linesizes);
        let (data_offsets, _total) = match av_image_fill_pointers(sw_format, height, &linesizes) {
            Ok(v) => v,
            Err(e) => return e,
        };
        // C: av_image_copy2(dst->data, dst->linesize, data, linesizes,
        // C:                 ctx->sw_format, ctx->width, ctx->height);
        {
            let data = mapped.lock().unwrap_or_else(|e| e.into_inner());
            copy_frame_planes(
                dst,
                data.as_slice(),
                &data_offsets,
                &linesizes,
                sw_format,
                width,
                height,
            );
        }
        // C: ID3D12Resource_Unmap(s->staging_download_buffer, 0, NULL);
        staging.unmap(0);
    } else {
        // C: if (!s->staging_upload_buffer) {
        // C:     ret = d3d12va_create_staging_buffer_resource(ctx, D3D12_RESOURCE_STATE_GENERIC_READ,
        // C:                                                  &s->staging_upload_buffer, 0);
        // C:     if (ret < 0) { goto fail; }
        // C: }
        if hwctx.staging_upload_buffer.is_none() {
            match d3d12va_create_staging_buffer_resource(
                &hwctx,
                device_hwctx,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                false,
            ) {
                Ok(resource) => hwctx.staging_upload_buffer = Some(resource),
                Err(e) => return e,
            }
        }
        let staging = match hwctx.staging_upload_buffer.clone() {
            Some(s) => s,
            None => return EINVAL,
        };

        // C: staging_y_location.pResource = staging_uv_location.pResource = s->staging_upload_buffer;
        staging_y_location.p_resource = Some(staging.clone());
        staging_uv_location.p_resource = Some(staging.clone());

        // C: DX_CHECK(ID3D12Resource_Map(s->staging_upload_buffer, 0, NULL, (void **)&mapped_data));
        let mapped = match staging.map(0) {
            Ok(m) => m,
            Err(_) => return EINVAL,
        };
        // C: av_image_fill_pointers(data, ctx->sw_format, ctx->height, mapped_data, linesizes);
        let (data_offsets, _total) = match av_image_fill_pointers(sw_format, height, &linesizes) {
            Ok(v) => v,
            Err(e) => return e,
        };
        // C: av_image_copy2(data, linesizes, src->data, src->linesize,
        // C:                 ctx->sw_format, ctx->width, ctx->height);
        {
            let mut data = mapped.lock().unwrap_or_else(|e| e.into_inner());
            copy_frame_planes_into(
                data.as_mut_slice(),
                &data_offsets,
                &linesizes,
                src,
                sw_format,
                width,
                height,
            );
        }
        // C: ID3D12Resource_Unmap(s->staging_upload_buffer, 0, NULL);
        staging.unmap(0);

        // C: ID3D12GraphicsCommandList_ResourceBarrier(s->command_list, 1, &barrier);
        command_list.resource_barrier(&[barrier.clone()]);
        // C: ID3D12GraphicsCommandList_CopyTextureRegion(s->command_list,
        // C:     &texture_y_location, 0, 0, 0, &staging_y_location, NULL);
        command_list.copy_texture_region(&texture_y_location, 0, 0, 0, &staging_y_location, None);
        // C: ID3D12GraphicsCommandList_CopyTextureRegion(s->command_list,
        // C:     &texture_uv_location, 0, 0, 0, &staging_uv_location, NULL);
        command_list.copy_texture_region(&texture_uv_location, 0, 0, 0, &staging_uv_location, None);

        // C: barrier.Transition.StateBefore = barrier.Transition.StateAfter;
        // C: barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
        // C: ID3D12GraphicsCommandList_ResourceBarrier(s->command_list, 1, &barrier);
        barrier.transition.state_before = barrier.transition.state_after;
        barrier.transition.state_after = D3D12_RESOURCE_STATE_COMMON;
        command_list.resource_barrier(&[barrier]);

        // C: DX_CHECK(ID3D12GraphicsCommandList_Close(s->command_list));
        if command_list.close().is_err() {
            return EINVAL;
        }
        // C: ID3D12CommandQueue_ExecuteCommandLists(s->command_queue, 1, (ID3D12CommandList **)&s->command_list);
        command_queue.execute_command_lists(&[command_list]);
        // C: ret = d3d12va_wait_queue_idle(&s->sync_ctx, s->command_queue);
        // C: if (ret < 0) goto fail;
        let ret = d3d12va_wait_queue_idle(&mut hwctx.sync_ctx, &command_queue);
        if ret < 0 {
            return ret;
        }
    }

    0
}

// ======================================================================
// d3d12va_load_functions / d3d12va_device_free / d3d12va_device_init /
// d3d12va_device_uninit / d3d12va_device_create
// ======================================================================

/// C `d3d12va_load_functions` (static).
///
/// Safe-Rust model: the process-global [`FnTable`] (installed by
/// [`set_d3d12_functions`]) stands in for the `dlopen`/`GetProcAddress`
/// results; the per-device `d3d12lib` / `dxgilib` `HANDLE`s are not kept
/// (C loads the DLLs once and never unloads them before process exit).
fn d3d12va_load_functions(_hwdev: &mut AVHWDeviceContext) -> i32 {
    match load_functions() {
        Some(_) => 0,
        None => {
            av_log(
                None,
                AV_LOG_ERROR,
                "Failed to load D3D12 library or its functions\n",
            );
            AVERROR_UNKNOWN
        }
    }
}

/// C `d3d12va_device_free` (static).
fn d3d12va_device_free(hwdev: &mut AVHWDeviceContext) {
    // C: D3D12VADevicePriv *priv = hwdev->hwctx;
    // C: AVD3D12VADeviceContext *ctx = &priv->p;
    // C: D3D12_OBJECT_RELEASE(ctx->device);
    hwdev.hwctx.device = None;
    // C: if (priv->d3d12lib) dlclose(priv->d3d12lib);
    // C: if (priv->dxgilib) dlclose(priv->dxgilib);
    // (modelled by the process-global FnTable; nothing to close)
}

/// C `d3d12va_device_init` (static).
pub fn d3d12va_device_init(hwdev: &mut AVHWDeviceContext) -> i32 {
    let device_hwctx = &mut hwdev.hwctx;

    // C: if (!ctx->lock) {
    // C:     ctx->lock_ctx = CreateMutex(NULL, 0, NULL);
    // C:     if (ctx->lock_ctx == INVALID_HANDLE_VALUE) {
    // C:         av_log(NULL, AV_LOG_ERROR, "Failed to create a mutex\n");
    // C:         return AVERROR(EINVAL);
    // C:     }
    // C:     ctx->lock   = d3d12va_default_lock;
    // C:     ctx->unlock = d3d12va_default_unlock;
    // C: }
    // (CreateMutex actually returns NULL on failure — the C check is dead
    // code; the port's recursive mutex is infallible.)
    if device_hwctx.lock.is_none() {
        device_hwctx.lock_ctx = Some(Box::new(D3D12VALockCtx::new()));
        device_hwctx.lock = Some(d3d12va_default_lock);
        device_hwctx.unlock = Some(d3d12va_default_unlock);
    }

    // C: if (!ctx->video_device)
    // C:     DX_CHECK(ID3D12Device_QueryInterface(ctx->device, &IID_ID3D12VideoDevice, (void **)&ctx->video_device));
    // C: return 0;
    // C: fail:
    // C: return AVERROR(EINVAL);
    if device_hwctx.video_device.is_none() {
        let video_device = match device_hwctx.device.as_ref() {
            Some(d) => d.query_video_device(),
            None => Err(E_INVALIDARG),
        };
        match video_device {
            Ok(v) => device_hwctx.video_device = Some(v),
            Err(_) => return EINVAL,
        }
    }

    0
}

/// C `d3d12va_device_uninit` (static).
#[allow(unpredictable_function_pointer_comparisons)] // C compares the lock fn pointer
pub fn d3d12va_device_uninit(hwdev: &mut AVHWDeviceContext) {
    let device_hwctx = &mut hwdev.hwctx;

    // C: D3D12_OBJECT_RELEASE(device_hwctx->video_device);
    device_hwctx.video_device = None;

    // C: if (device_hwctx->lock == d3d12va_default_lock) {
    // C:     CloseHandle(device_hwctx->lock_ctx);
    // C:     device_hwctx->lock_ctx = INVALID_HANDLE_VALUE;
    // C:     device_hwctx->lock = NULL;
    // C: }
    // (unlock is deliberately left set, as in C.)
    if device_hwctx.lock == Some(d3d12va_default_lock) {
        device_hwctx.lock_ctx = None;
        device_hwctx.lock = None;
    }
}

/// C `d3d12va_device_create` (static).
pub fn d3d12va_device_create(
    ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    // C: HRESULT hr;
    // C: UINT create_flags = 0;
    // C: IDXGIAdapter *pAdapter = NULL;
    let mut create_flags: u32 = 0;
    let mut p_adapter: Option<Arc<dyn IDXGIAdapter2>> = None;

    // C: int ret;
    // C: int is_debug = !!av_dict_get(opts, "debug", NULL, 0);
    let is_debug = av_dict_get(opts, "debug", None, 0).is_some();

    // C: hwdev->free = d3d12va_device_free;
    ctx.free = Some(d3d12va_device_free);

    // C: ret = d3d12va_load_functions(hwdev);
    // C: if (ret < 0) return ret;
    let ret = d3d12va_load_functions(ctx);
    if ret < 0 {
        return ret;
    }
    let functions = match load_functions() {
        Some(f) => f.clone(),
        None => return AVERROR_UNKNOWN,
    };

    let device_hwctx = &mut ctx.hwctx;

    // C: if (is_debug) {
    // C:     ID3D12Debug *pDebug;
    // C:     if (priv->get_debug_interface && SUCCEEDED(priv->get_debug_interface(&IID_ID3D12Debug, (void **)&pDebug))) {
    // C:         create_flags |= DXGI_CREATE_FACTORY_DEBUG;
    // C:         ID3D12Debug_EnableDebugLayer(pDebug);
    // C:         D3D12_OBJECT_RELEASE(pDebug);
    // C:         av_log(hwdev, AV_LOG_INFO, "D3D12 debug layer is enabled!\n");
    // C:     }
    // C: }
    if is_debug {
        match (functions.get_debug_interface)(IID_ID3D12Debug) {
            Ok(debug) => {
                create_flags |= DXGI_CREATE_FACTORY_DEBUG;
                debug.enable_debug_layer();
                av_log(None, AV_LOG_INFO, "D3D12 debug layer is enabled!\n");
            }
            Err(_) => {}
        }
    }

    // C: if (!ctx->device) {
    if device_hwctx.device.is_none() {
        // C:     IDXGIFactory2 *pDXGIFactory = NULL;
        // C:     hr = priv->create_dxgi_factory2(create_flags, &IID_IDXGIFactory2, (void **)&pDXGIFactory);
        // C:     if (SUCCEEDED(hr)) {
        // C:         int adapter = device ? atoi(device) : 0;
        // C:         if (FAILED(IDXGIFactory2_EnumAdapters(pDXGIFactory, adapter, &pAdapter)))
        // C:             pAdapter = NULL;
        // C:         IDXGIFactory2_Release(pDXGIFactory);
        // C:     }
        if let Ok(factory) = (functions.create_dxgi_factory2)(create_flags, IID_IDXGIFactory2) {
            // C atoi: stops at the first non-digit, 0 on failure.
            let adapter = match device {
                Some(d) => {
                    let (v, _) = c_strtol(d, 10);
                    v as i32
                }
                None => 0,
            };
            // C: the int adapter is passed as UINT (negative wraps).
            if let Ok(a) = factory.enum_adapters(adapter as u32) {
                p_adapter = Some(a);
            }
        }

        // C:     if (pAdapter) {
        // C:         DXGI_ADAPTER_DESC desc;
        // C:         hr = IDXGIAdapter2_GetDesc(pAdapter, &desc);
        // C:         if (!FAILED(hr)) {
        // C:             av_log(hwdev, AV_LOG_INFO, "Using device %04x:%04x (%ls).\n",
        // C:                    desc.VendorId, desc.DeviceId, desc.Description);
        // C:         }
        // C:     }
        if let Some(adapter) = p_adapter.as_ref() {
            if let Ok(desc) = adapter.get_desc() {
                av_log(
                    None,
                    AV_LOG_INFO,
                    &format!(
                        "Using device {:04x}:{:04x} ({}).\n",
                        desc.vendor_id, desc.device_id, desc.description
                    ),
                );
            }
        }

        // C:     hr = priv->create_device((IUnknown *)pAdapter, D3D_FEATURE_LEVEL_12_0,
        // C:         &IID_ID3D12Device, (void **)&ctx->device);
        // C:     D3D12_OBJECT_RELEASE(pAdapter);
        // C:     if (FAILED(hr)) {
        // C:         av_log(hwdev, AV_LOG_ERROR, "Failed to create Direct 3D 12 device (%lx)\n", (long)hr);
        // C:         return AVERROR_UNKNOWN;
        // C:     }
        // C: }
        let created = (functions.create_device)(p_adapter.clone(), D3D_FEATURE_LEVEL_12_0);
        drop(p_adapter.take()); // D3D12_OBJECT_RELEASE(pAdapter)
        match created {
            Ok(d) => device_hwctx.device = Some(d),
            Err(hr) => {
                // C: (long)hr sign-extends the i32 to 64 bits, then %lx prints
                // the two's complement (e.g. 0x80004005 -> ffffffff80004005).
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("Failed to create Direct 3D 12 device ({:x})\n", (hr as i64) as u64),
                );
                return AVERROR_UNKNOWN;
            }
        }
    }

    // C: if (av_dict_get(opts, "UAV", NULL, 0))
    // C:     ctx->resource_flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if av_dict_get(opts, "UAV", None, 0).is_some() {
        device_hwctx.resource_flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }
    // C: if (av_dict_get(opts, "RTV", NULL, 0))
    // C:     ctx->resource_flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    if av_dict_get(opts, "RTV", None, 0).is_some() {
        device_hwctx.resource_flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    }
    // C: if (av_dict_get(opts, "SHARED", NULL, 0))
    // C:     ctx->heap_flags |= D3D12_HEAP_FLAG_SHARED;
    if av_dict_get(opts, "SHARED", None, 0).is_some() {
        device_hwctx.heap_flags |= D3D12_HEAP_FLAG_SHARED;
    }

    0
}

// ======================================================================
// Generic-layer wiring helpers (stand-ins for av_hwframe_ctx_init /
// av_hwframe_get_buffer, which live in the not-yet-ported hwcontext.c)
// ======================================================================

/// The `av_hwframe_ctx_init()` pool wiring for this backend:
/// `if (ctxi->pool_internal && !ctx->pool) ctx->pool = ctxi->pool_internal;`.
///
/// The generic `av_hwframe_ctx_init()` also validates `format` against
/// `HWContextType.pix_fmts` and the dimensions; those checks are part of the
/// generic port.  This helper only performs the pool adoption.
pub fn d3d12va_frames_ctx_wire_pool(ctx: &mut AVHWFramesContext) {
    if ctx.pool.is_none() {
        if let Some(pool) = ctx.pool_internal.take() {
            ctx.pool = Some(pool);
        }
    }
}

// ======================================================================
// const HWContextType ff_hwcontext_type_d3d12va
// ======================================================================

/// `const HWContextType ff_hwcontext_type_d3d12va` (hwcontext_d3d12va.c).
pub const FF_HWCONTEXT_TYPE_D3D12VA: HWContextType = HWContextType {
    type_: hwdevice_type::D3D12VA,
    name: "D3D12VA",
    pix_fmts: &[AV_PIX_FMT_D3D12, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<AVD3D12VADeviceContext>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: core::mem::size_of::<D3D12VAFramesContext>(),
    device_create: Some(d3d12va_device_create),
    device_derive: None,
    device_init: Some(d3d12va_device_init),
    device_uninit: Some(d3d12va_device_uninit),
    frames_get_constraints: Some(d3d12va_frames_get_constraints),
    frames_init: Some(d3d12va_frames_init),
    frames_uninit: Some(d3d12va_frames_uninit),
    frames_get_buffer: Some(d3d12va_get_buffer),
    transfer_buffer_alloc: None,
    transfer_get_formats: Some(d3d12va_transfer_get_formats),
    transfer_data_to: Some(d3d12va_transfer_data),
    transfer_data_from: Some(d3d12va_transfer_data),
    map_to: None,
    map_from: None,
    frames_derive_to: None,
    frames_derive_from: None,
};

// ======================================================================
// software — CPU-backed reference model of the COM interfaces
// ======================================================================

/// CPU-backed reference model of the D3D12/DXGI interfaces used by this
/// module.  It backs the COM traits with plain CPU memory so the hwcontext
/// logic (constraints, pooling, staging-buffer transfer, fence/event sync,
/// device creation) can be exercised without a GPU, and serves as the
/// reference for the `rustmpeg-ffi` implementation.
///
/// This is **not** a real Direct3D 12 implementation: resource creation
/// allocates byte buffers, `Map` hands them out, `CopyTextureRegion` copies
/// bytes row by row, fences complete synchronously and command lists execute
/// at recording time.  Texture rows use ROW_MAJOR layout with
/// `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` (256-byte) pitch.
pub mod software {
    use super::*;

    /// One CPU-backed subresource plane (C: a `D3D12_RESOURCE_DESC` texture
    /// subresource).
    struct SoftwarePlane {
        data: Arc<Mutex<Vec<u8>>>,
        pitch: u32,
        row_bytes: usize,
        height: u32,
    }

    /// One CPU-backed `ID3D12Resource`.
    pub struct SoftwareResource {
        desc: D3D12ResourceDesc,
        heap_type: u32,
        heap_flags: u32,
        /// Buffer resources (C: `D3D12_RESOURCE_DIMENSION_BUFFER`).
        buffer: Option<Arc<Mutex<Vec<u8>>>>,
        /// Texture resources, one entry per subresource in
        /// `D3D12CalcSubresource` order.
        planes: Vec<SoftwarePlane>,
    }

    impl SoftwareResource {
        /// The resource description.
        #[must_use]
        pub fn desc(&self) -> &D3D12ResourceDesc {
            &self.desc
        }

        /// The heap type the resource was created with.
        #[must_use]
        pub fn heap_type(&self) -> u32 {
            self.heap_type
        }

        /// The heap flags the resource was created with.
        #[must_use]
        pub fn heap_flags(&self) -> u32 {
            self.heap_flags
        }

        /// The backing store of a buffer resource (test inspection).
        #[must_use]
        pub fn buffer(&self) -> Option<Arc<Mutex<Vec<u8>>>> {
            self.buffer.clone()
        }

        /// The backing store of texture subresource `i` (test inspection).
        #[must_use]
        pub fn plane(&self, i: usize) -> Option<Arc<Mutex<Vec<u8>>>> {
            self.planes.get(i).map(|p| p.data.clone())
        }

        /// Number of texture subresources.
        #[must_use]
        pub fn plane_count(&self) -> usize {
            self.planes.len()
        }
    }

    impl ID3D12Resource for SoftwareResource {
        fn map(&self, subresource: u32) -> Result<Arc<Mutex<Vec<u8>>>, HRESULT> {
            // C: ID3D12Resource_Map — only buffers are mappable (textures are
            // GPU-only in D3D12; this backend only maps staging buffers).
            match (&self.buffer, subresource) {
                (Some(buf), 0) => Ok(buf.clone()),
                _ => Err(E_INVALIDARG),
            }
        }

        fn unmap(&self, _subresource: u32) {}

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    /// `D3D12CalcSubresource(mip, array, plane, mip_levels, array_size)`
    /// = `mip + array*mipLevels + plane*mipLevels*arraySize` (the subresource
    /// index of a texture array; kept public as the model's ordering helper).
    #[must_use]
    pub fn calc_subresource(mip: u32, array: u32, plane: u32, mip_levels: u32, array_size: u32) -> u32 {
        mip + array * mip_levels + plane * mip_levels * array_size
    }

    /// Number of planes of a supported texture format (NV12/P010/P016 = 2).
    fn format_plane_count(format: DxgiFormat) -> Option<u32> {
        match format {
            DXGI_FORMAT_NV12 | DXGI_FORMAT_P010 | DXGI_FORMAT_P016 => Some(2),
            _ => None,
        }
    }

    /// `(row_bytes, pitch, height)` of `plane` of `format` at `width`x`height`.
    fn plane_info(
        format: DxgiFormat,
        width: u32,
        height: u32,
        plane: u32,
    ) -> Option<(usize, u32, u32)> {
        let align = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as u32;
        let pitch = |row_bytes: u32| row_bytes.div_ceil(align) * align;
        match format {
            DXGI_FORMAT_NV12 => match plane {
                0 => Some((width as usize, pitch(width), height)),
                1 => {
                    let row = (width / 2) * 2;
                    Some((row as usize, pitch(row), (height + 1) / 2))
                }
                _ => None,
            },
            DXGI_FORMAT_P010 | DXGI_FORMAT_P016 => match plane {
                0 => Some((width as usize * 2, pitch(width * 2), height)),
                1 => {
                    let row = (width / 2) * 4;
                    Some((row as usize, pitch(row), (height + 1) / 2))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Bytes per pixel of a footprint format (the copy width unit).
    fn format_bytes_per_pixel(format: DxgiFormat) -> Option<usize> {
        match format {
            DXGI_FORMAT_R8_UNORM => Some(1),
            DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_R8G8_UNORM => Some(2),
            DXGI_FORMAT_R16G16_UNORM => Some(4),
            _ => None,
        }
    }

    impl SoftwareResource {
        /// `ID3D12Device_CreateCommittedResource` (software): allocate the
        /// CPU backing store.
        fn new(
            desc: &D3D12ResourceDesc,
            heap_type: u32,
            heap_flags: u32,
        ) -> Result<Self, HRESULT> {
            match desc.dimension {
                D3D12_RESOURCE_DIMENSION_BUFFER => {
                    let size = usize::try_from(desc.width).map_err(|_| E_INVALIDARG)?;
                    Ok(Self {
                        desc: *desc,
                        heap_type,
                        heap_flags,
                        buffer: Some(Arc::new(Mutex::new(vec![0u8; size]))),
                        planes: Vec::new(),
                    })
                }
                D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                    let plane_count = format_plane_count(desc.format).ok_or(E_INVALIDARG)?;
                    let array_size = desc.depth_or_array_size.max(1) as u32;
                    let mip_levels = desc.mip_levels.max(1) as u32;
                    let mut planes = Vec::new();
                    for plane in 0..plane_count {
                        for _ in 0..array_size {
                            for mip in 0..mip_levels {
                                let mip_width = mip_dimension(
                                    u32::try_from(desc.width).unwrap_or(u32::MAX),
                                    mip,
                                );
                                let mip_height = mip_dimension(desc.height, mip);
                                let (row_bytes, pitch, ph) =
                                    plane_info(desc.format, mip_width, mip_height, plane)
                                        .ok_or(E_INVALIDARG)?;
                                let size = (pitch as usize).saturating_mul(ph as usize);
                                planes.push(SoftwarePlane {
                                    data: Arc::new(Mutex::new(vec![0u8; size])),
                                    pitch,
                                    row_bytes,
                                    height: ph,
                                });
                            }
                        }
                    }
                    Ok(Self {
                        desc: *desc,
                        heap_type,
                        heap_flags,
                        buffer: None,
                        planes,
                    })
                }
                _ => Err(E_INVALIDARG),
            }
        }
    }

    /// `max(1, dimension >> mip)`.
    fn mip_dimension(dimension: u32, mip: u32) -> u32 {
        if mip >= 32 {
            1
        } else {
            (dimension >> mip).max(1)
        }
    }

    /// A CPU-backed `ID3D12Fence`: `Signal` completes synchronously (the
    /// model's GPU is instantaneous), pending `SetEventOnCompletion` events
    /// fire when the value is reached.
    pub struct SoftwareFence {
        completed_value: AtomicU64,
        pending: Mutex<Vec<(u64, Arc<D3D12Event>)>>,
    }

    impl SoftwareFence {
        /// `ID3D12Device_CreateFence(initial_value, ...)`.
        #[must_use]
        pub fn new(initial_value: u64) -> Self {
            Self {
                completed_value: AtomicU64::new(initial_value),
                pending: Mutex::new(Vec::new()),
            }
        }

        /// The model's `ID3D12CommandQueue_Signal`.
        pub fn signal(&self, value: u64) {
            self.completed_value.store(value, Ordering::SeqCst);
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let mut remaining = Vec::new();
            for (v, event) in pending.drain(..) {
                if v <= value {
                    event.set();
                } else {
                    remaining.push((v, event));
                }
            }
            *pending = remaining;
        }
    }

    impl ID3D12Fence for SoftwareFence {
        fn get_completed_value(&self) -> u64 {
            self.completed_value.load(Ordering::SeqCst)
        }

        fn set_event_on_completion(
            &self,
            value: u64,
            event: &Arc<D3D12Event>,
        ) -> Result<(), HRESULT> {
            if self.get_completed_value() >= value {
                event.set();
            } else {
                self.pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((value, event.clone()));
            }
            Ok(())
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    /// A CPU-backed `ID3D12CommandAllocator` (Reset is a no-op).
    pub struct SoftwareCommandAllocator;

    impl ID3D12CommandAllocator for SoftwareCommandAllocator {
        fn reset(&self) -> Result<(), HRESULT> {
            Ok(())
        }
    }

    /// A CPU-backed `ID3D12GraphicsCommandList`.  Commands execute
    /// synchronously at recording time (see the module docs).
    pub struct SoftwareCommandList;

    impl ID3D12CommandList for SoftwareCommandList {}

    impl ID3D12GraphicsCommandList for SoftwareCommandList {
        fn reset(
            &self,
            _command_allocator: Option<&Arc<dyn ID3D12CommandAllocator>>,
            _initial_state: Option<&Arc<dyn ID3D12Resource>>,
        ) -> Result<(), HRESULT> {
            Ok(())
        }

        fn close(&self) -> Result<(), HRESULT> {
            Ok(())
        }

        fn resource_barrier(&self, _barriers: &[D3D12ResourceBarrier]) {
            // The model has a single memory space; state transitions are no-ops.
        }

        fn copy_texture_region(
            &self,
            dst: &D3D12TextureCopyLocation,
            _dst_x: u32,
            _dst_y: u32,
            _dst_z: u32,
            src: &D3D12TextureCopyLocation,
            _src_box: Option<&D3D12Box>,
        ) {
            // C passes NULL for the source box: copy the whole source region.
            let Some(src_region) = resolve_copy_region(src) else {
                return;
            };
            let Some(dst_region) = resolve_copy_region(dst) else {
                return;
            };
            copy_regions(&src_region, &dst_region);
        }
    }

    /// A resolved copy region: the backing store plus the row layout.
    struct CopyRegion {
        data: Arc<Mutex<Vec<u8>>>,
        offset: usize,
        pitch: usize,
        row_bytes: usize,
        height: usize,
    }

    fn resolve_copy_region(loc: &D3D12TextureCopyLocation) -> Option<CopyRegion> {
        let res = loc
            .p_resource
            .as_ref()?
            .as_any()
            .downcast_ref::<SoftwareResource>()?;
        match loc.type_ {
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX => {
                let plane = res.planes.get(loc.subresource_index as usize)?;
                Some(CopyRegion {
                    data: plane.data.clone(),
                    offset: 0,
                    pitch: plane.pitch as usize,
                    row_bytes: plane.row_bytes,
                    height: plane.height as usize,
                })
            }
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT => {
                let buf = res.buffer.as_ref()?;
                let fp = &loc.placed_footprint;
                let bpp = format_bytes_per_pixel(fp.footprint.format)?;
                Some(CopyRegion {
                    data: buf.clone(),
                    offset: fp.offset as usize,
                    pitch: fp.footprint.row_pitch as usize,
                    row_bytes: fp.footprint.width as usize * bpp,
                    height: fp.footprint.height as usize,
                })
            }
            _ => None,
        }
    }

    /// Row-by-row copy between two resolved regions (the meaningful bytes
    /// per row are `min(src, dst)`; the pitches are honoured).
    fn copy_regions(src: &CopyRegion, dst: &CopyRegion) {
        let row_bytes = src.row_bytes.min(dst.row_bytes);
        let height = src.height.min(dst.height);
        if row_bytes == 0 || height == 0 {
            return;
        }
        // Read the source rows tight into a temporary (the source and
        // destination may share a resource; D3D12 forbids overlapping
        // copies but the model stays correct regardless).
        let mut tmp = vec![0u8; row_bytes * height];
        {
            let src_data = src.data.lock().unwrap_or_else(|e| e.into_inner());
            for y in 0..height {
                let s = src.offset + y * src.pitch;
                if s + row_bytes <= src_data.len() {
                    tmp[y * row_bytes..(y + 1) * row_bytes]
                        .copy_from_slice(&src_data[s..s + row_bytes]);
                }
            }
        }
        {
            let mut dst_data = dst.data.lock().unwrap_or_else(|e| e.into_inner());
            for y in 0..height {
                let d = dst.offset + y * dst.pitch;
                if d + row_bytes <= dst_data.len() {
                    dst_data[d..d + row_bytes]
                        .copy_from_slice(&tmp[y * row_bytes..(y + 1) * row_bytes]);
                }
            }
        }
    }

    /// A CPU-backed `ID3D12CommandQueue`: `Signal` completes the fence
    /// synchronously; `Wait` / `ExecuteCommandLists` are no-ops (commands
    /// already ran at recording time).
    pub struct SoftwareCommandQueue;

    impl ID3D12CommandQueue for SoftwareCommandQueue {
        fn signal(&self, fence: &Arc<dyn ID3D12Fence>, value: u64) -> Result<(), HRESULT> {
            match fence.as_any().downcast_ref::<SoftwareFence>() {
                Some(f) => {
                    f.signal(value);
                    Ok(())
                }
                None => Err(E_INVALIDARG),
            }
        }

        fn wait(&self, _fence: &Arc<dyn ID3D12Fence>, _value: u64) -> Result<(), HRESULT> {
            Ok(())
        }

        fn execute_command_lists(&self, _lists: &[Arc<dyn ID3D12CommandList>]) {}
    }

    /// Shared state of the software device.
    pub struct SoftwareInner {
        pub format_support: HashMap<DxgiFormat, u32>,
        pub video_device: Arc<SoftwareVideoDevice>,
        pub debug: Arc<SoftwareDebug>,
        resources: Mutex<Vec<Arc<SoftwareResource>>>,
    }

    /// Software `ID3D12VideoDevice` (marker).
    pub struct SoftwareVideoDevice;
    impl ID3D12VideoDevice for SoftwareVideoDevice {}

    /// Software `ID3D12Debug`.
    pub struct SoftwareDebug {
        /// Set by `EnableDebugLayer` (device_create with `debug`).
        pub enabled: AtomicBool,
    }

    impl SoftwareDebug {
        /// New, disabled.
        #[must_use]
        pub fn new() -> Self {
            Self {
                enabled: AtomicBool::new(false),
            }
        }
    }

    impl Default for SoftwareDebug {
        fn default() -> Self {
            Self::new()
        }
    }

    impl ID3D12Debug for SoftwareDebug {
        fn enable_debug_layer(&self) {
            self.enabled.store(true, Ordering::SeqCst);
        }
    }

    /// Software `ID3D12Device`.
    pub struct SoftwareDevice {
        inner: Arc<SoftwareInner>,
    }

    impl SoftwareDevice {
        /// Create a software device with the given format-support map.
        #[must_use]
        pub fn new(format_support: HashMap<DxgiFormat, u32>) -> Arc<Self> {
            let inner = Arc::new(SoftwareInner {
                format_support,
                video_device: Arc::new(SoftwareVideoDevice),
                debug: Arc::new(SoftwareDebug::new()),
                resources: Mutex::new(Vec::new()),
            });
            Arc::new(Self { inner })
        }

        /// The `ID3D12Debug` object (to observe `device_create`).
        #[must_use]
        pub fn debug(&self) -> Arc<SoftwareDebug> {
            self.inner.debug.clone()
        }

        /// All resources created through this device (test inspection).
        #[must_use]
        pub fn resources(&self) -> Vec<Arc<SoftwareResource>> {
            self.inner
                .resources
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }
    }

    impl ID3D12Device for SoftwareDevice {
        fn create_committed_resource(
            &self,
            heap_properties: &D3D12HeapProperties,
            heap_flags: u32,
            desc: &D3D12ResourceDesc,
            _initial_state: D3D12ResourceStates,
        ) -> Result<Arc<dyn ID3D12Resource>, HRESULT> {
            let resource = SoftwareResource::new(desc, heap_properties.type_, heap_flags)?;
            let arc = Arc::new(resource);
            self.inner
                .resources
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(arc.clone());
            Ok(arc as Arc<dyn ID3D12Resource>)
        }

        fn create_fence(&self, initial_value: u64, _flags: u32) -> Result<Arc<dyn ID3D12Fence>, HRESULT> {
            Ok(Arc::new(SoftwareFence::new(initial_value)) as Arc<dyn ID3D12Fence>)
        }

        fn create_command_queue(
            &self,
            _desc: &D3D12CommandQueueDesc,
        ) -> Result<Arc<dyn ID3D12CommandQueue>, HRESULT> {
            Ok(Arc::new(SoftwareCommandQueue) as Arc<dyn ID3D12CommandQueue>)
        }

        fn create_command_allocator(
            &self,
            _type_: D3D12CommandListType,
        ) -> Result<Arc<dyn ID3D12CommandAllocator>, HRESULT> {
            Ok(Arc::new(SoftwareCommandAllocator) as Arc<dyn ID3D12CommandAllocator>)
        }

        fn create_command_list(
            &self,
            _node_mask: u32,
            _type_: D3D12CommandListType,
            _command_allocator: Option<&Arc<dyn ID3D12CommandAllocator>>,
            _initial_state: Option<&Arc<dyn ID3D12Resource>>,
        ) -> Result<Arc<dyn ID3D12GraphicsCommandList>, HRESULT> {
            Ok(Arc::new(SoftwareCommandList) as Arc<dyn ID3D12GraphicsCommandList>)
        }

        fn check_feature_support(
            &self,
            _feature: u32,
            data: &mut D3D12FeatureDataFormatSupport,
        ) -> Result<(), HRESULT> {
            data.support1 = self
                .inner
                .format_support
                .get(&data.format)
                .copied()
                .unwrap_or(0);
            data.support2 = 0;
            Ok(())
        }

        fn query_video_device(&self) -> Result<Arc<dyn ID3D12VideoDevice>, HRESULT> {
            Ok(self.inner.video_device.clone() as Arc<dyn ID3D12VideoDevice>)
        }
    }

    /// Software `IDXGIAdapter2`.
    pub struct SoftwareAdapter {
        pub desc: DxgiAdapterDesc,
    }

    impl IDXGIAdapter2 for SoftwareAdapter {
        fn get_desc(&self) -> Result<DxgiAdapterDesc, HRESULT> {
            Ok(self.desc.clone())
        }
    }

    /// Software `IDXGIFactory2`.
    pub struct SoftwareFactory {
        pub adapters: Vec<Arc<SoftwareAdapter>>,
    }

    impl IDXGIFactory2 for SoftwareFactory {
        fn enum_adapters(&self, index: u32) -> Result<Arc<dyn IDXGIAdapter2>, HRESULT> {
            self.adapters
                .get(index as usize)
                .map(|a| a.clone() as Arc<dyn IDXGIAdapter2>)
                .ok_or(DXGI_ERROR_NOT_FOUND)
        }
    }

    impl SoftwareFactory {
        /// A factory with one adapter (`vendor_id` / `device_id`).
        #[must_use]
        pub fn one_adapter(vendor_id: u32, device_id: u32, description: &str) -> Self {
            Self {
                adapters: vec![Arc::new(SoftwareAdapter {
                    desc: DxgiAdapterDesc {
                        description: description.to_string(),
                        vendor_id,
                        device_id,
                        ..Default::default()
                    },
                })],
            }
        }
    }

    /// Build a [`FnTable`] backed by software devices: every
    /// `CreateDXGIFactory2` call creates a fresh factory with one adapter,
    /// and `D3D12CreateDevice` creates a fresh software device with the
    /// given format-support map.  Used by the tests and as the FFI reference.
    #[must_use]
    pub fn software_fn_table(format_support: HashMap<DxgiFormat, u32>) -> FnTable {
        let support = format_support.clone();
        FnTable {
            create_dxgi_factory2: Arc::new(move |_flags, _riid| {
                let factory = SoftwareFactory::one_adapter(0x10DE, 0x1234, "Software Adapter");
                Ok(Arc::new(factory) as Arc<dyn IDXGIFactory2>)
            }),
            create_device: Arc::new(move |_adapter, _feature_level| {
                Ok(SoftwareDevice::new(support.clone()) as Arc<dyn ID3D12Device>)
            }),
            get_debug_interface: Arc::new(move |_riid| {
                Ok(Arc::new(SoftwareDebug::new()) as Arc<dyn ID3D12Debug>)
            }),
        }
    }

    /// Format-support map with every `DXGI_FORMAT` this backend uses reporting
    /// `D3D12_FORMAT_SUPPORT1_TEXTURE2D` (a fully capable WARP-like device).
    #[must_use]
    pub fn full_format_support() -> HashMap<DxgiFormat, u32> {
        let mut m = HashMap::new();
        for &(d3d_format, _) in SUPPORTED_FORMATS {
            m.insert(d3d_format, D3D12_FORMAT_SUPPORT1_TEXTURE2D);
        }
        m
    }
}

// ======================================================================
// Tests
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P};
    use software::*;

    /// The function table statics are process-global; serialize the tests
    /// that touch them (like mem.rs does for av_max_alloc).
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn install_software_functions() {
        let _ = set_d3d12_functions(software_fn_table(full_format_support()));
    }

    /// A fully-initialized software device context (device + lock + QI).
    fn make_device_ctx() -> Arc<AVHWDeviceContext> {
        let device = SoftwareDevice::new(full_format_support());
        let mut ctx = AVHWDeviceContext::default();
        ctx.hwctx.device = Some(device);
        ctx.hwctx.lock_ctx = Some(Box::new(D3D12VALockCtx::new()));
        ctx.hwctx.lock = Some(d3d12va_default_lock);
        ctx.hwctx.unlock = Some(d3d12va_default_unlock);
        Arc::new(ctx)
    }

    /// A frames context over `device` for `sw_format` at `w`x`h`.
    fn make_frames_ctx(
        device: &Arc<AVHWDeviceContext>,
        sw_format: i32,
        w: i32,
        h: i32,
    ) -> AVHWFramesContext {
        let mut ctx = AVHWFramesContext::default();
        ctx.device_ctx = Some(device.clone());
        ctx.format = AV_PIX_FMT_D3D12;
        ctx.sw_format = sw_format;
        ctx.width = w;
        ctx.height = h;
        ctx.initial_pool_size = 0;
        ctx
    }

    /// A software frame with deterministic content (`i % 251`).  The buffer
    /// is exactly the 4:2:0 plane size (Y + UV), so byte-for-byte comparisons
    /// against a downloaded frame are meaningful.
    fn make_sw_frame(pix_fmt: i32, w: i32, h: i32, linesize0: i32) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = w;
        frame.height = h;
        let ls = linesize0 as usize;
        let size = ls.saturating_mul(h as usize).saturating_add(ls.saturating_mul((h as usize + 1) / 2));
        frame.buf[0] = Some(FrameBuffer::new(size));
        frame.linesize = [linesize0, linesize0, 0, 0, 0, 0, 0, 0];
        frame.data_offset = [
            0,
            (linesize0 as usize).saturating_mul(h as usize),
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        {
            let data = frame.buf[0].as_mut().unwrap().make_mut();
            for (i, b) in data.iter_mut().enumerate() {
                *b = (i % 251) as u8;
            }
        }
        frame
    }

    #[test]
    fn constants_match_windows_sdk() {
        // dxgiformat.h (Windows SDK 10.0.16299.0)
        assert_eq!(DXGI_FORMAT_UNKNOWN, 0);
        assert_eq!(DXGI_FORMAT_R16G16_UNORM, 0x23);
        assert_eq!(DXGI_FORMAT_R8G8_UNORM, 0x31);
        assert_eq!(DXGI_FORMAT_R16_UNORM, 0x38);
        assert_eq!(DXGI_FORMAT_R8_UNORM, 0x3D);
        assert_eq!(DXGI_FORMAT_NV12, 103);
        assert_eq!(DXGI_FORMAT_P010, 104);
        assert_eq!(DXGI_FORMAT_P016, 105);
        // d3d12.h
        assert_eq!(D3D12_HEAP_TYPE_DEFAULT, 1);
        assert_eq!(D3D12_HEAP_TYPE_UPLOAD, 2);
        assert_eq!(D3D12_HEAP_TYPE_READBACK, 3);
        assert_eq!(D3D12_HEAP_TYPE_CUSTOM, 4);
        assert_eq!(D3D12_HEAP_FLAG_NONE, 0);
        assert_eq!(D3D12_HEAP_FLAG_SHARED, 0x1);
        assert_eq!(D3D12_RESOURCE_FLAG_NONE, 0);
        assert_eq!(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 0x1);
        assert_eq!(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 0x4);
        assert_eq!(D3D12_RESOURCE_DIMENSION_UNKNOWN, 0);
        assert_eq!(D3D12_RESOURCE_DIMENSION_BUFFER, 1);
        assert_eq!(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 3);
        assert_eq!(D3D12_TEXTURE_LAYOUT_UNKNOWN, 0);
        assert_eq!(D3D12_TEXTURE_LAYOUT_ROW_MAJOR, 1);
        assert_eq!(D3D12_RESOURCE_STATE_COMMON, 0);
        assert_eq!(D3D12_RESOURCE_STATE_COPY_DEST, 0x400);
        assert_eq!(D3D12_RESOURCE_STATE_COPY_SOURCE, 0x800);
        assert_eq!(D3D12_RESOURCE_STATE_GENERIC_READ, 0xAC3);
        assert_eq!(D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, 0);
        assert_eq!(D3D12_RESOURCE_BARRIER_FLAG_NONE, 0);
        assert_eq!(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0xFFFF_FFFF);
        assert_eq!(D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, 0);
        assert_eq!(D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, 1);
        assert_eq!(D3D12_COMMAND_LIST_TYPE_DIRECT, 0);
        assert_eq!(D3D12_COMMAND_LIST_TYPE_BUNDLE, 1);
        assert_eq!(D3D12_COMMAND_LIST_TYPE_COMPUTE, 2);
        assert_eq!(D3D12_COMMAND_LIST_TYPE_COPY, 3);
        assert_eq!(D3D12_COMMAND_QUEUE_FLAG_NONE, 0);
        assert_eq!(D3D12_FENCE_FLAG_NONE, 0);
        assert_eq!(D3D12_FEATURE_D3D12_OPTIONS, 0);
        assert_eq!(D3D12_FEATURE_FORMAT_SUPPORT, 3);
        assert_eq!(D3D12_FORMAT_SUPPORT1_TEXTURE2D, 0x20);
        assert_eq!(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 256);
        assert_eq!(D3D_FEATURE_LEVEL_12_0, 0xC000);
        assert_eq!(DXGI_CREATE_FACTORY_DEBUG, 0x1);
        // HRESULT helpers
        assert!(succeeded(0));
        assert!(succeeded(1));
        assert!(!succeeded(-1));
        assert!(failed(-1));
        assert!(!failed(0));
        assert_eq!(S_OK, 0);
        assert_eq!(E_FAIL, 0x8000_4005u32 as i32);
        assert_eq!(E_POINTER, 0x8000_4003u32 as i32);
        assert_eq!(E_OUTOFMEMORY, 0x8007_000Eu32 as i32);
        assert_eq!(E_INVALIDARG, 0x8007_0057u32 as i32);
        assert_eq!(DXGI_ERROR_NOT_FOUND, 0x887A_0002u32 as i32);
    }

    #[test]
    fn supported_formats_table() {
        // The exact upstream table (3 entries, order matters).
        let expected: &[(DxgiFormat, i32)] = &[
            (103, AV_PIX_FMT_NV12),
            (104, AV_PIX_FMT_P010LE),
            (105, AV_PIX_FMT_P012),
        ];
        assert_eq!(SUPPORTED_FORMATS, expected);
        // The 12-bit AV format reuses the 16-bit DXGI format.
        assert_eq!(SUPPORTED_FORMATS[2].0, 105);
    }

    #[test]
    fn pix_fmt_constants_match_upstream() {
        assert_eq!(AV_PIX_FMT_D3D12, 227);
        assert_eq!(AV_PIX_FMT_P012, 209);
        assert_eq!(AV_PIX_FMT_NV12, 23);
        assert_eq!(AV_PIX_FMT_P010LE, 158);
        assert_eq!(AV_PIX_FMT_NONE, -1);
    }

    #[test]
    fn hwcontext_type_metadata() {
        assert_eq!(FF_HWCONTEXT_TYPE_D3D12VA.type_, hwdevice_type::D3D12VA);
        assert_eq!(FF_HWCONTEXT_TYPE_D3D12VA.type_, 12);
        assert_eq!(FF_HWCONTEXT_TYPE_D3D12VA.name, "D3D12VA");
        assert_eq!(
            FF_HWCONTEXT_TYPE_D3D12VA.pix_fmts,
            &[AV_PIX_FMT_D3D12, AV_PIX_FMT_NONE]
        );
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.device_create.is_some());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.device_init.is_some());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.device_uninit.is_some());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.frames_get_constraints.is_some());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.frames_init.is_some());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.frames_uninit.is_some());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.frames_get_buffer.is_some());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.transfer_get_formats.is_some());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.transfer_data_to.is_some());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.transfer_data_from.is_some());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.device_derive.is_none());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.map_to.is_none());
        assert!(FF_HWCONTEXT_TYPE_D3D12VA.map_from.is_none());
        assert_eq!(FF_HWCONTEXT_TYPE_D3D12VA.device_hwconfig_size, 0);
    }

    #[test]
    fn frames_get_constraints_full_support() {
        let mut device = AVHWDeviceContext::default();
        device.hwctx.device = Some(SoftwareDevice::new(full_format_support()));
        let mut constraints = AVHWFramesConstraints::default();
        let ret = d3d12va_frames_get_constraints(&mut device, None, &mut constraints);
        assert_eq!(ret, 0);
        let sw = constraints.valid_sw_formats.as_ref().unwrap();
        // All 3 formats + the AV_PIX_FMT_NONE terminator.
        assert_eq!(sw.len(), SUPPORTED_FORMATS.len() + 1);
        for (i, &(_, pix)) in SUPPORTED_FORMATS.iter().enumerate() {
            assert_eq!(sw[i], pix);
        }
        assert_eq!(sw[SUPPORTED_FORMATS.len()], AV_PIX_FMT_NONE);
        let hw = constraints.valid_hw_formats.as_ref().unwrap();
        assert_eq!(hw, &[AV_PIX_FMT_D3D12, AV_PIX_FMT_NONE]);
    }

    #[test]
    fn frames_get_constraints_partial_support() {
        let mut device = AVHWDeviceContext::default();
        let dev = SoftwareDevice::new(HashMap::new());
        device.hwctx.device = Some(dev);
        let mut constraints = AVHWFramesConstraints::default();
        let ret = d3d12va_frames_get_constraints(&mut device, None, &mut constraints);
        assert_eq!(ret, 0);
        // No format support -> only the terminator.
        assert_eq!(
            constraints.valid_sw_formats.as_deref(),
            Some(&[AV_PIX_FMT_NONE][..])
        );
        assert_eq!(
            constraints.valid_hw_formats.as_deref(),
            Some(&[AV_PIX_FMT_D3D12, AV_PIX_FMT_NONE][..])
        );
    }

    #[test]
    fn frames_get_constraints_no_device() {
        let mut device = AVHWDeviceContext::default();
        let mut constraints = AVHWFramesConstraints::default();
        // C would crash; the safe port returns EINVAL.
        assert_eq!(
            d3d12va_frames_get_constraints(&mut device, None, &mut constraints),
            EINVAL
        );
    }

    #[test]
    fn frames_init_nv12_pool() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        ctx.initial_pool_size = 4;
        let ret = d3d12va_frames_init(&mut ctx);
        assert_eq!(ret, 0);
        let hwctx = ctx.hwctx.lock().unwrap();
        assert_eq!(hwctx.p.format, DXGI_FORMAT_NV12);
        assert_eq!(hwctx.nb_surfaces_used, 0);
        assert!(hwctx.p.texture_array.is_none()); // flags not set: single-texture mode
        assert!(ctx.pool_internal.is_some());
    }

    #[test]
    fn frames_init_format_selection() {
        let device = make_device_ctx();
        for (sw, d3d) in [
            (AV_PIX_FMT_NV12, DXGI_FORMAT_NV12),
            (AV_PIX_FMT_P010LE, DXGI_FORMAT_P010),
            (AV_PIX_FMT_P012, DXGI_FORMAT_P016),
        ] {
            let mut ctx = make_frames_ctx(&device, sw, 64, 48);
            assert_eq!(d3d12va_frames_init(&mut ctx), 0, "sw_format {sw}");
            let hwctx = ctx.hwctx.lock().unwrap();
            assert_eq!(hwctx.p.format, d3d, "sw_format {sw}");
        }
        // Unsupported format.
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_YUV444P, 64, 48);
        assert_eq!(d3d12va_frames_init(&mut ctx), EINVAL);
    }

    #[test]
    fn frames_init_incompatible_user_format_overridden() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        {
            let mut hwctx = ctx.hwctx.lock().unwrap();
            hwctx.p.format = DXGI_FORMAT_P010; // user-provided, incompatible
        }
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        let hwctx = ctx.hwctx.lock().unwrap();
        assert_eq!(hwctx.p.format, DXGI_FORMAT_NV12);
    }

    #[test]
    fn frames_init_resource_heap_flags_merge() {
        let mut device = AVHWDeviceContext::default();
        device.hwctx.device = Some(SoftwareDevice::new(full_format_support()));
        device.hwctx.resource_flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        device.hwctx.heap_flags = D3D12_HEAP_FLAG_SHARED;
        let device = Arc::new(device);
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        let hwctx = ctx.hwctx.lock().unwrap();
        assert_eq!(hwctx.p.resource_flags, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        assert_eq!(hwctx.p.heap_flags, D3D12_HEAP_FLAG_SHARED);
    }

    #[test]
    fn frames_init_texture_array() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        ctx.initial_pool_size = 4;
        {
            let mut hwctx = ctx.hwctx.lock().unwrap();
            hwctx.p.flags = d3d12va_frame_flags::TEXTURE_ARRAY;
        }
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        let hwctx = ctx.hwctx.lock().unwrap();
        let tex = hwctx.p.texture_array.as_ref().unwrap();
        let tex = tex.as_any().downcast_ref::<SoftwareResource>().unwrap();
        let desc = tex.desc();
        assert_eq!(desc.depth_or_array_size, 4);
        assert_eq!(desc.format, DXGI_FORMAT_NV12);
        assert_eq!(desc.width, 64);
        assert_eq!(desc.height, 48);
        // 2 planes x 4 slices = 8 subresources.
        assert_eq!(tex.plane_count(), 8);
    }

    #[test]
    fn frames_uninit_releases() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        ctx.initial_pool_size = 2;
        {
            let mut hwctx = ctx.hwctx.lock().unwrap();
            hwctx.p.flags = d3d12va_frame_flags::TEXTURE_ARRAY;
        }
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        d3d12va_frames_ctx_wire_pool(&mut ctx);
        let mut frame = AVFrame::new();
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut frame), 0);
        // Force helper-object creation.
        let mut src = make_sw_frame(AV_PIX_FMT_NV12, 64, 48, 64);
        assert_eq!(d3d12va_transfer_data(&mut ctx, &mut frame, &src), 0);
        src.width = 0;
        d3d12va_frames_uninit(&mut ctx);
        let hwctx = ctx.hwctx.lock().unwrap();
        assert!(hwctx.p.texture_array.is_none());
        assert!(hwctx.staging_download_buffer.is_none());
        assert!(hwctx.staging_upload_buffer.is_none());
        assert!(hwctx.command_queue.is_none());
        assert!(hwctx.command_allocator.is_none());
        assert!(hwctx.command_list.is_none());
        assert!(hwctx.sync_ctx.fence.is_none());
        assert!(hwctx.sync_ctx.event.is_none());
    }

    #[test]
    fn get_buffer_and_pool() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        d3d12va_frames_ctx_wire_pool(&mut ctx);
        assert!(ctx.pool.is_some());

        let mut frame = AVFrame::new();
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut frame), 0);
        assert_eq!(frame.format, AV_PIX_FMT_D3D12);
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 48);
        assert!(frame.buf[0].is_some());
        // linesize = FFALIGN(64, 256) = 256 for both planes.
        assert_eq!(frame.linesize[0], 256);
        assert_eq!(frame.linesize[1], 256);
        assert_eq!(frame.data_offset, [0; AV_NUM_DATA_POINTERS]);
        {
            let desc = &frame.opaque.get::<AVD3D12VAFrameRef>().expect("frame").desc;
            assert!(desc.texture.is_some());
            assert_eq!(desc.subresource_index, 0);
            assert_eq!(desc.flags, d3d12va_frame_flags::NONE);
            assert!(desc.sync_ctx.fence.is_some());
            assert!(desc.sync_ctx.event.is_some());
        }
        // hw_frames_ctx carries the context id.
        {
            let b = frame.hw_frames_ctx.as_ref().unwrap();
            let mut a = [0u8; 8];
            a.copy_from_slice(&b.as_slice()[..8]);
            assert_eq!(u64::from_le_bytes(a), ctx.id);
        }
        {
            // Upstream only increments nb_surfaces_used in texture-array mode
            // (d3d12va_pool_alloc_texture_array); the single-texture pool
            // allocator leaves it at 0.
            let hwctx = ctx.hwctx.lock().unwrap();
            assert_eq!(hwctx.nb_surfaces_used, 0);
        }

        // Second allocation: a fresh texture (single-texture mode).
        let mut frame2 = AVFrame::new();
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut frame2), 0);
        {
            let hwctx = ctx.hwctx.lock().unwrap();
            assert_eq!(hwctx.nb_surfaces_used, 0);
        }
    }

    #[test]
    fn static_pool_exhaustion() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        ctx.initial_pool_size = 2;
        {
            let mut hwctx = ctx.hwctx.lock().unwrap();
            hwctx.p.flags = d3d12va_frame_flags::TEXTURE_ARRAY;
        }
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        d3d12va_frames_ctx_wire_pool(&mut ctx);

        let mut f0 = AVFrame::new();
        let mut f1 = AVFrame::new();
        let mut f2 = AVFrame::new();
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut f0), 0);
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut f1), 0);
        // Third allocation exceeds the static pool -> AVERROR(ENOMEM).
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut f2), ENOMEM);
        {
            let hwctx = ctx.hwctx.lock().unwrap();
            assert_eq!(hwctx.nb_surfaces_used, 2);
        }
        // Array-texture mode: same texture, indexes 0 and 1.
        {
            let d0 = &f0.opaque.get::<AVD3D12VAFrameRef>().unwrap().desc;
            let d1 = &f1.opaque.get::<AVD3D12VAFrameRef>().unwrap().desc;
            assert_eq!(d0.subresource_index, 0);
            assert_eq!(d1.subresource_index, 1);
            assert_eq!(d0.flags, d3d12va_frame_flags::TEXTURE_ARRAY);
            assert!(Arc::ptr_eq(
                d0.texture.as_ref().unwrap(),
                d1.texture.as_ref().unwrap()
            ));
        }
    }

    #[test]
    fn transfer_get_formats() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        let mut formats = None;
        assert_eq!(
            d3d12va_transfer_get_formats(&mut ctx, hwframe_transfer_direction::FROM, &mut formats),
            0
        );
        assert_eq!(
            formats.as_deref(),
            Some(&[AV_PIX_FMT_NV12, AV_PIX_FMT_NONE][..])
        );

        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_P012, 64, 48);
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        let mut formats = None;
        assert_eq!(
            d3d12va_transfer_get_formats(&mut ctx, hwframe_transfer_direction::TO, &mut formats),
            0
        );
        assert_eq!(
            formats.as_deref(),
            Some(&[AV_PIX_FMT_P012, AV_PIX_FMT_NONE][..])
        );
    }

    #[test]
    fn transfer_data_nv12_roundtrip() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        ctx.initial_pool_size = 2;
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        d3d12va_frames_ctx_wire_pool(&mut ctx);

        let src = make_sw_frame(AV_PIX_FMT_NV12, 64, 48, 64);

        // Upload: sw -> hw.
        let mut hw_frame = AVFrame::new();
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut hw_frame), 0);
        let ret = d3d12va_transfer_data(&mut ctx, &mut hw_frame, &src);
        assert_eq!(ret, 0, "upload failed");

        // Download: hw -> a fresh software frame.
        let mut dst = make_sw_frame(AV_PIX_FMT_NV12, 64, 48, 64);
        {
            let data = dst.buf[0].as_mut().unwrap().make_mut();
            data.fill(0);
        }
        let ret = d3d12va_transfer_data(&mut ctx, &mut dst, &hw_frame);
        assert_eq!(ret, 0, "download failed");
        assert_eq!(
            dst.buf[0].as_ref().unwrap().as_slice(),
            src.buf[0].as_ref().unwrap().as_slice()
        );
    }

    #[test]
    fn transfer_data_p010_roundtrip() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_P010LE, 64, 48);
        ctx.initial_pool_size = 2;
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        d3d12va_frames_ctx_wire_pool(&mut ctx);

        // P010: 16-bit luma, linesize 128.
        let src = make_sw_frame(AV_PIX_FMT_P010LE, 64, 48, 128);
        let mut hw_frame = AVFrame::new();
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut hw_frame), 0);
        assert_eq!(d3d12va_transfer_data(&mut ctx, &mut hw_frame, &src), 0);

        let mut dst = make_sw_frame(AV_PIX_FMT_P010LE, 64, 48, 128);
        {
            let data = dst.buf[0].as_mut().unwrap().make_mut();
            data.fill(0);
        }
        assert_eq!(d3d12va_transfer_data(&mut ctx, &mut dst, &hw_frame), 0);
        assert_eq!(
            dst.buf[0].as_ref().unwrap().as_slice(),
            src.buf[0].as_ref().unwrap().as_slice()
        );
    }

    #[test]
    fn transfer_data_p012_roundtrip() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_P012, 64, 48);
        ctx.initial_pool_size = 2;
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        d3d12va_frames_ctx_wire_pool(&mut ctx);

        let src = make_sw_frame(AV_PIX_FMT_P012, 64, 48, 128);
        let mut hw_frame = AVFrame::new();
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut hw_frame), 0);
        assert_eq!(d3d12va_transfer_data(&mut ctx, &mut hw_frame, &src), 0);

        let mut dst = make_sw_frame(AV_PIX_FMT_P012, 64, 48, 128);
        {
            let data = dst.buf[0].as_mut().unwrap().make_mut();
            data.fill(0);
        }
        assert_eq!(d3d12va_transfer_data(&mut ctx, &mut dst, &hw_frame), 0);
        assert_eq!(
            dst.buf[0].as_ref().unwrap().as_slice(),
            src.buf[0].as_ref().unwrap().as_slice()
        );
    }

    #[test]
    fn transfer_data_wrong_context_or_format() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        ctx.initial_pool_size = 2;
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        d3d12va_frames_ctx_wire_pool(&mut ctx);
        let mut hw_frame = AVFrame::new();
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut hw_frame), 0);

        // other->format != ctx->sw_format
        let bad = make_sw_frame(AV_PIX_FMT_NV12, 64, 48, 64);
        let mut bad = bad;
        bad.format = AV_PIX_FMT_YUV420P;
        let mut dst = AVFrame::new();
        assert_eq!(d3d12va_transfer_data(&mut ctx, &mut dst, &bad), EINVAL);

        // frame->hw_frames_ctx mismatch (a frame from another context)
        let mut other_ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        other_ctx.initial_pool_size = 2;
        assert_eq!(d3d12va_frames_init(&mut other_ctx), 0);
        d3d12va_frames_ctx_wire_pool(&mut other_ctx);
        let mut other_frame = AVFrame::new();
        assert_eq!(d3d12va_get_buffer(&mut other_ctx, &mut other_frame), 0);
        let mut dst = AVFrame::new();
        assert_eq!(d3d12va_transfer_data(&mut ctx, &mut dst, &other_frame), EINVAL);
    }

    #[test]
    fn transfer_data_uses_frame_width() {
        // The C code computes the staging linesizes from frame->width (the
        // hardware frame), not ctx->width; luma_component_size uses ctx->width
        // and is set by the lazily-created helper objects.
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 48);
        assert_eq!(d3d12va_frames_init(&mut ctx), 0);
        d3d12va_frames_ctx_wire_pool(&mut ctx);
        let mut hw_frame = AVFrame::new();
        assert_eq!(d3d12va_get_buffer(&mut ctx, &mut hw_frame), 0);
        let src = make_sw_frame(AV_PIX_FMT_NV12, 64, 48, 64);
        assert_eq!(d3d12va_transfer_data(&mut ctx, &mut hw_frame, &src), 0);
        let hwctx = ctx.hwctx.lock().unwrap();
        assert_eq!(hwctx.luma_component_size, 256 * 48, "FFALIGN(64,256)*48");
        // The staging pitch is FFALIGN(frame->width, 256) = 256.
        let staging = hwctx.staging_upload_buffer.as_ref().unwrap();
        let res = staging.as_any().downcast_ref::<SoftwareResource>().unwrap();
        assert_eq!(res.desc().width as usize, 256 * 48 + 256 * 24);
    }

    #[test]
    fn device_init_and_uninit() {
        let device = SoftwareDevice::new(full_format_support());
        let mut ctx = AVHWDeviceContext::default();
        ctx.hwctx.device = Some(device);
        // device_init creates the mutex + QI's the video device.
        assert_eq!(d3d12va_device_init(&mut ctx), 0);
        assert!(ctx.hwctx.lock.is_some());
        assert!(ctx.hwctx.unlock.is_some());
        assert!(ctx.hwctx.lock_ctx.is_some());
        assert!(ctx.hwctx.video_device.is_some());
        // idempotent
        assert_eq!(d3d12va_device_init(&mut ctx), 0);

        // uninit releases everything and clears the default lock (not unlock).
        d3d12va_device_uninit(&mut ctx);
        assert!(ctx.hwctx.video_device.is_none());
        assert!(ctx.hwctx.lock.is_none());
        assert!(ctx.hwctx.lock_ctx.is_none());
        assert!(ctx.hwctx.unlock.is_some()); // C leaves unlock set
    }

    #[test]
    fn default_lock_is_recursive() {
        // Same-thread recursion (the C contract requires a recursive mutex).
        let mutex = Arc::new(D3D12VALockCtx::new());
        let ctx: Box<dyn Any + Send + Sync> = Box::new(mutex.clone());
        let r = ctx.as_ref() as &(dyn Any + Send + Sync);
        d3d12va_default_lock(Some(r));
        d3d12va_default_lock(Some(r)); // recursive acquire
        d3d12va_default_unlock(Some(r));
        d3d12va_default_unlock(Some(r));

        // Cross-thread: the lock is free after the balanced pair, so another
        // thread can acquire it (a deadlock would hang the test).
        let m = mutex.clone();
        let handle = std::thread::spawn(move || {
            m.lock();
            m.unlock();
        });
        handle.join().unwrap();
    }

    #[test]
    fn device_create_options() {
        let _g = lock();
        install_software_functions();

        let mut ctx = AVHWDeviceContext::default();
        let mut opts: Option<AVDictionary> = None;
        crate::opt::av_dict_set(&mut opts, Some("UAV"), Some("1"), 0);
        crate::opt::av_dict_set(&mut opts, Some("RTV"), Some("1"), 0);
        crate::opt::av_dict_set(&mut opts, Some("SHARED"), Some("1"), 0);
        let ret = d3d12va_device_create(&mut ctx, None, opts.as_ref(), 0);
        assert_eq!(ret, 0);
        assert!(ctx.hwctx.device.is_some());
        assert_eq!(
            ctx.hwctx.resource_flags,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
        );
        assert_eq!(ctx.hwctx.heap_flags, D3D12_HEAP_FLAG_SHARED);
        assert!(ctx.free.is_some());
    }

    #[test]
    fn device_create_debug_flag() {
        let _g = lock();
        install_software_functions();

        let mut ctx = AVHWDeviceContext::default();
        let mut opts: Option<AVDictionary> = None;
        crate::opt::av_dict_set(&mut opts, Some("debug"), Some("1"), 0);
        let ret = d3d12va_device_create(&mut ctx, None, opts.as_ref(), 0);
        assert_eq!(ret, 0);
        assert!(ctx.hwctx.device.is_some());
    }

    #[test]
    fn device_create_adapter_selection() {
        let _g = lock();
        install_software_functions();

        // Explicit adapter index 0.
        let mut ctx = AVHWDeviceContext::default();
        let ret = d3d12va_device_create(&mut ctx, Some("0"), None, 0);
        assert_eq!(ret, 0);
        assert!(ctx.hwctx.device.is_some());

        // Out-of-range adapter index: pAdapter = NULL -> D3D12CreateDevice(NULL).
        let mut ctx = AVHWDeviceContext::default();
        let ret = d3d12va_device_create(&mut ctx, Some("99"), None, 0);
        assert_eq!(ret, 0);
        assert!(ctx.hwctx.device.is_some());

        // Non-numeric device string -> atoi 0.
        let mut ctx = AVHWDeviceContext::default();
        let ret = d3d12va_device_create(&mut ctx, Some("abc"), None, 0);
        assert_eq!(ret, 0);
        assert!(ctx.hwctx.device.is_some());
    }

    #[test]
    fn device_create_no_functions_loaded() {
        // The function table is process-global and already installed by the
        // other tests; the "not loaded" path is covered by the oracle test
        // (which runs in a fresh process).  Here we only check the once
        // semantics: a second installation is a no-op.
        let _g = lock();
        install_software_functions();
        assert!(!set_d3d12_functions(software_fn_table(full_format_support())));
    }

    #[test]
    fn fence_completion_waits_when_behind() {
        // A fence whose completed value is behind the sync value takes the
        // SetEventOnCompletion + WaitForSingleObjectEx path.
        struct LazyFence {
            completed: u64,
            event: Arc<D3D12Event>,
            set_calls: AtomicU64,
        }
        impl ID3D12Fence for LazyFence {
            fn get_completed_value(&self) -> u64 {
                self.completed
            }
            fn set_event_on_completion(
                &self,
                value: u64,
                event: &Arc<D3D12Event>,
            ) -> Result<(), HRESULT> {
                let _ = value;
                self.set_calls.fetch_add(1, Ordering::SeqCst);
                self.event.set();
                event.set();
                Ok(())
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
        }
        let event = Arc::new(D3D12Event::new());
        let fence = Arc::new(LazyFence {
            completed: 3,
            event: event.clone(),
            set_calls: AtomicU64::new(0),
        });
        let sync = AVD3D12VASyncContext {
            fence: Some(fence),
            event: Some(event.clone()),
            fence_value: 7,
        };
        assert_eq!(d3d12va_fence_completion(&sync), 0);
        assert_eq!(event.was_waited(), true);
        // The completed value is behind, so SetEventOnCompletion ran.
        let _ = sync;
    }

    #[test]
    fn wait_queue_idle_increments_fence_value() {
        let fence = Arc::new(SoftwareFence::new(0));
        let event = Arc::new(D3D12Event::new());
        let queue: Arc<dyn ID3D12CommandQueue> = Arc::new(SoftwareCommandQueue);
        let mut sync = AVD3D12VASyncContext {
            fence: Some(fence.clone()),
            event: Some(event),
            fence_value: 4,
        };
        assert_eq!(d3d12va_wait_queue_idle(&mut sync, &queue), 0);
        assert_eq!(sync.fence_value, 5);
        assert_eq!(fence.get_completed_value(), 5);
    }

    #[test]
    fn image_helpers_nv12() {
        // av_image_fill_pointers for NV12 64x48 with linesize 64.
        let (offsets, total) = av_image_fill_pointers(AV_PIX_FMT_NV12, 48, &[64, 64, 0, 0]).unwrap();
        assert_eq!(offsets, [0, 64 * 48, 0, 0]);
        assert_eq!(total, 64 * 48 + 64 * 24);
        // av_image_fill_arrays aligns the linesizes to 256.
        let (linesizes, offsets) = av_image_fill_arrays(AV_PIX_FMT_NV12, 64, 48, 256).unwrap();
        assert_eq!(linesizes, [256, 256, 0, 0]);
        assert_eq!(offsets, [0, 256 * 48, 0, 0]);
        // P010: 16-bit luma.
        let (linesizes, _) = av_image_fill_arrays(AV_PIX_FMT_P010LE, 64, 48, 256).unwrap();
        assert_eq!(linesizes, [256, 256, 0, 0]);
    }

    #[test]
    fn image_copy_plane_signed_strides() {
        // Positive linesize: row-by-row copy.
        let src = vec![1u8; 4 * 16];
        let mut dst = vec![0u8; 4 * 16];
        image_copy_plane(&mut dst, 0, 16, &src, 0, 16, 16, 4);
        assert_eq!(dst, src);

        // Different pitches: only the row bytes are copied.
        let src = (0..4 * 20).map(|i| i as u8).collect::<Vec<_>>();
        let mut dst = vec![0u8; 4 * 24];
        image_copy_plane(&mut dst, 0, 24, &src, 0, 20, 10, 4);
        for row in 0..4 {
            assert_eq!(&dst[row * 24..row * 24 + 10], &src[row * 20..row * 20 + 10]);
            assert!(dst[row * 24 + 10..(row + 1) * 24].iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn software_calc_subresource_order() {
        // D3D12CalcSubresource = mip + array*mipLevels + plane*mipLevels*arraySize.
        assert_eq!(calc_subresource(0, 0, 0, 1, 4), 0);
        assert_eq!(calc_subresource(0, 1, 0, 1, 4), 1);
        assert_eq!(calc_subresource(0, 0, 1, 1, 4), 4);
        assert_eq!(calc_subresource(0, 3, 1, 1, 4), 7);
    }
}
