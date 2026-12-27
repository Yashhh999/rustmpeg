//! `libavutil/hwcontext_d3d11va.c` (FFmpeg release/9.1) — clean-room Rust port.
//!
//! Every function is a literal port of its upstream C counterpart: the
//! supported-format table, the device/frames context lifecycle, the internal
//! surface pool (`wrap_texture_buf` / `d3d11va_pool_alloc`), the software
//! <-> hardware transfer path (staging texture, `Map`/`CopySubresourceRegion`/
//! `Unmap`, `av_image_fill_pointers` + `av_image_copy2`) and the device
//! creation option handling (`debug`, `vendor_id`, `SHADER`, `UAV`, `RTV`,
//! `SHARED`).
//!
//! # Safe-Rust model (the crate is `#![forbid(unsafe_code)]`)
//!
//! Upstream talks to Direct3D 11 through COM (`ID3D11Device`,
//! `ID3D11DeviceContext`, `ID3D11Texture2D`, `IDXGIFactory2`, ...).  Safe Rust
//! cannot make those vtable calls, so the interfaces are modelled as traits
//! ([`ID3D11Device`], [`ID3D11DeviceContext`], [`ID3D11Texture2D`],
//! [`IDXGIFactory2`], ...) and every COM pointer becomes an `Option<Arc<dyn
//! Trait>>`:
//!
//! | C | Rust |
//! |---|------|
//! | `ID3D11Device *device` | `Option<Arc<dyn ID3D11Device>>` |
//! | `AddRef` / `Release` | `Arc` clone / drop (the refcount *is* `Arc`'s) |
//! | `HRESULT` out-param + `FAILED(hr)` | `Result<T, HRESULT>` (`HRESULT = i32`) |
//! | `D3D11_MAPPED_SUBRESOURCE.pData` | `Arc<Mutex<Vec<u8>>>` (shared, guarded) |
//! | `void *opaque` (pool) | `Box<dyn Any + Send + Sync>` |
//! | `mCreateDXGIFactory` / `mD3D11CreateDevice` | [`FnTable`] of `Arc<dyn Fn>` |
//! | `AVD3D11FrameDescriptor *texture_infos` | `Option<Vec<AVD3D11FrameDescriptor>>` |
//! | `void (*lock)(void *)` / `void *lock_ctx` | `fn(Option<&dyn Any + Send + Sync>)` / `Option<Box<dyn Any + Send + Sync>>` |
//!
//! The COM traits are the seam where `rustmpeg-ffi` (the crate allowed to use
//! `unsafe`) will wrap the real Direct3D 11 calls; [`software`] is a CPU-backed
//! reference implementation used by the tests.
//!
//! # Rust-only ownership decisions
//!
//! * **`AVHWFramesContext.hwctx` is `Arc<Mutex<D3D11VAFramesContext>>`.**  C
//!   shares the `D3D11VAFramesContext` between the frames functions and the
//!   internal pool allocator (the pool opaque is the `AVHWFramesContext *`
//!   itself, reached through `ctx->hwctx`).  `Arc<Mutex<..>>` is the sound
//!   equivalent; the C struct itself is preserved verbatim.
//! * **`AVHWFramesContext.id` / `AVHWDeviceContext.id`.**  C compares
//!   `frame->hw_frames_ctx->data != (uint8_t *)ctx` (pointer identity); the
//!   port compares a process-unique `u64` id stored in the frame's
//!   `hw_frames_ctx` buffer.
//! * **`AVD3D11FrameDescriptor` / `AVD3D11FrameState`.**  C stores the
//!   descriptor as the pool buffer's `data` bytes and the texture pointer
//!   inside it, and keeps the pool `AVBufferRef` alive in `frame->buf[0]`.
//!   The descriptor (which holds an `Arc`) lives in the buffer *opaque*; the
//!   buffer's `data` is a zeroed `size_of::<AVD3D11FrameDescriptor>()`
//!   placeholder.  The frame stores an [`AVD3D11FrameState`] (descriptor +
//!   the owning `AVBufferRef`) in `AVFrame.opaque`, so the pool buffer lives
//!   exactly as long as the frame and the pool cannot recycle the surface
//!   prematurely.  `d3d11va_get_buffer` recovers the descriptor with
//!   `av_buffer_pool_buffer_get_opaque` (the crate's buffer pool wraps the
//!   allocator's buffer and moves the original opaque into its internal
//!   `PoolRelease`, so plain `av_buffer_get_opaque` would return the
//!   `PoolRelease`).
//! * **`AVHWFramesContext.pool_internal`** is the flattened
//!   `FFHWFramesContext.pool_internal` field; [`d3d11va_frames_ctx_wire_pool`]
//!   performs the generic `av_hwframe_ctx_init()` wiring
//!   (`if (pool_internal && !pool) pool = pool_internal`).
//!
//! # Documented deviations from C
//!
//! * **`av_log` context.**  C logs with `ctx` (the `AVHWDeviceContext` /
//!   `AVHWFramesContext`); the port calls `av_log(None, ..)` like the sibling
//!   `hwcontext_drm` port (the classes are not wired into the log system).
//!   Message text, level and order are preserved.
//! * **Upstream lock leak not reproduced.**  C's `d3d11va_transfer_data()`
//!   returns the staging-texture-creation error *without* unlocking the
//!   device mutex (an upstream bug).  Safe Rust cannot leak a lock guard, so
//!   the port unlocks on that path too.
//! * **`CreateMutex` failure check.**  C compares the `CreateMutex` result
//!   against `INVALID_HANDLE_VALUE` (it actually returns `NULL` on failure, so
//!   the check is dead code).  The port's recursive mutex is infallible.
//! * **`device_uninit` sets `lock_ctx = INVALID_HANDLE_VALUE`** in C; the port
//!   uses `None` (there is no non-null sentinel handle).  C also leaves
//!   `unlock` set; the port does the same.
//! * **`av_image_fill_pointers` / `av_image_copy2`** are private helpers ported
//!   from `imgutils.c` / `imgutils.h` (the crate's `imgutils` module does not
//!   export them yet).  `av_image_fill_plane_sizes` reuses the crate's
//!   `imgutils` port (equivalent for every format this backend handles).
//! * **`atoi` / `strtol`** use the crate's `opt::c_strtol` (C `long` is 32-bit
//!   on Windows, the D3D11VA target; the comparison against `VendorId` is
//!   done in `i64`, identical for all vendor ids).
//! * **`HWContextType` sizes** (`device_hwctx_size`, `frames_hwctx_size`) are
//!   `size_of` of the Rust structs, which differ from the C structs (they
//!   contain `Arc`/`Option` fields).  The generic dispatcher is not ported
//!   yet, so no ABI depends on them.
//! * **Negative `initial_pool_size`** is passed to `CreateTexture2D` as the
//!   C `int` -> `UINT` wrap (a huge array size, which the device rejects);
//!   the descriptor-array growth uses the C `int` -> `size_t` wrap.
//!
//! # Limits
//!
//! * No real Direct3D 11 device is created: the dynamic loader
//!   (`load_functions`) is modelled by [`set_d3d11_functions`], the FFI seam.
//!   Without an installed [`FnTable`], `d3d11va_device_create` takes the C
//!   "Failed to load D3D11 library or its functions" path.
//! * The software frame copy honours the standard single-allocation video
//!   layout (`buf[0]` + `data_offset`, as produced by `av_frame_get_buffer`)
//!   and per-plane `buf[i]` layouts.  Negative linesizes are handled with
//!   signed stride arithmetic.
//! * `D3D11_TEXTURE2D_DESC` models the fields this file uses (no
//!   `MiscFlags2`); `DXGI_ADAPTER_DESC` models the fields read here.

// The IID_*/ff_hwcontext_type_* constants keep their exact C names.
#![allow(non_upper_case_globals)]

use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::buffer::{
    av_buffer_create, av_buffer_pool_buffer_get_opaque, av_buffer_pool_get, av_buffer_pool_init2,
    AVBufferPool, AVBufferRef,
};
use crate::error::averror;
use crate::frame::{AVBuffer as FrameBuffer, AVFrame, AVOpaque, AV_NUM_DATA_POINTERS};
use crate::log::{
    av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_INFO, AV_LOG_VERBOSE, AV_LOG_WARNING,
};
use crate::mem::av_max_alloc_get;
use crate::opt::{av_dict_get, c_strtol, AVDictionary, AVClass};
use crate::pixdesc_data::av_pix_fmt_desc_get;
// Pixel-format constants used by the backend.  `pub use` re-exports them so
// the module is the public seam (the crate's `pixfmt` module exports only a
// subset of the enum as named constants; the rest are defined below with
// their exact upstream integer values, release/9.1).
pub use crate::pixfmt::{
    av_pix_fmt_name, AV_PIX_FMT_BGRA, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_P010LE,
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUYV422,
};

// ======================================================================
// Error codes (POSIX errno via AVERROR(e) = -(e); error.h)
// ======================================================================

const EINVAL: i32 = averror(22);
const ENOMEM: i32 = averror(12);
/// `AVERROR_UNKNOWN` = `FFERRTAG('U','N','K','N')`.
pub const AVERROR_UNKNOWN: i32 = averror(0x534E554Eu32 as i32);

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

/// `DXGI_ERROR_NOT_FOUND` (`MAKE_HRESULT(SEVERITY_ERROR, FACILITY_DXGI, 0x2)`,
/// dxgitype.h / winerror.h: `0x887A0002`).
pub const DXGI_ERROR_NOT_FOUND: HRESULT = 0x887A_0002u32 as i32;
/// `E_INVALIDARG` (`MAKE_HRESULT(SEVERITY_ERROR, FACILITY_WIN32, ERROR_INVALID_PARAMETER)`).
pub const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;

/// `MAX_ARRAY_SIZE` (hwcontext_d3d11va.c): driver specification limits
/// `ArraySize` to 64 for decoder-bound resources.
pub const MAX_ARRAY_SIZE: i32 = 64;

// ======================================================================
// dxgiformat.h — DXGI_FORMAT (verified against Windows SDK 10.0.26100.0)
// ======================================================================

/// `DXGI_FORMAT` (dxgiformat.h), the subset this backend uses.
pub type DxgiFormat = u32;

pub const DXGI_FORMAT_UNKNOWN: DxgiFormat = 0;
pub const DXGI_FORMAT_R16G16B16A16_FLOAT: DxgiFormat = 10;
pub const DXGI_FORMAT_R10G10B10A2_UNORM: DxgiFormat = 24;
pub const DXGI_FORMAT_B8G8R8A8_UNORM: DxgiFormat = 87;
pub const DXGI_FORMAT_AYUV: DxgiFormat = 100;
pub const DXGI_FORMAT_Y410: DxgiFormat = 101;
pub const DXGI_FORMAT_Y416: DxgiFormat = 102;
pub const DXGI_FORMAT_NV12: DxgiFormat = 103;
pub const DXGI_FORMAT_P010: DxgiFormat = 104;
pub const DXGI_FORMAT_P016: DxgiFormat = 105;
pub const DXGI_FORMAT_420_OPAQUE: DxgiFormat = 106;
pub const DXGI_FORMAT_YUY2: DxgiFormat = 107;
pub const DXGI_FORMAT_Y210: DxgiFormat = 108;
pub const DXGI_FORMAT_Y216: DxgiFormat = 109;

/// `DXGI_SAMPLE_DESC` (dxgitype.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DxgiSampleDesc {
    pub count: u32,
    pub quality: u32,
}

// ======================================================================
// d3d11.h / d3dcommon.h — flags, enums, structs
// ======================================================================

/// `D3D11_FORMAT_SUPPORT_TEXTURE2D` (`D3D11_FORMAT_SUPPORT` enum, 0x20).
pub const D3D11_FORMAT_SUPPORT_TEXTURE2D: u32 = 0x20;

/// `D3D11_BIND_SHADER_RESOURCE` (0x8).
pub const D3D11_BIND_SHADER_RESOURCE: u32 = 0x8;
/// `D3D11_BIND_RENDER_TARGET` (0x20).
pub const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
/// `D3D11_BIND_UNORDERED_ACCESS` (0x80).
pub const D3D11_BIND_UNORDERED_ACCESS: u32 = 0x80;
/// `D3D11_BIND_DECODER` (0x200).
pub const D3D11_BIND_DECODER: u32 = 0x200;

/// `D3D11_RESOURCE_MISC_SHARED` (0x2).
pub const D3D11_RESOURCE_MISC_SHARED: u32 = 0x2;

/// `D3D11_CREATE_DEVICE_DEBUG` (0x2).
pub const D3D11_CREATE_DEVICE_DEBUG: u32 = 0x2;
/// `D3D11_CREATE_DEVICE_VIDEO_SUPPORT` (0x800).
pub const D3D11_CREATE_DEVICE_VIDEO_SUPPORT: u32 = 0x800;

/// `D3D11_SDK_VERSION` (7).
pub const D3D11_SDK_VERSION: u32 = 7;

/// `D3D_DRIVER_TYPE` (d3dcommon.h).
pub type D3DDriverType = u32;
pub const D3D_DRIVER_TYPE_UNKNOWN: D3DDriverType = 0;
pub const D3D_DRIVER_TYPE_HARDWARE: D3DDriverType = 1;

/// `D3D11_USAGE` (d3d11.h).
pub type D3D11Usage = u32;
pub const D3D11_USAGE_DEFAULT: D3D11Usage = 0;
pub const D3D11_USAGE_IMMUTABLE: D3D11Usage = 1;
pub const D3D11_USAGE_DYNAMIC: D3D11Usage = 2;
pub const D3D11_USAGE_STAGING: D3D11Usage = 3;

/// `D3D11_CPU_ACCESS_FLAG` (d3d11.h).
pub const D3D11_CPU_ACCESS_WRITE: u32 = 0x1_0000;
pub const D3D11_CPU_ACCESS_READ: u32 = 0x2_0000;

/// `D3D11_MAP` (d3d11.h).
pub type D3D11Map = u32;
pub const D3D11_MAP_READ: D3D11Map = 1;
pub const D3D11_MAP_WRITE: D3D11Map = 2;
pub const D3D11_MAP_READ_WRITE: D3D11Map = 3;
pub const D3D11_MAP_WRITE_DISCARD: D3D11Map = 4;
pub const D3D11_MAP_WRITE_NO_OVERWRITE: D3D11Map = 5;

/// `D3D11_TEXTURE2D_DESC` (d3d11.h), field order as in the C struct.
/// `MiscFlags2` (Win10+) is not modelled — this file never reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D11Texture2dDesc {
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub array_size: u32,
    pub format: DxgiFormat,
    pub sample_desc: DxgiSampleDesc,
    pub usage: D3D11Usage,
    pub bind_flags: u32,
    pub cpu_access_flags: u32,
    pub misc_flags: u32,
}

/// `D3D11_BOX` (d3d11.h): the source box of `CopySubresourceRegion`
/// (`NULL` = the whole subresource).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D11Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

/// `D3D11_MAPPED_SUBRESOURCE` (d3d11.h).
///
/// `pData` is modelled as a shared, mutex-guarded byte buffer: C hands out a
/// raw pointer valid until `Unmap`, the port hands out an `Arc` whose bytes
/// are the mapped region (writes are visible immediately; `unmap` is a
/// no-op for the software model).
#[derive(Clone, Debug)]
pub struct D3D11MappedSubresource {
    pub data: Arc<Mutex<Vec<u8>>>,
    pub row_pitch: u32,
    pub depth_pitch: u32,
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

// ======================================================================
// GUID / IID (dxgui.h, d3d11.h, d3d10.h, dxgidebug.h) — kept for the FFI
// seam; the trait model uses typed QueryInterface equivalents.
// ======================================================================

/// Win32 `GUID`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub const IID_IDXGIFactory2: Guid = Guid {
    data1: 0x50C83A1C,
    data2: 0x4F94,
    data3: 0x4D22,
    data4: [0x9C, 0x4E, 0x2C, 0x4A, 0x46, 0xA8, 0xD8, 0xE4],
};
pub const IID_IDXGIAdapter: Guid = Guid {
    data1: 0x2411E7E1,
    data2: 0x12AC,
    data3: 0x4CCF,
    data4: [0xBD, 0x14, 0x97, 0x98, 0xE8, 0x53, 0x4D, 0xC0],
};
pub const IID_ID3D11Device: Guid = Guid {
    data1: 0xDB6F6DDB,
    data2: 0xAC77,
    data3: 0x4E88,
    data4: [0x82, 0x53, 0x81, 0x9D, 0xF9, 0xBB, 0xF1, 0x40],
};
pub const IID_ID3D11DeviceContext: Guid = Guid {
    data1: 0xC0BFA96C,
    data2: 0xE089,
    data3: 0x44FB,
    data4: [0x8E, 0xAF, 0x26, 0xF8, 0x79, 0x61, 0x90, 0xDA],
};
pub const IID_ID3D11Texture2D: Guid = Guid {
    data1: 0x6F15AAF2,
    data2: 0xD208,
    data3: 0x4E89,
    data4: [0x9A, 0xB4, 0x48, 0x95, 0x35, 0xD3, 0x4F, 0x9C],
};
pub const IID_ID3D11VideoDevice: Guid = Guid {
    data1: 0x10EC4D5B,
    data2: 0x975A,
    data3: 0x4689,
    data4: [0xB9, 0xE4, 0xD0, 0xAA, 0xC3, 0x0F, 0xE3, 0x33],
};
pub const IID_ID3D11VideoContext: Guid = Guid {
    data1: 0x61F21C45,
    data2: 0x3C0E,
    data3: 0x4A74,
    data4: [0x9C, 0xEA, 0x67, 0x10, 0x0D, 0x9A, 0xD5, 0xE4],
};
pub const IID_ID3D10Multithread: Guid = Guid {
    data1: 0x9B7E4E00,
    data2: 0x342C,
    data3: 0x4106,
    data4: [0xA1, 0x9F, 0x4F, 0x27, 0x04, 0xF6, 0x89, 0xF0],
};
pub const IID_IDXGIDebug: Guid = Guid {
    data1: 0x119E7452,
    data2: 0xDE9E,
    data3: 0x40FE,
    data4: [0x88, 0x06, 0x88, 0xF9, 0x0C, 0x12, 0xB4, 0x41],
};

/// `DXGI_DEBUG_ALL` (dxgidebug.h): a `GUID` ("all debug providers").
pub const DXGI_DEBUG_ALL: Guid = Guid {
    data1: 0xE48AE283,
    data2: 0xDA80,
    data3: 0x490B,
    data4: [0x87, 0xE6, 0x43, 0xE9, 0xA9, 0xCF, 0xDA, 0x08],
};
/// `DXGI_DEBUG_RLO_ALL` (dxgidebug.h, 0x7).
pub const DXGI_DEBUG_RLO_ALL: u32 = 0x7;

// ======================================================================
// COM interface model (the rustmpeg-ffi seam)
// ======================================================================

/// `ID3D11Texture2D` (the subset used by hwcontext_d3d11va.c).
pub trait ID3D11Texture2D: Send + Sync {
    /// `ID3D11Texture2D_GetDesc`.
    fn get_desc(&self) -> D3D11Texture2dDesc;
    /// Downcast seam (C: the COM pointer *is* the object; Rust needs `Any`
    /// to recover the concrete type, e.g. in the [`software`] model).
    fn as_any(&self) -> &dyn Any;
}

/// `ID3D11Device` (the subset used by hwcontext_d3d11va.c).
pub trait ID3D11Device: Send + Sync {
    /// `ID3D11Device_CheckFormatSupport` (returns the support flags).
    fn check_format_support(&self, format: DxgiFormat) -> Result<u32, HRESULT>;
    /// `ID3D11Device_CreateTexture2D`.
    fn create_texture2d(
        &self,
        desc: &D3D11Texture2dDesc,
    ) -> Result<Arc<dyn ID3D11Texture2D>, HRESULT>;
    /// `ID3D11Device_GetImmediateContext`.
    fn get_immediate_context(&self) -> Option<Arc<dyn ID3D11DeviceContext>>;
    /// `ID3D11Device_QueryInterface(IID_ID3D11VideoDevice)`.
    fn query_video_device(&self) -> Result<Arc<dyn ID3D11VideoDevice>, HRESULT>;
    /// `ID3D11Device_QueryInterface(IID_ID3D10Multithread)`.
    fn query_multithread(&self) -> Result<Arc<dyn ID3D10Multithread>, HRESULT>;
}

/// `ID3D11DeviceContext` (the subset used by hwcontext_d3d11va.c).
pub trait ID3D11DeviceContext: Send + Sync {
    /// `ID3D11DeviceContext_CopySubresourceRegion`.
    #[allow(clippy::too_many_arguments)]
    fn copy_subresource_region(
        &self,
        dst: &Arc<dyn ID3D11Texture2D>,
        dst_subresource: u32,
        dst_x: u32,
        dst_y: u32,
        dst_z: u32,
        src: &Arc<dyn ID3D11Texture2D>,
        src_subresource: u32,
        src_box: Option<&D3D11Box>,
    ) -> HRESULT;
    /// `ID3D11DeviceContext_Map`.
    fn map(
        &self,
        resource: &Arc<dyn ID3D11Texture2D>,
        subresource: u32,
        map_type: D3D11Map,
        map_flags: u32,
    ) -> Result<D3D11MappedSubresource, HRESULT>;
    /// `ID3D11DeviceContext_Unmap`.
    fn unmap(&self, resource: &Arc<dyn ID3D11Texture2D>, subresource: u32);
    /// `ID3D11DeviceContext_QueryInterface(IID_ID3D11VideoContext)`.
    fn query_video_context(&self) -> Result<Arc<dyn ID3D11VideoContext>, HRESULT>;
}

/// `ID3D11VideoDevice`: marker (the file only QI's, stores and releases it).
pub trait ID3D11VideoDevice: Send + Sync {}
/// `ID3D11VideoContext`: marker (the file only QI's, stores and releases it).
pub trait ID3D11VideoContext: Send + Sync {}

/// `ID3D10Multithread` (the subset used by hwcontext_d3d11va.c).
pub trait ID3D10Multithread: Send + Sync {
    /// `ID3D10Multithread_SetMultithreadProtected`.
    fn set_multithread_protected(&self, protect: bool);
}

/// `IDXGIAdapter` / `IDXGIAdapter2` (the subset used by hwcontext_d3d11va.c).
pub trait IDXGIAdapter: Send + Sync {
    /// `IDXGIAdapter2_GetDesc`.
    fn get_desc(&self) -> Result<DxgiAdapterDesc, HRESULT>;
}

/// `IDXGIFactory2` (the subset used by hwcontext_d3d11va.c).
pub trait IDXGIFactory2: Send + Sync {
    /// `IDXGIFactory2_EnumAdapters`; `DXGI_ERROR_NOT_FOUND` when exhausted.
    fn enum_adapters(&self, index: u32) -> Result<Arc<dyn IDXGIAdapter>, HRESULT>;
}

/// `IDXGIDebug` (the subset used by hwcontext_d3d11va.c).
pub trait IDXGIDebug: Send + Sync {
    /// `IDXGIDebug_ReportLiveObjects`.
    fn report_live_objects(&self, apiid: Guid, flags: u32);
}

// ======================================================================
// Pixel formats (pixfmt.h).  The crate's `pixfmt` module exports only a
// subset of the enum as named constants; the rest are defined here with
// their exact upstream integer values (release/9.1).  The native-endian
// aliases (AV_PIX_FMT_NE) resolve to the LE variant on this host.
// ======================================================================

/// `AV_PIX_FMT_D3D11` (171).
pub const AV_PIX_FMT_D3D11: i32 = 171;
/// `AV_PIX_FMT_P010` = `AV_PIX_FMT_P010LE` (158) on LE.
pub const AV_PIX_FMT_P010: i32 = 158;
/// `AV_PIX_FMT_X2BGR10` = `AV_PIX_FMT_X2BGR10LE` (195) on LE.
pub const AV_PIX_FMT_X2BGR10: i32 = 195;
/// `AV_PIX_FMT_RGBAF16` = `AV_PIX_FMT_RGBAF16LE` (207) on LE.
pub const AV_PIX_FMT_RGBAF16: i32 = 207;
/// `AV_PIX_FMT_VUYX` (208).
pub const AV_PIX_FMT_VUYX: i32 = 208;
/// `AV_PIX_FMT_Y210` = `AV_PIX_FMT_Y210LE` (192) on LE.
pub const AV_PIX_FMT_Y210: i32 = 192;
/// `AV_PIX_FMT_XV30` = `AV_PIX_FMT_XV30LE` (214) on LE.
pub const AV_PIX_FMT_XV30: i32 = 214;
/// `AV_PIX_FMT_P016` = `AV_PIX_FMT_P016LE` (169) on LE.
pub const AV_PIX_FMT_P016: i32 = 169;
/// `AV_PIX_FMT_Y216` = `AV_PIX_FMT_Y216LE` (240) on LE.
pub const AV_PIX_FMT_Y216: i32 = 240;
/// `AV_PIX_FMT_XV48` = `AV_PIX_FMT_XV48LE` (242) on LE.
pub const AV_PIX_FMT_XV48: i32 = 242;
/// `AV_PIX_FMT_P012` = `AV_PIX_FMT_P012LE` (209) on LE.
pub const AV_PIX_FMT_P012: i32 = 209;
/// `AV_PIX_FMT_Y212` = `AV_PIX_FMT_Y212LE` (212) on LE.
pub const AV_PIX_FMT_Y212: i32 = 212;
/// `AV_PIX_FMT_XV36` = `AV_PIX_FMT_XV36LE` (216) on LE.
pub const AV_PIX_FMT_XV36: i32 = 216;

/// `supported_formats[]` (hwcontext_d3d11va.c): `(DXGI_FORMAT, AV_PIX_FMT)`.
/// The 12-bit AV formats reuse the 16-bit DXGI formats; `YUV420P` is the
/// opaque `DXGI_FORMAT_420_OPAQUE` placeholder.
pub const SUPPORTED_FORMATS: &[(DxgiFormat, i32)] = &[
    (DXGI_FORMAT_NV12, AV_PIX_FMT_NV12),
    (DXGI_FORMAT_P010, AV_PIX_FMT_P010LE),
    (DXGI_FORMAT_B8G8R8A8_UNORM, AV_PIX_FMT_BGRA),
    (DXGI_FORMAT_R10G10B10A2_UNORM, AV_PIX_FMT_X2BGR10),
    (DXGI_FORMAT_R16G16B16A16_FLOAT, AV_PIX_FMT_RGBAF16),
    (DXGI_FORMAT_AYUV, AV_PIX_FMT_VUYX),
    (DXGI_FORMAT_YUY2, AV_PIX_FMT_YUYV422),
    (DXGI_FORMAT_Y210, AV_PIX_FMT_Y210),
    (DXGI_FORMAT_Y410, AV_PIX_FMT_XV30),
    (DXGI_FORMAT_P016, AV_PIX_FMT_P016),
    (DXGI_FORMAT_Y216, AV_PIX_FMT_Y216),
    (DXGI_FORMAT_Y416, AV_PIX_FMT_XV48),
    // There is no 12bit pixel format defined in DXGI_FORMAT*, use 16bit to
    // compatible with 12 bit AV_PIX_FMT* formats.
    (DXGI_FORMAT_P016, AV_PIX_FMT_P012),
    (DXGI_FORMAT_Y216, AV_PIX_FMT_Y212),
    (DXGI_FORMAT_Y416, AV_PIX_FMT_XV36),
    // Special opaque formats. The pix_fmt is merely a place holder, as the
    // opaque format cannot be accessed directly.
    (DXGI_FORMAT_420_OPAQUE, AV_PIX_FMT_YUV420P),
];

// ======================================================================
// hwcontext_d3d11va.h — public context structs
// ======================================================================

/// `AVD3D11FrameDescriptor` (hwcontext_d3d11va.h): one pool-allocated frame.
#[derive(Clone, Default)]
pub struct AVD3D11FrameDescriptor {
    /// The texture in which the frame is located (C: `ID3D11Texture2D *`).
    pub texture: Option<Arc<dyn ID3D11Texture2D>>,
    /// The array-texture element index (C: `intptr_t`), or 0.
    pub index: isize,
}

impl std::fmt::Debug for AVD3D11FrameDescriptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVD3D11FrameDescriptor")
            .field("texture", &self.texture.is_some())
            .field("index", &self.index)
            .finish()
    }
}

/// Frame-side state of a D3D11VA frame, stored in `AVFrame.opaque`.
///
/// C keeps the pool `AVBufferRef` alive in `frame->buf[0]` (so the pool
/// cannot recycle the surface while the frame lives).  The crate's
/// `AVFrame.buf[0]` is a `frame::AVBuffer` byte copy, so the owning
/// `AVBufferRef` is stored here instead: it lives exactly as long as the
/// frame, and the pool buffer is returned only when the frame is dropped.
#[derive(Debug)]
pub struct AVD3D11FrameState {
    /// The frame descriptor (texture + array index).
    pub desc: AVD3D11FrameDescriptor,
    /// The pool buffer (kept alive for the frame's lifetime).  Never read:
    /// its purpose is the owning reference (drop returns the surface to the
    /// pool), exactly like C's `frame->buf[0]`.
    #[allow(dead_code)]
    buf: AVBufferRef,
}

impl AVD3D11FrameState {
    /// The frame descriptor.
    #[must_use]
    pub fn desc(&self) -> &AVD3D11FrameDescriptor {
        &self.desc
    }
}

/// `AVD3D11VADeviceContext` (hwcontext_d3d11va.h): allocated as
/// `AVHWDeviceContext.hwctx`.
#[derive(Default)]
pub struct AVD3D11VADeviceContext {
    /// Device used for texture creation and access (C: `ID3D11Device *`).
    pub device: Option<Arc<dyn ID3D11Device>>,
    /// Immediate context (C: `ID3D11DeviceContext *`), set from `device`.
    pub device_context: Option<Arc<dyn ID3D11DeviceContext>>,
    /// Video device (C: `ID3D11VideoDevice *`), QI'd from `device`.
    pub video_device: Option<Arc<dyn ID3D11VideoDevice>>,
    /// Video context (C: `ID3D11VideoContext *`), QI'd from `device_context`.
    pub video_context: Option<Arc<dyn ID3D11VideoContext>>,
    /// Lock callback (C: `void (*lock)(void *lock_ctx)`).
    pub lock: Option<D3D11VADeviceLockFn>,
    /// Unlock callback (C: `void (*unlock)(void *lock_ctx)`).
    pub unlock: Option<D3D11VADeviceLockFn>,
    /// Lock context (C: `void *lock_ctx`).
    pub lock_ctx: Option<Box<dyn Any + Send + Sync>>,
    /// `D3D11_TEXTURE2D_DESC.BindFlags` applied to allocated resources.
    pub bind_flags: u32,
    /// `D3D11_TEXTURE2D_DESC.MiscFlags` applied to allocated resources.
    pub misc_flags: u32,
}

impl std::fmt::Debug for AVD3D11VADeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVD3D11VADeviceContext")
            .field("device", &self.device.is_some())
            .field("device_context", &self.device_context.is_some())
            .field("video_device", &self.video_device.is_some())
            .field("video_context", &self.video_context.is_some())
            .field("has_lock", &self.lock.is_some())
            .field("bind_flags", &self.bind_flags)
            .field("misc_flags", &self.misc_flags)
            .finish()
    }
}

/// `AVD3D11VAFramesContext` (hwcontext_d3d11va.h): the public part of the
/// frames context, allocated as `AVHWFramesContext.hwctx`.
#[derive(Default)]
pub struct AVD3D11VAFramesContext {
    /// Canonical texture for pool allocation (C: `ID3D11Texture2D *`).
    pub texture: Option<Arc<dyn ID3D11Texture2D>>,
    /// `D3D11_TEXTURE2D_DESC.BindFlags` used for texture creation.
    pub bind_flags: u32,
    /// `D3D11_TEXTURE2D_DESC.MiscFlags` used for texture creation.
    pub misc_flags: u32,
    /// Per-surface descriptors (C: `AVD3D11FrameDescriptor *texture_infos`).
    pub texture_infos: Option<Vec<AVD3D11FrameDescriptor>>,
}

impl std::fmt::Debug for AVD3D11VAFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVD3D11VAFramesContext")
            .field("texture", &self.texture.is_some())
            .field("bind_flags", &self.bind_flags)
            .field("misc_flags", &self.misc_flags)
            .field("texture_infos", &self.texture_infos.as_ref().map(Vec::len))
            .finish()
    }
}

/// `D3D11VAFramesContext` (the static struct in hwcontext_d3d11va.c).
pub struct D3D11VAFramesContext {
    /// The public `AVD3D11VAFramesContext` (C: `AVD3D11VAFramesContext p`).
    pub p: AVD3D11VAFramesContext,
    pub nb_surfaces: i32,
    pub nb_surfaces_used: i32,
    pub format: DxgiFormat,
    /// Staging texture for `av_hwframe_transfer_data` (C: `ID3D11Texture2D *`).
    pub staging_texture: Option<Arc<dyn ID3D11Texture2D>>,
}

impl Default for D3D11VAFramesContext {
    fn default() -> Self {
        Self {
            p: AVD3D11VAFramesContext::default(),
            nb_surfaces: 0,
            nb_surfaces_used: 0,
            format: DXGI_FORMAT_UNKNOWN,
            staging_texture: None,
        }
    }
}

impl std::fmt::Debug for D3D11VAFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3D11VAFramesContext")
            .field("p", &self.p)
            .field("nb_surfaces", &self.nb_surfaces)
            .field("nb_surfaces_used", &self.nb_surfaces_used)
            .field("format", &self.format)
            .field("staging_texture", &self.staging_texture.is_some())
            .finish()
    }
}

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
pub type D3D11VADeviceLockFn = fn(Option<&(dyn Any + Send + Sync)>);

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
    /// Format-specific data (C: `void *hwctx`).
    pub hwctx: AVD3D11VADeviceContext,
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
            type_: hwdevice_type::D3D11VA,
            hwctx: AVD3D11VADeviceContext::default(),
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
/// `hwctx` is `Arc<Mutex<D3D11VAFramesContext>>` (see the module docs).
pub struct AVHWFramesContext {
    /// A class for logging (C: `const AVClass *av_class`).
    pub av_class: Option<Arc<AVClass>>,
    /// Reference to the parent device (C: `AVBufferRef *device_ref`).
    pub device_ref: Option<AVBufferRef>,
    /// The parent device (C: `AVHWDeviceContext *device_ctx`).
    pub device_ctx: Option<Arc<AVHWDeviceContext>>,
    /// Format-specific data (C: `void *hwctx`), shared + mutex-guarded.
    pub hwctx: Arc<Mutex<D3D11VAFramesContext>>,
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
            hwctx: Arc::new(Mutex::new(D3D11VAFramesContext::default())),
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
// Dynamic loader model (load_functions / mCreateDXGIFactory /
// mD3D11CreateDevice).  C dlopen()s d3d11.dll + dxgi.dll once; safe Rust
// cannot, so the FFI layer installs the table before the first device
// creation (the C control flow is preserved).
// ======================================================================

/// C `PFN_CREATE_DXGI_FACTORY`: `CreateDXGIFactory1(REFIID riid, void **ppFactory)`.
/// The port fixes `riid` to `IID_IDXGIFactory2` (the only value the C file uses).
pub type CreateDxgiFactoryFn =
    Arc<dyn Fn() -> Result<Arc<dyn IDXGIFactory2>, HRESULT> + Send + Sync>;
/// C `PFN_D3D11_CREATE_DEVICE`:
/// `D3D11CreateDevice(pAdapter, DriverType, Software, Flags, pFeatureLevels,
/// FeatureLevels, SDKVersion, ppDevice, pFeatureLevel, ppImmediateContext)`.
/// The port fixes `Software = NULL`, `pFeatureLevels = NULL`, `FeatureLevels = 0`,
/// `SDKVersion = D3D11_SDK_VERSION` and drops the two out-params the C file
/// ignores (the immediate context is obtained via `GetImmediateContext`).
pub type D3D11CreateDeviceFn = Arc<
    dyn Fn(Option<Arc<dyn IDXGIAdapter>>, D3DDriverType, u32) -> Result<Arc<dyn ID3D11Device>, HRESULT>
        + Send
        + Sync,
>;

/// The two function pointers C loads from d3d11.dll / dxgi.dll.
#[derive(Clone)]
pub struct FnTable {
    pub create_dxgi_factory: CreateDxgiFactoryFn,
    pub d3d11_create_device: D3D11CreateDeviceFn,
}

/// C `static AVOnce functions_loaded` + the two `static PFN_*` globals.
static FUNCTIONS: OnceLock<Option<FnTable>> = OnceLock::new();

/// C `static av_cold void load_functions(void)` (via `ff_thread_once`).
///
/// Safe-Rust model: the table is installed by [`set_d3d11_functions`] before
/// the first [`d3d11va_device_create`] call; without it the C failure path
/// ("Failed to load D3D11 library or its functions") is taken.  Once
/// initialised, the table is frozen (C loads the DLLs exactly once).
fn load_functions() -> Option<&'static FnTable> {
    FUNCTIONS.get_or_init(|| None).as_ref()
}

/// Install the D3D11 entry points (the `rustmpeg-ffi` / test seam).
///
/// Mirrors C's `load_functions()` having run: the first installation wins and
/// later calls are no-ops (the C `AVOnce` semantics).  Returns `false` if a
/// table was already initialised.
pub fn set_d3d11_functions(table: FnTable) -> bool {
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
pub struct D3D11VALockCtx {
    inner: Mutex<LockInner>,
    cv: Condvar,
}

impl D3D11VALockCtx {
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

/// C `d3d11va_default_lock`: `WaitForSingleObjectEx(ctx, INFINITE, FALSE)`.
pub fn d3d11va_default_lock(lock_ctx: Option<&(dyn Any + Send + Sync)>) {
    if let Some(ctx) = lock_ctx {
        if let Some(mutex) = ctx.downcast_ref::<D3D11VALockCtx>() {
            mutex.lock();
        }
    }
}

/// C `d3d11va_default_unlock`: `ReleaseMutex(ctx)`.
pub fn d3d11va_default_unlock(lock_ctx: Option<&(dyn Any + Send + Sync)>) {
    if let Some(ctx) = lock_ctx {
        if let Some(mutex) = ctx.downcast_ref::<D3D11VALockCtx>() {
            mutex.unlock();
        }
    }
}

// ======================================================================
// imgutils.c / imgutils.h helpers (not exported by the crate yet)
// ======================================================================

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

/// C `fill_texture_ptrs` (hwcontext_d3d11va.c, static): all four linesizes
/// are `map->RowPitch`, then `av_image_fill_pointers` over the mapped data.
fn fill_texture_ptrs(
    sw_format: i32,
    height: i32,
    map: &D3D11MappedSubresource,
) -> Result<([usize; 4], [i32; 4]), i32> {
    let linesizes = [map.row_pitch as i32; 4];
    let (offsets, _) = av_image_fill_pointers(sw_format, height, &linesizes)?;
    Ok((offsets, linesizes))
}

// ======================================================================
// Surface pool (free_texture / wrap_texture_buf / d3d11va_alloc_single /
// d3d11va_pool_alloc)
// ======================================================================

/// C `free_texture` (static): `ID3D11Texture2D_Release(opaque); av_free(data)`.
///
/// Rust: the texture `Arc` lives in the buffer *opaque* (the
/// `AVD3D11FrameDescriptor`) and is released when the buffer is dropped; the
/// data `Vec` is freed by the buffer machinery.  Nothing to do here.
fn free_texture(_opaque: Option<&mut (dyn Any + Send + Sync)>, _data: Vec<u8>) {}

/// Typed analogue of `av_realloc_f(texture_infos, nelem, sizeof(*texture_infos))`.
/// Preserves the old contents (like `realloc`), applies the `av_size_mult`
/// overflow check and the process-wide `max_alloc_size` gate, and zero-fills
/// the new elements (the crate's `av_realloc` zeroes; C writes every new
/// element before reading it).  On failure the old array is consumed (C's
/// `av_realloc_f` frees it), matching the upstream failure path.
fn grow_texture_infos(
    old: Option<Vec<AVD3D11FrameDescriptor>>,
    nelem: usize,
) -> Option<Vec<AVD3D11FrameDescriptor>> {
    let size = core::mem::size_of::<AVD3D11FrameDescriptor>();
    let bytes = size.checked_mul(nelem)?;
    if bytes > av_max_alloc_get() {
        return None;
    }
    let mut v = old.unwrap_or_default();
    if v.try_reserve_exact(nelem.saturating_sub(v.len())).is_err() {
        return None;
    }
    v.resize(nelem, AVD3D11FrameDescriptor::default());
    Some(v)
}

/// C `wrap_texture_buf` (static).  Takes ownership of one texture reference
/// (C: the `CreateTexture2D` / `AddRef` reference) and returns the pool
/// buffer.  `hwctx` is the locked frames context (C reaches it through
/// `ctx->hwctx`).
fn wrap_texture_buf(
    hwctx: &mut D3D11VAFramesContext,
    tex: Arc<dyn ID3D11Texture2D>,
    index: i32,
) -> Option<AVBufferRef> {
    // C: AVD3D11FrameDescriptor *desc = av_mallocz(sizeof(*desc));
    let mut desc = AVD3D11FrameDescriptor::default();
    let frames_hwctx = &mut hwctx.p;

    // C: if (s->nb_surfaces <= s->nb_surfaces_used) {
    // C:     frames_hwctx->texture_infos = av_realloc_f(frames_hwctx->texture_infos,
    // C:         s->nb_surfaces_used + 1, sizeof(*frames_hwctx->texture_infos));
    // C:     if (!frames_hwctx->texture_infos) { ID3D11Texture2D_Release(tex); av_free(desc); return NULL; }
    // C:     s->nb_surfaces = s->nb_surfaces_used + 1;
    // C: }
    if hwctx.nb_surfaces <= hwctx.nb_surfaces_used {
        let nelem = (hwctx.nb_surfaces_used + 1) as usize;
        match grow_texture_infos(frames_hwctx.texture_infos.take(), nelem) {
            Some(infos) => frames_hwctx.texture_infos = Some(infos),
            None => return None,
        }
        hwctx.nb_surfaces = hwctx.nb_surfaces_used + 1;
    }

    // C: frames_hwctx->texture_infos[s->nb_surfaces_used].texture = tex;
    // C: frames_hwctx->texture_infos[s->nb_surfaces_used].index = index;
    let used = hwctx.nb_surfaces_used as usize;
    if let Some(infos) = frames_hwctx.texture_infos.as_mut() {
        infos[used].texture = Some(tex.clone());
        infos[used].index = index as isize;
    }
    // C: s->nb_surfaces_used++;
    hwctx.nb_surfaces_used += 1;

    // C: desc->texture = tex; desc->index = index;
    desc.texture = Some(tex);
    desc.index = index as isize;

    // C: buf = av_buffer_create((uint8_t *)desc, sizeof(*desc), free_texture, tex, 0);
    // (the descriptor lives in the buffer opaque; data is the zeroed placeholder)
    let data = vec![0u8; core::mem::size_of::<AVD3D11FrameDescriptor>()];
    let opaque: Option<crate::buffer::AVBufferOpaque> = Some(Box::new(desc));
    av_buffer_create(data, Some(free_texture), opaque, 0)
}

/// C `d3d11va_alloc_single` (static): allocate one non-array texture.
fn d3d11va_alloc_single(
    hwctx: &mut D3D11VAFramesContext,
    width: i32,
    height: i32,
    device: &AVD3D11VADeviceContext,
) -> Option<AVBufferRef> {
    // C: D3D11_TEXTURE2D_DESC texDesc = { .Width = ctx->width, ... };
    let tex_desc = D3D11Texture2dDesc {
        width: width as u32,
        height: height as u32,
        mip_levels: 1,
        format: hwctx.format,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        array_size: 1,
        usage: D3D11_USAGE_DEFAULT,
        bind_flags: hwctx.p.bind_flags,
        misc_flags: hwctx.p.misc_flags,
        ..Default::default()
    };
    // C: hr = ID3D11Device_CreateTexture2D(device_hwctx->device, &texDesc, NULL, &tex);
    let device = device.device.as_ref()?;
    match device.create_texture2d(&tex_desc) {
        Ok(tex) => wrap_texture_buf(hwctx, tex, 0),
        Err(hr) => {
            // C: av_log(ctx, AV_LOG_ERROR, "Could not create the texture (%lx)\n", (long)hr);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Could not create the texture ({:x})\n", hr as u32),
            );
            None
        }
    }
}

/// The pool opaque: C passes the `AVHWFramesContext *` itself as the pool
/// opaque and reaches `ctx->hwctx`, `ctx->width`, `ctx->height` and
/// `ctx->device_ctx` through it.  The port shares the locked hwctx plus the
/// read-only fields the allocator needs.
struct PoolOpaque {
    hwctx: Arc<Mutex<D3D11VAFramesContext>>,
    width: i32,
    height: i32,
    device: Arc<AVHWDeviceContext>,
}

/// C `d3d11va_pool_alloc` (static, the `av_buffer_pool_init2` allocator).
fn d3d11va_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    _size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let pool_opaque = opaque.downcast_mut::<PoolOpaque>()?;
    let device = pool_opaque.device.clone();
    let width = pool_opaque.width;
    let height = pool_opaque.height;
    let mut hwctx = pool_opaque
        .hwctx
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // C: D3D11VAFramesContext *s = ctx->hwctx; AVD3D11VAFramesContext *hwctx = &s->p;
    if hwctx.p.texture.is_none() {
        // C: if (!hwctx->texture) return d3d11va_alloc_single(ctx);
        return d3d11va_alloc_single(&mut hwctx, width, height, &device.hwctx);
    }

    // C: ID3D11Texture2D_GetDesc(hwctx->texture, &texDesc);
    let tex_desc = hwctx.p.texture.as_ref()?.get_desc();

    // C: if (s->nb_surfaces_used >= texDesc.ArraySize) { av_log(ctx, AV_LOG_ERROR,
    // C:     "Static surface pool size exceeded.\n"); return NULL; }
    if hwctx.nb_surfaces_used >= tex_desc.array_size as i32 {
        av_log(None, AV_LOG_ERROR, "Static surface pool size exceeded.\n");
        return None;
    }

    // C: ID3D11Texture2D_AddRef(hwctx->texture);
    let tex = hwctx.p.texture.as_ref()?.clone();
    let index = hwctx.nb_surfaces_used;
    wrap_texture_buf(&mut hwctx, tex, index)
}

// ======================================================================
// frames_uninit / frames_get_constraints / frames_init / get_buffer
// ======================================================================

/// C `d3d11va_frames_uninit` (static).
pub fn d3d11va_frames_uninit(ctx: &mut AVHWFramesContext) {
    let mut hwctx = ctx
        .hwctx
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // C: if (frames_hwctx->texture) ID3D11Texture2D_Release(frames_hwctx->texture);
    // C: frames_hwctx->texture = NULL;
    hwctx.p.texture = None;

    // C: if (s->staging_texture) ID3D11Texture2D_Release(s->staging_texture);
    // C: s->staging_texture = NULL;
    hwctx.staging_texture = None;

    // C: av_freep(&frames_hwctx->texture_infos);
    hwctx.p.texture_infos = None;
}

/// C `d3d11va_frames_get_constraints` (static).
pub fn d3d11va_frames_get_constraints(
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
    for &(d3d_format, pix_fmt) in SUPPORTED_FORMATS {
        // C: UINT format_support = 0;
        // C: hr = ID3D11Device_CheckFormatSupport(device, format, &format_support);
        // C: if (SUCCEEDED(hr) && (format_support & D3D11_FORMAT_SUPPORT_TEXTURE2D)) ...
        if let Ok(format_support) = device.check_format_support(d3d_format) {
            if format_support & D3D11_FORMAT_SUPPORT_TEXTURE2D != 0 {
                valid_sw_formats.push(pix_fmt);
            }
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
    valid_hw_formats.push(AV_PIX_FMT_D3D11);
    valid_hw_formats.push(AV_PIX_FMT_NONE);
    constraints.valid_hw_formats = Some(valid_hw_formats);

    0
}

/// C `d3d11va_frames_init` (static).
pub fn d3d11va_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    let device = match ctx.device_ctx.as_ref() {
        Some(d) => d.clone(),
        None => return EINVAL,
    };
    let device_hwctx = &device.hwctx;
    let width = ctx.width;
    let height = ctx.height;
    let sw_format = ctx.sw_format;
    let mut hwctx = ctx
        .hwctx
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // C: for (i = 0; i < FF_ARRAY_ELEMS(supported_formats); i++) { ... }
    let mut format = None;
    for &(d3d_format, pix_fmt) in SUPPORTED_FORMATS {
        if sw_format == pix_fmt {
            format = Some(d3d_format);
            break;
        }
    }
    let format = match format {
        Some(f) => f,
        None => {
            // C: av_log(ctx, AV_LOG_ERROR, "Unsupported pixel format: %s\n", av_get_pix_fmt_name(ctx->sw_format));
            let name = av_pix_fmt_name(sw_format).unwrap_or("unknown");
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Unsupported pixel format: {}\n", name),
            );
            return EINVAL;
        }
    };
    hwctx.format = format;

    // C: hwctx->BindFlags |= device_hwctx->BindFlags;
    // C: hwctx->MiscFlags |= device_hwctx->MiscFlags;
    hwctx.p.bind_flags |= device_hwctx.bind_flags;
    hwctx.p.misc_flags |= device_hwctx.misc_flags;

    // C: if (s->format == DXGI_FORMAT_420_OPAQUE)
    // C:     hwctx->BindFlags &= ~D3D11_BIND_SHADER_RESOURCE;
    if format == DXGI_FORMAT_420_OPAQUE {
        hwctx.p.bind_flags &= !D3D11_BIND_SHADER_RESOURCE;
    }

    // C: ctx->initial_pool_size = FFMIN(ctx->initial_pool_size, MAX_ARRAY_SIZE);
    ctx.initial_pool_size = ctx.initial_pool_size.min(MAX_ARRAY_SIZE);

    // C: texDesc = (D3D11_TEXTURE2D_DESC){ ... .ArraySize = ctx->initial_pool_size, ... };
    let tex_desc = D3D11Texture2dDesc {
        width: width as u32,
        height: height as u32,
        mip_levels: 1,
        format,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        array_size: ctx.initial_pool_size as u32,
        usage: D3D11_USAGE_DEFAULT,
        bind_flags: hwctx.p.bind_flags,
        misc_flags: hwctx.p.misc_flags,
        ..Default::default()
    };

    if let Some(texture) = hwctx.p.texture.clone() {
        // C: ID3D11Texture2D_GetDesc(hwctx->texture, &texDesc2);
        let tex_desc2 = texture.get_desc();
        // C: if (texDesc.Width != texDesc2.Width || ... ) { "User-provided texture has mismatching parameters" }
        if tex_desc.width != tex_desc2.width
            || tex_desc.height != tex_desc2.height
            || tex_desc.format != tex_desc2.format
        {
            av_log(
                None,
                AV_LOG_ERROR,
                "User-provided texture has mismatching parameters\n",
            );
            return EINVAL;
        }
        // C: ctx->initial_pool_size = texDesc2.ArraySize;
        // C: hwctx->BindFlags = texDesc2.BindFlags;
        // C: hwctx->MiscFlags = texDesc2.MiscFlags;
        ctx.initial_pool_size = tex_desc2.array_size as i32;
        hwctx.p.bind_flags = tex_desc2.bind_flags;
        hwctx.p.misc_flags = tex_desc2.misc_flags;
    } else if tex_desc.array_size > 0 {
        // C: hr = ID3D11Device_CreateTexture2D(device_hwctx->device, &texDesc, NULL, &hwctx->texture);
        match device_hwctx.device.as_ref() {
            Some(dev) => match dev.create_texture2d(&tex_desc) {
                Ok(texture) => hwctx.p.texture = Some(texture),
                Err(hr) => {
                    // C: av_log(ctx, AV_LOG_ERROR, "Could not create the texture (%lx)\n", (long)hr);
                    av_log(
                        None,
                        AV_LOG_ERROR,
                        &format!("Could not create the texture ({:x})\n", hr as u32),
                    );
                    return AVERROR_UNKNOWN;
                }
            },
            None => return EINVAL,
        }
    }

    // C: hwctx->texture_infos = av_realloc_f(NULL, ctx->initial_pool_size, sizeof(*hwctx->texture_infos));
    // C: if (!hwctx->texture_infos) return AVERROR(ENOMEM);
    // (C passes the int as size_t; a negative value wraps to a huge nelem and
    // fails the av_size_mult / max_alloc gate -> ENOMEM.)
    let pool_size = ctx.initial_pool_size as usize;
    match grow_texture_infos(None, pool_size) {
        Some(infos) => hwctx.p.texture_infos = Some(infos),
        None => return ENOMEM,
    }
    // C: s->nb_surfaces = ctx->initial_pool_size;
    hwctx.nb_surfaces = ctx.initial_pool_size;
    hwctx.nb_surfaces_used = 0;

    // C: ffhwframesctx(ctx)->pool_internal =
    // C:     av_buffer_pool_init2(sizeof(AVD3D11FrameDescriptor), ctx, d3d11va_pool_alloc, NULL);
    // C: if (!ffhwframesctx(ctx)->pool_internal) return AVERROR(ENOMEM);
    let pool_opaque: Option<crate::buffer::AVBufferOpaque> = Some(Box::new(PoolOpaque {
        hwctx: ctx.hwctx.clone(),
        width,
        height,
        device: device.clone(),
    }));
    let alloc: crate::buffer::AVBufferPoolAlloc2 = d3d11va_pool_alloc;
    match av_buffer_pool_init2(
        core::mem::size_of::<AVD3D11FrameDescriptor>(),
        pool_opaque,
        alloc,
        None,
    ) {
        Some(pool) => ctx.pool_internal = Some(pool),
        None => return ENOMEM,
    }

    0
}

/// C `d3d11va_get_buffer` (static).
///
/// The port additionally wires `frame.hw_frames_ctx` (C's generic
/// `av_hwframe_get_buffer()` does `frame->hw_frames_ctx = av_buffer_ref(hwframe_ref)`
/// immediately before calling `frames_get_buffer`) and stores the descriptor
/// in `AVFrame.opaque` (see the module docs).
pub fn d3d11va_get_buffer(ctx: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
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

    // C: desc = (AVD3D11FrameDescriptor *)frame->buf[0]->data;
    // The crate's buffer pool wraps the allocator's buffer and moves the
    // original opaque (the descriptor) into its internal PoolRelease, so the
    // descriptor is recovered with av_buffer_pool_buffer_get_opaque (which
    // unwraps the PoolRelease) rather than av_buffer_get_opaque.
    let desc = av_buffer_pool_buffer_get_opaque(&buf)
        .and_then(|o| o.downcast_ref::<AVD3D11FrameDescriptor>())
        .cloned()
        .unwrap_or_default();

    // C: frame->data[0] = (uint8_t *)desc->texture;
    // C: frame->data[1] = (uint8_t *)desc->index;
    // (modelled: the descriptor lives in frame.opaque; data_offset[1] carries
    // the array index like C's data[1])
    // Snapshot the pool buffer's data before moving the AVBufferRef into the
    // frame state (C's frame->buf[0] *is* the pool buffer; the port keeps the
    // owning AVBufferRef in frame.opaque and a byte copy in frame.buf[0]).
    let buf_data = buf.data().to_vec();
    frame.opaque = AVOpaque::new(AVD3D11FrameState { desc: desc.clone(), buf });
    frame.data_offset[0] = 0;
    frame.data_offset[1] = desc.index as usize;

    // C: frame->buf[0] = ... (the pool buffer's data, bridged to the frame
    // crate's AVBuffer; the owning AVBufferRef lives in frame.opaque)
    frame.buf[0] = Some(FrameBuffer::from_bytes(&buf_data));

    // C: frame->format  = AV_PIX_FMT_D3D11;
    frame.format = AV_PIX_FMT_D3D11;
    // C: frame->width   = ctx->width;
    frame.width = ctx.width;
    // C: frame->height  = ctx->height;
    frame.height = ctx.height;

    // Generic av_hwframe_get_buffer(): frame->hw_frames_ctx = av_buffer_ref(hwframe_ref)
    frame.hw_frames_ctx = Some(FrameBuffer::from_bytes(&ctx.id.to_le_bytes()));

    0
}

/// C `d3d11va_transfer_get_formats` (static).
pub fn d3d11va_transfer_get_formats(
    ctx: &mut AVHWFramesContext,
    _dir: i32,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    let hwctx = ctx
        .hwctx
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // C: fmts = av_malloc_array(2, sizeof(*fmts));
    let mut fmts: Vec<i32> = Vec::new();
    if fmts.try_reserve_exact(2).is_err() {
        return ENOMEM;
    }
    // C: fmts[0] = ctx->sw_format;
    // C: fmts[1] = AV_PIX_FMT_NONE;
    fmts.push(ctx.sw_format);
    fmts.push(AV_PIX_FMT_NONE);

    // C: // Don't signal support for opaque formats. Actual access would fail.
    // C: if (s->format == DXGI_FORMAT_420_OPAQUE) fmts[0] = AV_PIX_FMT_NONE;
    if hwctx.format == DXGI_FORMAT_420_OPAQUE {
        fmts[0] = AV_PIX_FMT_NONE;
    }

    // C: *formats = fmts;
    *formats = Some(fmts);
    0
}

/// C `d3d11va_create_staging_texture` (static).  `hwctx` is the locked
/// frames context; the device context is borrowed from the device.
fn d3d11va_create_staging_texture(
    hwctx: &mut D3D11VAFramesContext,
    device_hwctx: &AVD3D11VADeviceContext,
    width: i32,
    height: i32,
    format: DxgiFormat,
) -> i32 {
    // C: D3D11_TEXTURE2D_DESC texDesc = { .Width = ctx->width, ... .Usage = D3D11_USAGE_STAGING,
    // C:   .CPUAccessFlags = D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE };
    let tex_desc = D3D11Texture2dDesc {
        width: width as u32,
        height: height as u32,
        mip_levels: 1,
        format,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        array_size: 1,
        usage: D3D11_USAGE_STAGING,
        bind_flags: 0,
        cpu_access_flags: D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE,
        misc_flags: 0,
    };
    // C: hr = ID3D11Device_CreateTexture2D(device_hwctx->device, &texDesc, NULL, &s->staging_texture);
    let device = match device_hwctx.device.as_ref() {
        Some(d) => d,
        None => return AVERROR_UNKNOWN,
    };
    match device.create_texture2d(&tex_desc) {
        Ok(texture) => {
            hwctx.staging_texture = Some(texture);
            0
        }
        Err(hr) => {
            // C: av_log(ctx, AV_LOG_ERROR, "Could not create the staging texture (%lx)\n", (long)hr);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Could not create the staging texture ({:x})\n", hr as u32),
            );
            // C: return AVERROR_UNKNOWN;
            AVERROR_UNKNOWN
        }
    }
}

/// C `d3d11va_transfer_data` (static, both `transfer_data_to` and
/// `transfer_data_from`).
pub fn d3d11va_transfer_data(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    // C: AVD3D11VADeviceContext *device_hwctx = ctx->device_ctx->hwctx;
    let device = match ctx.device_ctx.clone() {
        Some(d) => d,
        None => return EINVAL,
    };
    let device_hwctx = &device.hwctx;
    let sw_format = ctx.sw_format;
    let ctx_id = ctx.id;

    // C: int download = src->format == AV_PIX_FMT_D3D11;
    let download = src.format == AV_PIX_FMT_D3D11;
    // C: const AVFrame *frame = download ? src : dst;
    // C: const AVFrame *other = download ? dst : src;
    // (explicit reborrows: `dst` is still owned here and passed on below)
    let frame: &AVFrame = if download { src } else { &*dst };
    let other: &AVFrame = if download { &*dst } else { src };

    // C: ID3D11Resource *texture = (ID3D11Resource *)(ID3D11Texture2D *)frame->data[0];
    // C: int index = (intptr_t)frame->data[1];
    let frame_desc = match frame.opaque.get::<AVD3D11FrameState>() {
        Some(s) => s.desc.clone(),
        None => return EINVAL,
    };
    let texture = match frame_desc.texture.clone() {
        Some(t) => t,
        None => return EINVAL,
    };
    let index = frame_desc.index;

    // C: int w = FFMIN(dst->width,  src->width);
    // C: int h = FFMIN(dst->height, src->height);
    let w = dst.width.min(src.width);
    let h = dst.height.min(src.height);

    // C: if (frame->hw_frames_ctx->data != (uint8_t *)ctx || other->format != ctx->sw_format)
    // C:     return AVERROR(EINVAL);
    if !frame_matches_ctx(frame, ctx_id) || other.format != sw_format {
        return EINVAL;
    }

    // C: device_hwctx->lock(device_hwctx->lock_ctx);
    if let Some(lock) = device_hwctx.lock {
        lock(device_hwctx.lock_ctx.as_deref());
    }

    let device_context = match device_hwctx.device_context.clone() {
        Some(c) => c,
        None => {
            if let Some(unlock) = device_hwctx.unlock {
                unlock(device_hwctx.lock_ctx.as_deref());
            }
            return AVERROR_UNKNOWN;
        }
    };

    let ret = transfer_data_locked(
        ctx, device_hwctx, &device_context, download, &texture, index, w, h, dst, src,
    );

    // C: device_hwctx->unlock(device_hwctx->lock_ctx);
    if let Some(unlock) = device_hwctx.unlock {
        unlock(device_hwctx.lock_ctx.as_deref());
    }
    ret
}

/// The locked body of `d3d11va_transfer_data` (C holds the device lock
/// across this whole region).
#[allow(clippy::too_many_arguments)]
fn transfer_data_locked(
    ctx: &mut AVHWFramesContext,
    device_hwctx: &AVD3D11VADeviceContext,
    device_context: &Arc<dyn ID3D11DeviceContext>,
    download: bool,
    texture: &Arc<dyn ID3D11Texture2D>,
    index: isize,
    w: i32,
    h: i32,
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

    // C: if (!s->staging_texture) {
    // C:     ID3D11Texture2D_GetDesc((ID3D11Texture2D *)texture, &desc);
    // C:     res = d3d11va_create_staging_texture(ctx, desc.Format);
    // C:     if (res < 0) return res;   // (upstream: without unlock — see module docs)
    // C: }
    if hwctx.staging_texture.is_none() {
        let tex_desc = texture.get_desc();
        let res = d3d11va_create_staging_texture(
            &mut hwctx,
            device_hwctx,
            width,
            height,
            tex_desc.format,
        );
        if res < 0 {
            return res;
        }
    }

    // C: staging = (ID3D11Resource *)s->staging_texture;
    let staging = match hwctx.staging_texture.clone() {
        Some(s) => s,
        None => return AVERROR_UNKNOWN,
    };

    // C: ID3D11Texture2D_GetDesc(s->staging_texture, &desc);
    let desc = staging.get_desc();

    if download {
        // C: ID3D11DeviceContext_CopySubresourceRegion(device_context,
        // C:     staging, 0, 0, 0, 0, texture, index, NULL);
        device_context.copy_subresource_region(&staging, 0, 0, 0, 0, texture, index as u32, None);

        // C: hr = ID3D11DeviceContext_Map(device_context, staging, 0, D3D11_MAP_READ, 0, &map);
        let map = match device_context.map(&staging, 0, D3D11_MAP_READ, 0) {
            Ok(m) => m,
            Err(hr) => return map_failed(hr),
        };

        // C: fill_texture_ptrs(map_data, map_linesize, ctx, &desc, &map);
        let (map_offsets, map_linesizes) = match fill_texture_ptrs(sw_format, desc.height as i32, &map) {
            Ok(v) => v,
            Err(e) => {
                device_context.unmap(&staging, 0);
                return e;
            }
        };

        // C: av_image_copy2(dst->data, dst->linesize, map_data, map_linesize, ctx->sw_format, w, h);
        {
            let map_data = map.data.lock().unwrap_or_else(|e| e.into_inner());
            copy_frame_planes(dst, map_data.as_slice(), &map_offsets, &map_linesizes, sw_format, w, h);
        }

        // C: ID3D11DeviceContext_Unmap(device_context, staging, 0);
        device_context.unmap(&staging, 0);
    } else {
        // C: hr = ID3D11DeviceContext_Map(device_context, staging, 0, D3D11_MAP_WRITE, 0, &map);
        let map = match device_context.map(&staging, 0, D3D11_MAP_WRITE, 0) {
            Ok(m) => m,
            Err(hr) => return map_failed(hr),
        };

        // C: fill_texture_ptrs(map_data, map_linesize, ctx, &desc, &map);
        let (map_offsets, map_linesizes) = match fill_texture_ptrs(sw_format, desc.height as i32, &map) {
            Ok(v) => v,
            Err(e) => {
                device_context.unmap(&staging, 0);
                return e;
            }
        };

        // C: av_image_copy2(map_data, map_linesize, src->data, src->linesize, ctx->sw_format, w, h);
        {
            let mut map_data = map.data.lock().unwrap_or_else(|e| e.into_inner());
            copy_frame_planes_into(map_data.as_mut_slice(), &map_offsets, &map_linesizes, src, sw_format, w, h);
        }

        // C: ID3D11DeviceContext_Unmap(device_context, staging, 0);
        device_context.unmap(&staging, 0);

        // C: ID3D11DeviceContext_CopySubresourceRegion(device_context,
        // C:     texture, index, 0, 0, 0, staging, 0, NULL);
        device_context.copy_subresource_region(texture, index as u32, 0, 0, 0, &staging, 0, None);
    }

    0
}

/// C `map_failed:` label: log + `AVERROR_UNKNOWN` (the caller unlocks).
fn map_failed(hr: HRESULT) -> i32 {
    // C: av_log(ctx, AV_LOG_ERROR, "Unable to lock D3D11VA surface (%lx)\n", (long)hr);
    av_log(
        None,
        AV_LOG_ERROR,
        &format!("Unable to lock D3D11VA surface ({:x})\n", hr as u32),
    );
    AVERROR_UNKNOWN
}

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
                db, doff, dls,
                src_buf, src_offsets[0], src_linesizes[0],
                width as usize, height,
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
            db, doff, dls,
            src_buf, src_offsets[i], src_linesizes[i],
            bwidth, ph,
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
                dst_buf, dst_offsets[0], dst_linesizes[0],
                sb.as_slice(), soff, sls,
                width as usize, height,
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
            dst_buf, dst_offsets[i], dst_linesizes[i],
            sb.as_slice(), soff, sls,
            bwidth, ph,
        );
    }
}

// ======================================================================
// device_init / device_uninit / find_adapter_by_vendor_id / device_create
// ======================================================================

/// C `d3d11va_device_init` (static).
pub fn d3d11va_device_init(hwdev: &mut AVHWDeviceContext) -> i32 {
    let device_hwctx = &mut hwdev.hwctx;

    // C: if (!device_hwctx->lock) { ... CreateMutex ... }
    if device_hwctx.lock.is_none() {
        // C: device_hwctx->lock_ctx = CreateMutex(NULL, 0, NULL);
        // C: if (device_hwctx->lock_ctx == INVALID_HANDLE_VALUE) { ... AVERROR(EINVAL); }
        // (CreateMutex actually returns NULL on failure — the C check is dead
        // code; the port's recursive mutex is infallible.)
        device_hwctx.lock_ctx = Some(Box::new(D3D11VALockCtx::new()));
        device_hwctx.lock = Some(d3d11va_default_lock);
        device_hwctx.unlock = Some(d3d11va_default_unlock);
    }

    // C: if (!device_hwctx->device_context) {
    // C:     ID3D11Device_GetImmediateContext(device_hwctx->device, &device_hwctx->device_context);
    // C:     if (!device_hwctx->device_context) return AVERROR_UNKNOWN;
    // C: }
    if device_hwctx.device_context.is_none() {
        let context = match device_hwctx.device.as_ref() {
            Some(d) => d.get_immediate_context(),
            None => None,
        };
        match context {
            Some(c) => device_hwctx.device_context = Some(c),
            None => return AVERROR_UNKNOWN,
        }
    }

    // C: if (!device_hwctx->video_device) {
    // C:     hr = ID3D11Device_QueryInterface(device_hwctx->device, &IID_ID3D11VideoDevice, ...);
    // C:     if (FAILED(hr)) return AVERROR_UNKNOWN;
    // C: }
    // (C spells the macro ID3D11DeviceContext_QueryInterface but passes the
    // device; both vtables share the IUnknown layout.)
    if device_hwctx.video_device.is_none() {
        let video_device = match device_hwctx.device.as_ref() {
            Some(d) => d.query_video_device(),
            None => Err(AVERROR_UNKNOWN),
        };
        match video_device {
            Ok(v) => device_hwctx.video_device = Some(v),
            Err(_) => return AVERROR_UNKNOWN,
        }
    }

    // C: if (!device_hwctx->video_context) {
    // C:     hr = ID3D11DeviceContext_QueryInterface(device_hwctx->device_context, &IID_ID3D11VideoContext, ...);
    // C:     if (FAILED(hr)) return AVERROR_UNKNOWN;
    // C: }
    if device_hwctx.video_context.is_none() {
        let video_context = match device_hwctx.device_context.as_ref() {
            Some(c) => c.query_video_context(),
            None => Err(AVERROR_UNKNOWN),
        };
        match video_context {
            Ok(v) => device_hwctx.video_context = Some(v),
            Err(_) => return AVERROR_UNKNOWN,
        }
    }

    0
}

/// C `d3d11va_device_uninit` (static).
pub fn d3d11va_device_uninit(hwdev: &mut AVHWDeviceContext) {
    let device_hwctx = &mut hwdev.hwctx;

    // C: if (device_hwctx->device) { ID3D11Device_Release(device); device = NULL; }
    device_hwctx.device = None;
    // C: if (device_hwctx->device_context) { ID3D11DeviceContext_Release(...); ... = NULL; }
    device_hwctx.device_context = None;
    // C: if (device_hwctx->video_device) { ID3D11VideoDevice_Release(...); ... = NULL; }
    device_hwctx.video_device = None;
    // C: if (device_hwctx->video_context) { ID3D11VideoContext_Release(...); ... = NULL; }
    device_hwctx.video_context = None;

    // C: if (device_hwctx->lock == d3d11va_default_lock) {
    // C:     CloseHandle(device_hwctx->lock_ctx);
    // C:     device_hwctx->lock_ctx = INVALID_HANDLE_VALUE;
    // C:     device_hwctx->lock = NULL;
    // C: }
    // (unlock is deliberately left set, as in C.  The fn-pointer identity
    // check is done via usize casts: rustc's function-pointer comparison
    // lint forbids `==` on fn pointers.)
    if let Some(lock) = device_hwctx.lock {
        if lock as usize == d3d11va_default_lock as usize {
            device_hwctx.lock_ctx = None;
            device_hwctx.lock = None;
        }
    }
}

/// C `d3d11va_device_find_adapter_by_vendor_id` (static).
fn d3d11va_device_find_adapter_by_vendor_id(
    creation_flags: u32,
    vendor_id: &str,
    create_device: &D3D11CreateDeviceFn,
    create_factory: &CreateDxgiFactoryFn,
) -> i32 {
    // C: long int id = strtol(vendor_id, NULL, 0);
    let (id, _) = c_strtol(vendor_id, 0);

    // C: hr = mCreateDXGIFactory(&IID_IDXGIFactory2, (void **)&factory);
    let factory = match create_factory() {
        Ok(f) => f,
        Err(_) => {
            // C: av_log(ctx, AV_LOG_ERROR, "CreateDXGIFactory returned error\n"); return -1;
            av_log(None, AV_LOG_ERROR, "CreateDXGIFactory returned error\n");
            return -1;
        }
    };

    // C: while (IDXGIFactory2_EnumAdapters(factory, adapter_id++, &adapter) != DXGI_ERROR_NOT_FOUND) {
    let mut adapter_id: u32 = 0;
    loop {
        let adapter_res = factory.enum_adapters(adapter_id);
        adapter_id += 1; // C post-increment
        let adapter: Option<Arc<dyn IDXGIAdapter>> = match adapter_res {
            Ok(a) => Some(a),
            Err(hr) if hr == DXGI_ERROR_NOT_FOUND => break,
            // C: any other result still enters the body with a failed/NULL adapter
            Err(_) => None,
        };

        // C: hr = mD3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, NULL, flags, NULL, 0,
        // C:     D3D11_SDK_VERSION, &device, NULL, NULL);
        let device = match create_device(adapter.clone(), D3D_DRIVER_TYPE_UNKNOWN, creation_flags) {
            Ok(d) => d,
            Err(_) => {
                // C: av_log(ctx, AV_LOG_DEBUG, "D3D11CreateDevice returned error, try next adapter\n");
                // C: IDXGIAdapter_Release(adapter); continue;
                av_log(
                    None,
                    AV_LOG_DEBUG,
                    "D3D11CreateDevice returned error, try next adapter\n",
                );
                continue;
            }
        };

        // C: hr = IDXGIAdapter2_GetDesc(adapter, &adapter_desc);
        let desc = adapter.as_ref().and_then(|a| a.get_desc().ok());
        // C: ID3D11Device_Release(device); IDXGIAdapter_Release(adapter);
        drop(device);
        if desc.is_none() {
            // C: if (FAILED(hr)) { av_log(ctx, AV_LOG_DEBUG, "IDXGIAdapter2_GetDesc returned error, try next adapter\n"); continue; }
            av_log(
                None,
                AV_LOG_DEBUG,
                "IDXGIAdapter2_GetDesc returned error, try next adapter\n",
            );
            continue;
        }
        let desc = desc.unwrap();
        // C: else if (adapter_desc.VendorId == id) { IDXGIFactory2_Release(factory); return adapter_id - 1; }
        // (c_strtol returns c_long: i32 on Windows, i64 on LP64; compare in i64.)
        if desc.vendor_id as i64 == i64::from(id) {
            return adapter_id as i32 - 1;
        }
    }

    // C: IDXGIFactory2_Release(factory); return -1;
    -1
}

/// C `d3d11va_device_create` (static).
pub fn d3d11va_device_create(
    ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    let device_hwctx = &mut ctx.hwctx;

    // C: UINT creationFlags = D3D11_CREATE_DEVICE_VIDEO_SUPPORT;
    let mut creation_flags: u32 = D3D11_CREATE_DEVICE_VIDEO_SUPPORT;
    // C: int is_debug = !!av_dict_get(opts, "debug", NULL, 0);
    let is_debug = av_dict_get(opts, "debug", None, 0).is_some();
    // C: int adapter = -1;
    let mut adapter: i32 = -1;

    // C: if (is_debug) { creationFlags |= D3D11_CREATE_DEVICE_DEBUG; av_log(...); }
    if is_debug {
        creation_flags |= D3D11_CREATE_DEVICE_DEBUG;
        av_log(None, AV_LOG_INFO, "Enabling d3d11 debugging.\n");
    }

    // C: if ((ret = ff_thread_once(&functions_loaded, load_functions)) != 0) return AVERROR_UNKNOWN;
    // C: if (!mD3D11CreateDevice || !mCreateDXGIFactory) { ... AVERROR_UNKNOWN; }
    let functions = match load_functions() {
        Some(f) => f,
        None => {
            av_log(
                None,
                AV_LOG_ERROR,
                "Failed to load D3D11 library or its functions\n",
            );
            return AVERROR_UNKNOWN;
        }
    };

    // C: if (device) { adapter = atoi(device); }
    if let Some(device) = device {
        // C atoi: stops at the first non-digit, 0 on failure.
        let (v, _) = c_strtol(device, 10);
        adapter = v as i32;
    } else {
        // C: AVDictionaryEntry *e = av_dict_get(opts, "vendor_id", NULL, 0);
        // C: if (e && e->value) { adapter = d3d11va_device_find_adapter_by_vendor_id(...); ... }
        if let Some(e) = av_dict_get(opts, "vendor_id", None, 0) {
            if let Some(value) = e.value.as_deref() {
                adapter = d3d11va_device_find_adapter_by_vendor_id(
                    creation_flags,
                    value,
                    &functions.d3d11_create_device,
                    &functions.create_dxgi_factory,
                );
                // C: if (adapter < 0) { av_log(... "Failed to find d3d11va adapter by vendor id %s\n" ...); return AVERROR_UNKNOWN; }
                if adapter < 0 {
                    av_log(
                        None,
                        AV_LOG_ERROR,
                        &format!("Failed to find d3d11va adapter by vendor id {}\n", value),
                    );
                    return AVERROR_UNKNOWN;
                }
            }
        }
    }

    // C: if (adapter >= 0) { ... mCreateDXGIFactory ... EnumAdapters(adapter, &pAdapter) ... }
    let mut p_adapter: Option<Arc<dyn IDXGIAdapter>> = None;
    if adapter >= 0 {
        // C: av_log(ctx, AV_LOG_VERBOSE, "Selecting d3d11va adapter %d\n", adapter);
        av_log(
            None,
            AV_LOG_VERBOSE,
            &format!("Selecting d3d11va adapter {}\n", adapter),
        );
        // C: hr = mCreateDXGIFactory(&IID_IDXGIFactory2, (void **)&pDXGIFactory);
        match (functions.create_dxgi_factory)() {
            Ok(factory) => {
                // C: if (FAILED(IDXGIFactory2_EnumAdapters(pDXGIFactory, adapter, &pAdapter))) pAdapter = NULL;
                // C: IDXGIFactory2_Release(pDXGIFactory);
                if let Ok(a) = factory.enum_adapters(adapter as u32) {
                    p_adapter = Some(a);
                }
            }
            Err(_) => {}
        }
    }

    // C: if (pAdapter) { hr = IDXGIAdapter2_GetDesc(pAdapter, &desc);
    //   if (!FAILED(hr)) av_log(ctx, AV_LOG_INFO, "Using device %04x:%04x (%ls).\n", ...); }
    if let Some(adapter) = p_adapter.as_ref() {
        if let Ok(desc) = adapter.get_desc() {
            // C: %04x:%04x (%ls) — Description is WCHAR[128].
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

    // C: hr = mD3D11CreateDevice(pAdapter, pAdapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
    //   NULL, creationFlags, NULL, 0, D3D11_SDK_VERSION, &device_hwctx->device, NULL, NULL);
    let driver_type = if p_adapter.is_some() {
        D3D_DRIVER_TYPE_UNKNOWN
    } else {
        D3D_DRIVER_TYPE_HARDWARE
    };
    let created = (functions.d3d11_create_device)(p_adapter.clone(), driver_type, creation_flags);
    // C: if (pAdapter) IDXGIAdapter_Release(pAdapter);
    drop(p_adapter);
    let created = match created {
        Ok(d) => d,
        Err(hr) => {
            // C: av_log(ctx, AV_LOG_ERROR, "Failed to create Direct3D device (%lx)\n", (long)hr);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Failed to create Direct3D device ({:x})\n", hr as u32),
            );
            return AVERROR_UNKNOWN;
        }
    };
    device_hwctx.device = Some(created);

    // C: hr = ID3D11Device_QueryInterface(device_hwctx->device, &IID_ID3D10Multithread, (void **)&pMultithread);
    // C: if (SUCCEEDED(hr)) { ID3D10Multithread_SetMultithreadProtected(pMultithread, TRUE);
    // C:     ID3D10Multithread_Release(pMultithread); }
    if let Some(device) = device_hwctx.device.as_ref() {
        if let Ok(multithread) = device.query_multithread() {
            multithread.set_multithread_protected(true);
        }
    }

    // C: #if !HAVE_UWP && HAVE_DXGIDEBUG_H
    // C: if (is_debug) { LoadLibrary("dxgidebug.dll"); ... DXGIGetDebugInterface ...
    // C:     IDXGIDebug_ReportLiveObjects(dxgi_debug, DXGI_DEBUG_ALL, DXGI_DEBUG_RLO_ALL); ... }
    // The port models the debug layer through the optional IDXGIDebug trait
    // object installed on the device (see `set_dxgi_debug`); without one the
    // C block is a no-op (dxgidebug.dll absent).
    if is_debug {
        if let Some(debug) = dxgi_debug() {
            debug.report_live_objects(DXGI_DEBUG_ALL, DXGI_DEBUG_RLO_ALL);
            av_log(None, AV_LOG_INFO, "Enabled dxgi debugging.\n");
        } else {
            av_log(None, AV_LOG_WARNING, "Failed getting dxgi debug interface.\n");
        }
    }

    // C: if (av_dict_get(opts, "SHADER", NULL, 0)) device_hwctx->BindFlags |= D3D11_BIND_SHADER_RESOURCE;
    if av_dict_get(opts, "SHADER", None, 0).is_some() {
        device_hwctx.bind_flags |= D3D11_BIND_SHADER_RESOURCE;
    }
    // C: if (av_dict_get(opts, "UAV", NULL, 0)) device_hwctx->BindFlags |= D3D11_BIND_UNORDERED_ACCESS;
    if av_dict_get(opts, "UAV", None, 0).is_some() {
        device_hwctx.bind_flags |= D3D11_BIND_UNORDERED_ACCESS;
    }
    // C: if (av_dict_get(opts, "RTV", NULL, 0)) device_hwctx->BindFlags |= D3D11_BIND_RENDER_TARGET;
    if av_dict_get(opts, "RTV", None, 0).is_some() {
        device_hwctx.bind_flags |= D3D11_BIND_RENDER_TARGET;
    }
    // C: if (av_dict_get(opts, "SHARED", NULL, 0)) device_hwctx->MiscFlags |= D3D11_RESOURCE_MISC_SHARED;
    if av_dict_get(opts, "SHARED", None, 0).is_some() {
        device_hwctx.misc_flags |= D3D11_RESOURCE_MISC_SHARED;
    }

    0
}

/// Optional `IDXGIDebug` installed by the FFI layer (the C block loads
/// dxgidebug.dll lazily when `debug` is set).
static DXGI_DEBUG: OnceLock<Option<Arc<dyn IDXGIDebug>>> = OnceLock::new();

/// Install the `IDXGIDebug` implementation (FFI seam for the `debug` option).
pub fn set_dxgi_debug(debug: Option<Arc<dyn IDXGIDebug>>) -> bool {
    DXGI_DEBUG.get_or_init(|| debug).is_none()
}

fn dxgi_debug() -> Option<Arc<dyn IDXGIDebug>> {
    DXGI_DEBUG.get_or_init(|| None).clone()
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
pub fn d3d11va_frames_ctx_wire_pool(ctx: &mut AVHWFramesContext) {
    if ctx.pool.is_none() {
        if let Some(pool) = ctx.pool_internal.take() {
            ctx.pool = Some(pool);
        }
    }
}

// ======================================================================
// const HWContextType ff_hwcontext_type_d3d11va
// ======================================================================

/// `const HWContextType ff_hwcontext_type_d3d11va` (hwcontext_d3d11va.c).
pub const ff_hwcontext_type_d3d11va: HWContextType = HWContextType {
    type_: hwdevice_type::D3D11VA,
    name: "D3D11VA",
    pix_fmts: &[AV_PIX_FMT_D3D11, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<AVD3D11VADeviceContext>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: core::mem::size_of::<D3D11VAFramesContext>(),
    device_create: Some(d3d11va_device_create),
    device_derive: None,
    device_init: Some(d3d11va_device_init),
    device_uninit: Some(d3d11va_device_uninit),
    frames_get_constraints: Some(d3d11va_frames_get_constraints),
    frames_init: Some(d3d11va_frames_init),
    frames_uninit: Some(d3d11va_frames_uninit),
    frames_get_buffer: Some(d3d11va_get_buffer),
    transfer_buffer_alloc: None,
    transfer_get_formats: Some(d3d11va_transfer_get_formats),
    transfer_data_to: Some(d3d11va_transfer_data),
    transfer_data_from: Some(d3d11va_transfer_data),
    map_to: None,
    map_from: None,
    frames_derive_to: None,
    frames_derive_from: None,
};

// ======================================================================
// software — CPU-backed reference model of the COM interfaces
// ======================================================================

/// CPU-backed reference model of the D3D11/DXGI interfaces used by this
/// module.  It backs the COM traits with plain CPU memory so the hwcontext
/// logic (constraints, pooling, staging-texture transfer, device creation)
/// can be exercised without a GPU, and serves as the reference for the
/// `rustmpeg-ffi` implementation.
///
/// This is **not** a real Direct3D 11 implementation: `CreateTexture2D`
/// allocates a byte buffer, `Map` hands it out, `CopySubresourceRegion`
/// copies bytes.  `RowPitch` is the maximum plane linesize aligned up to
/// `pitch_align` (D3D11 guarantees at least 4-byte alignment).
pub mod software {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::AtomicBool;

    /// One CPU-backed `ID3D11Texture2D`.
    pub struct SoftwareTexture {
        desc: D3D11Texture2dDesc,
        row_pitch: u32,
        /// One backing store per array element (subresource).
        slices: Vec<Arc<Mutex<Vec<u8>>>>,
    }

    impl SoftwareTexture {
        /// Build a texture; panics if the backing store would overflow.
        pub fn new(desc: &D3D11Texture2dDesc, pitch_align: u32) -> Self {
            let row_pitch = texture_row_pitch(desc, pitch_align);
            let slice_size = texture_slice_size(desc, row_pitch);
            let count = desc.array_size.max(1) as usize;
            let mut slices = Vec::new();
            for _ in 0..count {
                slices.push(Arc::new(Mutex::new(vec![0u8; slice_size])));
            }
            Self {
                desc: *desc,
                row_pitch,
                slices,
            }
        }

        /// The texture description.
        #[must_use]
        pub fn desc(&self) -> &D3D11Texture2dDesc {
            &self.desc
        }

        /// The `RowPitch` returned by `Map`.
        #[must_use]
        pub fn row_pitch(&self) -> u32 {
            self.row_pitch
        }

        /// The backing store of array element `i` (the mapped region).
        #[must_use]
        pub fn slice(&self, i: usize) -> Option<Arc<Mutex<Vec<u8>>>> {
            self.slices.get(i).cloned()
        }

        /// Number of array elements (subresources).
        #[must_use]
        pub fn slice_count(&self) -> usize {
            self.slices.len()
        }
    }

    impl ID3D11Texture2D for SoftwareTexture {
        fn get_desc(&self) -> D3D11Texture2dDesc {
            self.desc
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    /// `RowPitch` for a texture: the maximum plane linesize of the matching
    /// software format, aligned up to `pitch_align`.
    fn texture_row_pitch(desc: &D3D11Texture2dDesc, pitch_align: u32) -> u32 {
        let sw = SUPPORTED_FORMATS
            .iter()
            .find(|(d, _)| *d == desc.format)
            .map(|(_, p)| *p);
        let max_row = sw
            .and_then(|f| crate::imgutils::av_image_fill_linesizes(f, desc.width as i32).ok())
            .map(|ls| ls.iter().copied().max().unwrap_or(0))
            .unwrap_or(0)
            .max(0) as u32;
        let align = pitch_align.max(1);
        max_row.div_ceil(align) * align
    }

    /// Backing-store size of one array element: the sum of the plane sizes
    /// (a semi-planar NV12/P010 texture is `row_pitch * height * 3/2`, a
    /// packed format `row_pitch * height`).  Computed with the crate's
    /// `av_image_fill_plane_sizes` so chroma subsampling is honoured.
    fn texture_slice_size(desc: &D3D11Texture2dDesc, row_pitch: u32) -> usize {
        let sw = SUPPORTED_FORMATS
            .iter()
            .find(|(d, _)| *d == desc.format)
            .map(|(_, p)| *p);
        let Some(sw) = sw else {
            return 0;
        };
        let linesizes = [row_pitch as i32; 4];
        crate::imgutils::av_image_fill_plane_sizes(sw, desc.height as i32, &linesizes)
            .map(|s| s.iter().map(|&v| v.max(0) as usize).sum::<usize>())
            .unwrap_or(0)
    }

    /// Shared state of the software device + immediate context.
    pub struct SoftwareInner {
        pub format_support: HashMap<DxgiFormat, u32>,
        pub pitch_align: u32,
        textures: Mutex<Vec<Arc<SoftwareTexture>>>,
        pub video_device: Arc<SoftwareVideoDevice>,
        pub video_context: Arc<SoftwareVideoContext>,
        pub multithread: Arc<SoftwareMultithread>,
    }

    /// Software `ID3D11Device`.
    pub struct SoftwareDevice {
        inner: Arc<SoftwareInner>,
        immediate_context: Arc<SoftwareDeviceContext>,
    }

    /// Software `ID3D11DeviceContext`.
    pub struct SoftwareDeviceContext {
        inner: Arc<SoftwareInner>,
    }

    /// Software `ID3D11VideoDevice` (marker).
    pub struct SoftwareVideoDevice;
    /// Software `ID3D11VideoContext` (marker).
    pub struct SoftwareVideoContext;

    impl ID3D11VideoDevice for SoftwareVideoDevice {}
    impl ID3D11VideoContext for SoftwareVideoContext {}

    /// Software `ID3D10Multithread`.
    pub struct SoftwareMultithread {
        /// Set by `SetMultithreadProtected(TRUE)` (device_create).
        pub protected: AtomicBool,
    }

    impl SoftwareMultithread {
        /// New, unprotected.
        #[must_use]
        pub fn new() -> Self {
            Self {
                protected: AtomicBool::new(false),
            }
        }
    }

    impl Default for SoftwareMultithread {
        fn default() -> Self {
            Self::new()
        }
    }

    impl ID3D10Multithread for SoftwareMultithread {
        fn set_multithread_protected(&self, protect: bool) {
            self.protected.store(protect, Ordering::SeqCst);
        }
    }

    impl SoftwareDevice {
        /// Create a software device + its immediate context.
        #[must_use]
        pub fn new(
            format_support: HashMap<DxgiFormat, u32>,
            pitch_align: u32,
        ) -> (Arc<Self>, Arc<SoftwareDeviceContext>) {
            let inner = Arc::new(SoftwareInner {
                format_support,
                pitch_align,
                textures: Mutex::new(Vec::new()),
                video_device: Arc::new(SoftwareVideoDevice),
                video_context: Arc::new(SoftwareVideoContext),
                multithread: Arc::new(SoftwareMultithread::new()),
            });
            let context = Arc::new(SoftwareDeviceContext {
                inner: inner.clone(),
            });
            let device = Arc::new(Self {
                inner,
                immediate_context: context.clone(),
            });
            (device, context)
        }

        /// The immediate context (also returned by `GetImmediateContext`).
        #[must_use]
        pub fn context(&self) -> Arc<SoftwareDeviceContext> {
            self.immediate_context.clone()
        }

        /// The `ID3D10Multithread` object (to observe `device_create`).
        #[must_use]
        pub fn multithread(&self) -> Arc<SoftwareMultithread> {
            self.inner.multithread.clone()
        }

        /// All textures created through this device (test inspection).
        #[must_use]
        pub fn textures(&self) -> Vec<Arc<SoftwareTexture>> {
            self.inner
                .textures
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }
    }

    impl ID3D11Device for SoftwareDevice {
        fn check_format_support(&self, format: DxgiFormat) -> Result<u32, HRESULT> {
            Ok(self
                .inner
                .format_support
                .get(&format)
                .copied()
                .unwrap_or(0))
        }

        fn create_texture2d(
            &self,
            desc: &D3D11Texture2dDesc,
        ) -> Result<Arc<dyn ID3D11Texture2D>, HRESULT> {
            // D3D11 rejects array sizes / sizes that overflow the allocation.
            let row_pitch = texture_row_pitch(desc, self.inner.pitch_align);
            let slice = texture_slice_size(desc, row_pitch);
            let count = desc.array_size.max(1) as usize;
            let total = slice.checked_mul(count).ok_or(E_INVALIDARG)?;
            if total > (1usize << 30) {
                return Err(E_INVALIDARG);
            }
            let texture = SoftwareTexture::new(desc, self.inner.pitch_align);
            let arc = Arc::new(texture);
            self.inner
                .textures
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(arc.clone());
            Ok(arc as Arc<dyn ID3D11Texture2D>)
        }

        fn get_immediate_context(&self) -> Option<Arc<dyn ID3D11DeviceContext>> {
            Some(self.immediate_context.clone())
        }

        fn query_video_device(&self) -> Result<Arc<dyn ID3D11VideoDevice>, HRESULT> {
            Ok(self.inner.video_device.clone())
        }

        fn query_multithread(&self) -> Result<Arc<dyn ID3D10Multithread>, HRESULT> {
            Ok(self.inner.multithread.clone())
        }
    }

    impl ID3D11DeviceContext for SoftwareDeviceContext {
        fn copy_subresource_region(
            &self,
            dst: &Arc<dyn ID3D11Texture2D>,
            dst_subresource: u32,
            dst_x: u32,
            dst_y: u32,
            _dst_z: u32,
            src: &Arc<dyn ID3D11Texture2D>,
            src_subresource: u32,
            src_box: Option<&D3D11Box>,
        ) -> HRESULT {
            let dst_tex = match dst.as_any().downcast_ref::<SoftwareTexture>() {
                Some(t) => t,
                None => return E_INVALIDARG,
            };
            let src_tex = match src.as_any().downcast_ref::<SoftwareTexture>() {
                Some(t) => t,
                None => return E_INVALIDARG,
            };
            let dst_slice = match dst_tex.slices.get(dst_subresource as usize) {
                Some(s) => s,
                None => return E_INVALIDARG,
            };
            let src_slice = match src_tex.slices.get(src_subresource as usize) {
                Some(s) => s,
                None => return E_INVALIDARG,
            };
            // Self-copy (never produced by the hwcontext transfer path, but
            // guard against locking the same mutex twice).
            if Arc::ptr_eq(src_slice, dst_slice) {
                let snapshot = src_slice
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let mut dst_data = dst_slice.lock().unwrap_or_else(|e| e.into_inner());
                let n = snapshot.len().min(dst_data.len());
                dst_data[..n].copy_from_slice(&snapshot[..n]);
                return 0;
            }
            let mut dst_data = dst_slice.lock().unwrap_or_else(|e| e.into_inner());
            let src_data = src_slice.lock().unwrap_or_else(|e| e.into_inner());
            match src_box {
                // C passes NULL: copy the whole source subresource.  Honour
                // both row pitches (the hwcontext path always uses matching
                // pitches, but the software model handles mismatched ones
                // row-by-row like D3D11).
                None => {
                    let src_pitch = src_tex.row_pitch as usize;
                    let dst_pitch = dst_tex.row_pitch as usize;
                    if src_pitch == 0 || dst_pitch == 0 {
                        return 0;
                    }
                    let rows = (src_data.len() / src_pitch).min(dst_data.len() / dst_pitch);
                    let n = src_pitch.min(dst_pitch);
                    for row in 0..rows {
                        let sy = row * src_pitch;
                        let dy = row * dst_pitch;
                        dst_data[dy..dy + n].copy_from_slice(&src_data[sy..sy + n]);
                    }
                }
                Some(b) => {
                    let rows = b.bottom.saturating_sub(b.top);
                    let cols = b.right.saturating_sub(b.left);
                    for row in 0..rows as usize {
                        let sy = (b.top as usize + row) * src_tex.row_pitch as usize
                            + b.left as usize;
                        let dy = (dst_y as usize + row) * dst_tex.row_pitch as usize
                            + dst_x as usize;
                        let n = cols as usize;
                        if sy + n <= src_data.len() && dy + n <= dst_data.len() {
                            dst_data[dy..dy + n].copy_from_slice(&src_data[sy..sy + n]);
                        }
                    }
                }
            }
            0
        }

        fn map(
            &self,
            resource: &Arc<dyn ID3D11Texture2D>,
            subresource: u32,
            _map_type: D3D11Map,
            _map_flags: u32,
        ) -> Result<D3D11MappedSubresource, HRESULT> {
            let tex = match resource.as_any().downcast_ref::<SoftwareTexture>() {
                Some(t) => t,
                None => return Err(E_INVALIDARG),
            };
            let slice = match tex.slices.get(subresource as usize) {
                Some(s) => s.clone(),
                None => return Err(E_INVALIDARG),
            };
            Ok(D3D11MappedSubresource {
                data: slice,
                row_pitch: tex.row_pitch,
                depth_pitch: 0,
            })
        }

        fn unmap(&self, _resource: &Arc<dyn ID3D11Texture2D>, _subresource: u32) {}

        fn query_video_context(&self) -> Result<Arc<dyn ID3D11VideoContext>, HRESULT> {
            Ok(self.inner.video_context.clone())
        }
    }

    /// Software `IDXGIAdapter`.
    pub struct SoftwareAdapter {
        pub desc: DxgiAdapterDesc,
    }

    impl IDXGIAdapter for SoftwareAdapter {
        fn get_desc(&self) -> Result<DxgiAdapterDesc, HRESULT> {
            Ok(self.desc.clone())
        }
    }

    /// Software `IDXGIFactory2`.
    pub struct SoftwareFactory {
        pub adapters: Vec<Arc<SoftwareAdapter>>,
    }

    impl IDXGIFactory2 for SoftwareFactory {
        fn enum_adapters(&self, index: u32) -> Result<Arc<dyn IDXGIAdapter>, HRESULT> {
            self.adapters
                .get(index as usize)
                .map(|a| a.clone() as Arc<dyn IDXGIAdapter>)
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
    /// `D3D11CreateDevice` call creates a fresh software device with the
    /// given format-support map, and `CreateDXGIFactory` returns a factory
    /// with one adapter.  Used by the tests and as the FFI reference.
    #[must_use]
    pub fn software_fn_table(
        format_support: HashMap<DxgiFormat, u32>,
        pitch_align: u32,
    ) -> FnTable {
        let support = format_support.clone();
        FnTable {
            create_dxgi_factory: Arc::new(move || {
                let factory = SoftwareFactory::one_adapter(
                    0x10DE,
                    0x1234,
                    "Software Adapter",
                );
                Ok(Arc::new(factory) as Arc<dyn IDXGIFactory2>)
            }),
            d3d11_create_device: Arc::new(move |_adapter, _driver_type, _flags| {
                let (device, _context) = SoftwareDevice::new(support.clone(), pitch_align);
                Ok(device as Arc<dyn ID3D11Device>)
            }),
        }
    }

    /// Format-support map with every `DXGI_FORMAT` this backend uses reporting
    /// `D3D11_FORMAT_SUPPORT_TEXTURE2D` (a fully capable WARP-like device).
    #[must_use]
    pub fn full_format_support() -> HashMap<DxgiFormat, u32> {
        let mut m = HashMap::new();
        for &(d3d_format, _) in SUPPORTED_FORMATS {
            m.insert(d3d_format, D3D11_FORMAT_SUPPORT_TEXTURE2D);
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
    use software::*;
    use std::collections::HashMap;
    use crate::pixfmt::AV_PIX_FMT_YUV444P;

    /// The function table / dxgi-debug statics are process-global; serialize
    /// the tests that touch them (like mem.rs does for av_max_alloc).
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn install_software_functions() {
        let _ = set_d3d11_functions(software_fn_table(full_format_support(), 4));
    }

    /// A fully-initialized software device context (device + lock + QI's).
    fn make_device_ctx() -> Arc<AVHWDeviceContext> {
        let (device, context) = SoftwareDevice::new(full_format_support(), 4);
        let mut ctx = AVHWDeviceContext::default();
        ctx.hwctx.device = Some(device);
        ctx.hwctx.device_context = Some(context);
        ctx.hwctx.lock_ctx = Some(Box::new(D3D11VALockCtx::new()));
        ctx.hwctx.lock = Some(d3d11va_default_lock);
        ctx.hwctx.unlock = Some(d3d11va_default_unlock);
        Arc::new(ctx)
    }

    /// A frames context over `device` for `sw_format` at `w`x`h`.
    fn make_frames_ctx(device: &Arc<AVHWDeviceContext>, sw_format: i32, w: i32, h: i32) -> AVHWFramesContext {
        let mut ctx = AVHWFramesContext::default();
        ctx.device_ctx = Some(device.clone());
        ctx.format = AV_PIX_FMT_D3D11;
        ctx.sw_format = sw_format;
        ctx.width = w;
        ctx.height = h;
        ctx.initial_pool_size = 0;
        ctx
    }

    #[test]
    fn constants_match_windows_sdk() {
        // dxgiformat.h (Windows SDK 10.0.26100.0)
        assert_eq!(DXGI_FORMAT_NV12, 103);
        assert_eq!(DXGI_FORMAT_P010, 104);
        assert_eq!(DXGI_FORMAT_P016, 105);
        assert_eq!(DXGI_FORMAT_420_OPAQUE, 106);
        assert_eq!(DXGI_FORMAT_YUY2, 107);
        assert_eq!(DXGI_FORMAT_Y210, 108);
        assert_eq!(DXGI_FORMAT_Y216, 109);
        assert_eq!(DXGI_FORMAT_AYUV, 100);
        assert_eq!(DXGI_FORMAT_Y410, 101);
        assert_eq!(DXGI_FORMAT_Y416, 102);
        assert_eq!(DXGI_FORMAT_B8G8R8A8_UNORM, 87);
        assert_eq!(DXGI_FORMAT_R10G10B10A2_UNORM, 24);
        assert_eq!(DXGI_FORMAT_R16G16B16A16_FLOAT, 10);
        // d3d11.h
        assert_eq!(D3D11_FORMAT_SUPPORT_TEXTURE2D, 0x20);
        assert_eq!(D3D11_BIND_SHADER_RESOURCE, 0x8);
        assert_eq!(D3D11_BIND_RENDER_TARGET, 0x20);
        assert_eq!(D3D11_BIND_UNORDERED_ACCESS, 0x80);
        assert_eq!(D3D11_BIND_DECODER, 0x200);
        assert_eq!(D3D11_RESOURCE_MISC_SHARED, 0x2);
        assert_eq!(D3D11_CREATE_DEVICE_DEBUG, 0x2);
        assert_eq!(D3D11_CREATE_DEVICE_VIDEO_SUPPORT, 0x800);
        assert_eq!(D3D11_SDK_VERSION, 7);
        assert_eq!(D3D11_CPU_ACCESS_WRITE, 0x1_0000);
        assert_eq!(D3D11_CPU_ACCESS_READ, 0x2_0000);
        assert_eq!(D3D11_MAP_READ, 1);
        assert_eq!(D3D11_MAP_WRITE, 2);
        assert_eq!(D3D11_USAGE_DEFAULT, 0);
        assert_eq!(D3D11_USAGE_STAGING, 3);
        assert_eq!(D3D_DRIVER_TYPE_UNKNOWN, 0);
        assert_eq!(D3D_DRIVER_TYPE_HARDWARE, 1);
        assert_eq!(DXGI_ERROR_NOT_FOUND, 0x887A_0002u32 as i32);
        assert_eq!(E_INVALIDARG, 0x8007_0057u32 as i32);
        assert_eq!(MAX_ARRAY_SIZE, 64);
        // HRESULT helpers
        assert!(succeeded(0));
        assert!(succeeded(1));
        assert!(!succeeded(-1));
        assert!(failed(-1));
        assert!(!failed(0));
    }

    #[test]
    fn supported_formats_table() {
        // The exact upstream table (16 entries, order matters).
        let expected: &[(DxgiFormat, i32)] = &[
            (103, AV_PIX_FMT_NV12),
            (104, AV_PIX_FMT_P010LE),
            (87, AV_PIX_FMT_BGRA),
            (24, AV_PIX_FMT_X2BGR10),
            (10, AV_PIX_FMT_RGBAF16),
            (100, AV_PIX_FMT_VUYX),
            (107, AV_PIX_FMT_YUYV422),
            (108, AV_PIX_FMT_Y210),
            (101, AV_PIX_FMT_XV30),
            (105, AV_PIX_FMT_P016),
            (109, AV_PIX_FMT_Y216),
            (102, AV_PIX_FMT_XV48),
            (105, AV_PIX_FMT_P012),
            (109, AV_PIX_FMT_Y212),
            (102, AV_PIX_FMT_XV36),
            (106, AV_PIX_FMT_YUV420P),
        ];
        assert_eq!(SUPPORTED_FORMATS, expected);
        // The 12-bit formats reuse the 16-bit DXGI formats.
        assert_eq!(SUPPORTED_FORMATS[12].0, SUPPORTED_FORMATS[9].0);
        assert_eq!(SUPPORTED_FORMATS[13].0, SUPPORTED_FORMATS[10].0);
        assert_eq!(SUPPORTED_FORMATS[14].0, SUPPORTED_FORMATS[11].0);
    }

    #[test]
    fn pix_fmt_constants_match_upstream() {
        assert_eq!(AV_PIX_FMT_D3D11, 171);
        assert_eq!(AV_PIX_FMT_X2BGR10, 195);
        assert_eq!(AV_PIX_FMT_RGBAF16, 207);
        assert_eq!(AV_PIX_FMT_VUYX, 208);
        assert_eq!(AV_PIX_FMT_Y210, 192);
        assert_eq!(AV_PIX_FMT_XV30, 214);
        assert_eq!(AV_PIX_FMT_P016, 169);
        assert_eq!(AV_PIX_FMT_Y216, 240);
        assert_eq!(AV_PIX_FMT_XV48, 242);
        assert_eq!(AV_PIX_FMT_P012, 209);
        assert_eq!(AV_PIX_FMT_Y212, 212);
        assert_eq!(AV_PIX_FMT_XV36, 216);
        // Native-endian aliases used by the table.
        assert_eq!(AV_PIX_FMT_P010LE, 158);
        assert_eq!(AV_PIX_FMT_NV12, 23);
        assert_eq!(AV_PIX_FMT_BGRA, 28);
        assert_eq!(AV_PIX_FMT_YUYV422, 1);
        assert_eq!(AV_PIX_FMT_YUV420P, 0);
    }

    #[test]
    fn hwcontext_type_metadata() {
        assert_eq!(ff_hwcontext_type_d3d11va.type_, hwdevice_type::D3D11VA);
        assert_eq!(ff_hwcontext_type_d3d11va.type_, 7);
        assert_eq!(ff_hwcontext_type_d3d11va.name, "D3D11VA");
        assert_eq!(ff_hwcontext_type_d3d11va.pix_fmts, &[AV_PIX_FMT_D3D11, AV_PIX_FMT_NONE]);
        assert!(ff_hwcontext_type_d3d11va.device_create.is_some());
        assert!(ff_hwcontext_type_d3d11va.device_init.is_some());
        assert!(ff_hwcontext_type_d3d11va.device_uninit.is_some());
        assert!(ff_hwcontext_type_d3d11va.frames_get_constraints.is_some());
        assert!(ff_hwcontext_type_d3d11va.frames_init.is_some());
        assert!(ff_hwcontext_type_d3d11va.frames_uninit.is_some());
        assert!(ff_hwcontext_type_d3d11va.frames_get_buffer.is_some());
        assert!(ff_hwcontext_type_d3d11va.transfer_get_formats.is_some());
        assert!(ff_hwcontext_type_d3d11va.transfer_data_to.is_some());
        assert!(ff_hwcontext_type_d3d11va.transfer_data_from.is_some());
        assert!(ff_hwcontext_type_d3d11va.device_derive.is_none());
        assert!(ff_hwcontext_type_d3d11va.map_to.is_none());
        assert!(ff_hwcontext_type_d3d11va.map_from.is_none());
        assert_eq!(ff_hwcontext_type_d3d11va.device_hwconfig_size, 0);
    }

    #[test]
    fn frames_get_constraints_full_support() {
        let mut device = make_device_ctx();
        let mut constraints = AVHWFramesConstraints::default();
        let ret = d3d11va_frames_get_constraints(
            Arc::get_mut(&mut device).unwrap(),
            None,
            &mut constraints,
        );
        assert_eq!(ret, 0);
        let sw = constraints.valid_sw_formats.as_ref().unwrap();
        // All 16 formats + the AV_PIX_FMT_NONE terminator.
        assert_eq!(sw.len(), SUPPORTED_FORMATS.len() + 1);
        for (i, &(_, pix)) in SUPPORTED_FORMATS.iter().enumerate() {
            assert_eq!(sw[i], pix);
        }
        assert_eq!(sw[SUPPORTED_FORMATS.len()], AV_PIX_FMT_NONE);
        let hw = constraints.valid_hw_formats.as_ref().unwrap();
        assert_eq!(hw, &[AV_PIX_FMT_D3D11, AV_PIX_FMT_NONE]);
    }

    #[test]
    fn frames_get_constraints_partial_support() {
        let mut device = AVHWDeviceContext::default();
        let (dev, _ctx) = SoftwareDevice::new(HashMap::new(), 4);
        device.hwctx.device = Some(dev);
        let mut constraints = AVHWFramesConstraints::default();
        let ret = d3d11va_frames_get_constraints(&mut device, None, &mut constraints);
        assert_eq!(ret, 0);
        // No format support -> only the terminator.
        assert_eq!(constraints.valid_sw_formats.as_deref(), Some(&[AV_PIX_FMT_NONE][..]));
        assert_eq!(
            constraints.valid_hw_formats.as_deref(),
            Some(&[AV_PIX_FMT_D3D11, AV_PIX_FMT_NONE][..])
        );
    }

    #[test]
    fn frames_get_constraints_no_device() {
        let mut device = AVHWDeviceContext::default();
        let mut constraints = AVHWFramesConstraints::default();
        // C would crash; the safe port returns EINVAL.
        assert_eq!(
            d3d11va_frames_get_constraints(&mut device, None, &mut constraints),
            EINVAL
        );
    }

    #[test]
    fn frames_init_nv12_pool() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        ctx.initial_pool_size = 4;
        let ret = d3d11va_frames_init(&mut ctx);
        assert_eq!(ret, 0);
        let hwctx = ctx.hwctx.lock().unwrap();
        assert_eq!(hwctx.format, DXGI_FORMAT_NV12);
        assert_eq!(hwctx.nb_surfaces, 4);
        assert_eq!(hwctx.nb_surfaces_used, 0);
        assert!(hwctx.p.texture.is_some());
        assert_eq!(hwctx.p.texture_infos.as_ref().unwrap().len(), 4);
        assert!(ctx.pool_internal.is_some());
        drop(hwctx);
        // The created array texture has ArraySize = initial_pool_size.
        let tex = ctx
            .hwctx
            .lock()
            .unwrap()
            .p
            .texture
            .as_ref()
            .unwrap()
            .get_desc();
        assert_eq!(tex.array_size, 4);
        assert_eq!(tex.width, 64);
        assert_eq!(tex.height, 64);
        assert_eq!(tex.format, DXGI_FORMAT_NV12);
        assert_eq!(tex.usage, D3D11_USAGE_DEFAULT);
    }

    #[test]
    fn frames_init_pool_size_clamped_to_max_array_size() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        ctx.initial_pool_size = 1000; // > MAX_ARRAY_SIZE
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        assert_eq!(ctx.initial_pool_size, MAX_ARRAY_SIZE);
        let hwctx = ctx.hwctx.lock().unwrap();
        assert_eq!(hwctx.nb_surfaces, MAX_ARRAY_SIZE);
        assert_eq!(hwctx.p.texture.as_ref().unwrap().get_desc().array_size, MAX_ARRAY_SIZE as u32);
    }

    #[test]
    fn frames_init_zero_pool_allocates_single_textures() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        ctx.initial_pool_size = 0;
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        let hwctx = ctx.hwctx.lock().unwrap();
        // No array texture; the pool falls back to per-frame textures.
        assert!(hwctx.p.texture.is_none());
        assert_eq!(hwctx.nb_surfaces, 0);
        assert_eq!(hwctx.p.texture_infos.as_ref().unwrap().len(), 0);
    }

    #[test]
    fn frames_init_unsupported_format() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_YUV444P, 64, 64);
        assert_eq!(d3d11va_frames_init(&mut ctx), EINVAL);
    }

    #[test]
    fn frames_init_bind_flags_merge_and_opaque() {
        // SHADER_RESOURCE is merged from the device and removed for 420_OPAQUE.
        let mut device = make_device_ctx();
        let device_mut = Arc::get_mut(&mut device).unwrap();
        device_mut.hwctx.bind_flags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_DECODER;
        device_mut.hwctx.misc_flags = D3D11_RESOURCE_MISC_SHARED;

        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        {
            let hwctx = ctx.hwctx.lock().unwrap();
            assert_eq!(
                hwctx.p.bind_flags,
                D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_DECODER
            );
            assert_eq!(hwctx.p.misc_flags, D3D11_RESOURCE_MISC_SHARED);
        }

        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_YUV420P, 64, 64);
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        let hwctx = ctx.hwctx.lock().unwrap();
        assert_eq!(hwctx.format, DXGI_FORMAT_420_OPAQUE);
        // D3D11_BIND_SHADER_RESOURCE removed, D3D11_BIND_DECODER kept.
        assert_eq!(hwctx.p.bind_flags, D3D11_BIND_DECODER);
        assert_eq!(hwctx.p.misc_flags, D3D11_RESOURCE_MISC_SHARED);
    }

    #[test]
    fn frames_init_user_texture_mismatch() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        // User-provided texture with different dimensions.
        let (dev, _c) = SoftwareDevice::new(full_format_support(), 4);
        let tex = dev
            .create_texture2d(&D3D11Texture2dDesc {
                width: 32,
                height: 32,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_NV12,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                ..Default::default()
            })
            .unwrap();
        ctx.hwctx.lock().unwrap().p.texture = Some(tex);
        assert_eq!(d3d11va_frames_init(&mut ctx), EINVAL);
    }

    #[test]
    fn frames_init_user_texture_adopts_parameters() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        ctx.initial_pool_size = 4;
        let (dev, _c) = SoftwareDevice::new(full_format_support(), 4);
        let tex = dev
            .create_texture2d(&D3D11Texture2dDesc {
                width: 64,
                height: 64,
                mip_levels: 1,
                array_size: 2,
                format: DXGI_FORMAT_NV12,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_DECODER,
                misc_flags: D3D11_RESOURCE_MISC_SHARED,
                ..Default::default()
            })
            .unwrap();
        ctx.hwctx.lock().unwrap().p.texture = Some(tex);
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        // ArraySize / BindFlags / MiscFlags adopted from the user texture.
        assert_eq!(ctx.initial_pool_size, 2);
        let hwctx = ctx.hwctx.lock().unwrap();
        assert_eq!(hwctx.nb_surfaces, 2);
        assert_eq!(hwctx.p.bind_flags, D3D11_BIND_DECODER);
        assert_eq!(hwctx.p.misc_flags, D3D11_RESOURCE_MISC_SHARED);
        assert_eq!(hwctx.p.texture_infos.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn frames_uninit_releases() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        ctx.initial_pool_size = 2;
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        assert!(ctx.hwctx.lock().unwrap().p.texture.is_some());
        d3d11va_frames_uninit(&mut ctx);
        let hwctx = ctx.hwctx.lock().unwrap();
        assert!(hwctx.p.texture.is_none());
        assert!(hwctx.staging_texture.is_none());
        assert!(hwctx.p.texture_infos.is_none());
    }

    #[test]
    fn get_buffer_and_pool_growth() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        ctx.initial_pool_size = 0; // single-texture mode
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        d3d11va_frames_ctx_wire_pool(&mut ctx);
        assert!(ctx.pool.is_some());

        let mut frame = AVFrame::new();
        assert_eq!(d3d11va_get_buffer(&mut ctx, &mut frame), 0);
        assert_eq!(frame.format, AV_PIX_FMT_D3D11);
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 64);
        assert!(frame.buf[0].is_some());
        assert_eq!(frame.data_offset[1], 0); // index 0
        {
            let state = frame
                .opaque
                .get::<AVD3D11FrameState>()
                .expect("frame state");
            assert!(state.desc.texture.is_some());
            assert_eq!(state.desc.index, 0);
        }
        // hw_frames_ctx carries the context id.
        {
            let b = frame.hw_frames_ctx.as_ref().unwrap();
            let mut a = [0u8; 8];
            a.copy_from_slice(&b.as_slice()[..8]);
            assert_eq!(u64::from_le_bytes(a), ctx.id);
        }

        // nb_surfaces_used grows; texture_infos grows with it.
        {
            let hwctx = ctx.hwctx.lock().unwrap();
            assert_eq!(hwctx.nb_surfaces_used, 1);
            assert_eq!(hwctx.nb_surfaces, 1);
            assert_eq!(hwctx.p.texture_infos.as_ref().unwrap().len(), 1);
        }

        let mut frame2 = AVFrame::new();
        assert_eq!(d3d11va_get_buffer(&mut ctx, &mut frame2), 0);
        {
            let hwctx = ctx.hwctx.lock().unwrap();
            assert_eq!(hwctx.nb_surfaces_used, 2);
            assert_eq!(hwctx.nb_surfaces, 2);
            let infos = hwctx.p.texture_infos.as_ref().unwrap();
            assert_eq!(infos.len(), 2);
            assert_eq!(infos[0].index, 0);
            assert_eq!(infos[1].index, 0);
            // Single-texture mode: each frame has its own texture.
            assert!(infos[0].texture.is_some());
            assert!(infos[1].texture.is_some());
        }
    }

    #[test]
    fn static_pool_exhaustion() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        ctx.initial_pool_size = 2; // fixed array texture of 2 surfaces
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        d3d11va_frames_ctx_wire_pool(&mut ctx);

        let mut f0 = AVFrame::new();
        let mut f1 = AVFrame::new();
        let mut f2 = AVFrame::new();
        assert_eq!(d3d11va_get_buffer(&mut ctx, &mut f0), 0);
        assert_eq!(d3d11va_get_buffer(&mut ctx, &mut f1), 0);
        // Third allocation exceeds the static pool -> AVERROR(ENOMEM).
        assert_eq!(d3d11va_get_buffer(&mut ctx, &mut f2), ENOMEM);
        {
            let hwctx = ctx.hwctx.lock().unwrap();
            assert_eq!(hwctx.nb_surfaces_used, 2);
            // Array-texture mode: same texture, indexes 0 and 1.
            let infos = hwctx.p.texture_infos.as_ref().unwrap();
            assert_eq!(infos[0].index, 0);
            assert_eq!(infos[1].index, 1);
            let tex0 = infos[0].texture.as_ref().unwrap();
            let tex1 = infos[1].texture.as_ref().unwrap();
            assert!(Arc::ptr_eq(tex0, tex1));
        }
        // data_offset[1] carries the array index.
        assert_eq!(f0.data_offset[1], 0);
        assert_eq!(f1.data_offset[1], 1);
    }

    #[test]
    fn transfer_get_formats() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        let mut formats = None;
        assert_eq!(
            d3d11va_transfer_get_formats(&mut ctx, hwframe_transfer_direction::FROM, &mut formats),
            0
        );
        assert_eq!(formats.as_deref(), Some(&[AV_PIX_FMT_NV12, AV_PIX_FMT_NONE][..]));

        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_YUV420P, 64, 64);
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        let mut formats = None;
        assert_eq!(
            d3d11va_transfer_get_formats(&mut ctx, hwframe_transfer_direction::TO, &mut formats),
            0
        );
        // Opaque formats signal no support.
        assert_eq!(formats.as_deref(), Some(&[AV_PIX_FMT_NONE, AV_PIX_FMT_NONE][..]));
    }

    #[test]
    fn transfer_data_nv12_roundtrip() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        ctx.initial_pool_size = 2;
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        d3d11va_frames_ctx_wire_pool(&mut ctx);

        // Source software frame: deterministic NV12 content.
        let mut src = AVFrame::new();
        src.format = AV_PIX_FMT_NV12;
        src.width = 64;
        src.height = 64;
        src.buf[0] = Some(FrameBuffer::new(64 * 64 + 32 * 32 * 2));
        src.linesize = [64, 64, 0, 0, 0, 0, 0, 0];
        src.data_offset = [0, 64 * 64, 0, 0, 0, 0, 0, 0];
        {
            let data = src.buf[0].as_mut().unwrap().make_mut();
            for (i, b) in data.iter_mut().enumerate() {
                *b = (i % 251) as u8;
            }
        }

        // Upload: sw -> hw.
        let mut hw_frame = AVFrame::new();
        assert_eq!(d3d11va_get_buffer(&mut ctx, &mut hw_frame), 0);
        let ret = d3d11va_transfer_data(&mut ctx, &mut hw_frame, &src);
        assert_eq!(ret, 0, "upload failed");

        // The texture now holds the source bytes (array index 0).
        {
            let desc = hw_frame.opaque.get::<AVD3D11FrameState>().unwrap().desc();
            let tex = desc.texture.as_ref().unwrap();
            let tex = tex.as_any().downcast_ref::<SoftwareTexture>().unwrap();
            let slice = tex.slice(0).unwrap();
            let data = slice.lock().unwrap();
            let src_data = src.buf[0].as_ref().unwrap().as_slice();
            // The staging texture's RowPitch is 64 (aligned), same as the frame.
            assert_eq!(tex.row_pitch(), 64);
            assert_eq!(&data[..src_data.len()], src_data);
        }

        // Download: hw -> a fresh software frame.
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_NV12;
        dst.width = 64;
        dst.height = 64;
        dst.buf[0] = Some(FrameBuffer::new(64 * 64 + 32 * 32 * 2));
        dst.linesize = [64, 64, 0, 0, 0, 0, 0, 0];
        dst.data_offset = [0, 64 * 64, 0, 0, 0, 0, 0, 0];
        let ret = d3d11va_transfer_data(&mut ctx, &mut dst, &hw_frame);
        assert_eq!(ret, 0, "download failed");
        assert_eq!(
            dst.buf[0].as_ref().unwrap().as_slice(),
            src.buf[0].as_ref().unwrap().as_slice()
        );
    }

    #[test]
    fn transfer_data_wrong_context_or_format() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        ctx.initial_pool_size = 2;
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        d3d11va_frames_ctx_wire_pool(&mut ctx);
        let mut hw_frame = AVFrame::new();
        assert_eq!(d3d11va_get_buffer(&mut ctx, &mut hw_frame), 0);

        let mut src = AVFrame::new();
        src.format = AV_PIX_FMT_NV12;
        src.width = 64;
        src.height = 64;
        src.buf[0] = Some(FrameBuffer::new(64 * 64 + 32 * 32 * 2));
        src.linesize = [64, 64, 0, 0, 0, 0, 0, 0];
        src.data_offset = [0, 64 * 64, 0, 0, 0, 0, 0, 0];

        // other->format != ctx->sw_format
        let mut bad = src.clone();
        bad.format = AV_PIX_FMT_YUV420P;
        let mut dst = AVFrame::new();
        assert_eq!(d3d11va_transfer_data(&mut ctx, &mut dst, &bad), EINVAL);

        // frame->hw_frames_ctx mismatch (a frame from another context)
        let mut other_ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        other_ctx.initial_pool_size = 2;
        assert_eq!(d3d11va_frames_init(&mut other_ctx), 0);
        d3d11va_frames_ctx_wire_pool(&mut other_ctx);
        let mut other_frame = AVFrame::new();
        assert_eq!(d3d11va_get_buffer(&mut other_ctx, &mut other_frame), 0);
        let mut dst = AVFrame::new();
        assert_eq!(d3d11va_transfer_data(&mut ctx, &mut dst, &other_frame), EINVAL);
    }

    #[test]
    fn transfer_data_non_square_dimensions_use_min() {
        let device = make_device_ctx();
        let mut ctx = make_frames_ctx(&device, AV_PIX_FMT_NV12, 64, 64);
        ctx.initial_pool_size = 2;
        assert_eq!(d3d11va_frames_init(&mut ctx), 0);
        d3d11va_frames_ctx_wire_pool(&mut ctx);
        let mut hw_frame = AVFrame::new();
        assert_eq!(d3d11va_get_buffer(&mut ctx, &mut hw_frame), 0);

        // 32x32 source into a 64x64 context: only the top-left 32x32 is copied.
        let mut src = AVFrame::new();
        src.format = AV_PIX_FMT_NV12;
        src.width = 32;
        src.height = 32;
        src.buf[0] = Some(FrameBuffer::new(32 * 32 + 16 * 16 * 2));
        src.linesize = [32, 32, 0, 0, 0, 0, 0, 0];
        src.data_offset = [0, 32 * 32, 0, 0, 0, 0, 0, 0];
        {
            let data = src.buf[0].as_mut().unwrap().make_mut();
            data.fill(0xAB);
        }
        assert_eq!(d3d11va_transfer_data(&mut ctx, &mut hw_frame, &src), 0);

        // Download into a 64x64 frame: the top-left 32x32 is 0xAB, the rest 0.
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_NV12;
        dst.width = 64;
        dst.height = 64;
        dst.buf[0] = Some(FrameBuffer::new(64 * 64 + 32 * 32 * 2));
        dst.linesize = [64, 64, 0, 0, 0, 0, 0, 0];
        dst.data_offset = [0, 64 * 64, 0, 0, 0, 0, 0, 0];
        assert_eq!(d3d11va_transfer_data(&mut ctx, &mut dst, &hw_frame), 0);
        let data = dst.buf[0].as_ref().unwrap().as_slice();
        for y in 0..32 {
            assert!(data[y * 64..y * 64 + 32].iter().all(|&b| b == 0xAB));
            assert!(data[y * 64 + 32..y * 64 + 64].iter().all(|&b| b == 0));
        }
        for y in 32..64 {
            assert!(data[y * 64..(y + 1) * 64].iter().all(|&b| b == 0));
        }
        // Chroma plane (offset 64*64): the top-left 32x16 region is 0xAB.
        for y in 0..16 {
            let row = &data[64 * 64 + y * 64..64 * 64 + (y + 1) * 64];
            assert!(row[..32].iter().all(|&b| b == 0xAB));
            assert!(row[32..].iter().all(|&b| b == 0));
        }
        for y in 16..32 {
            let row = &data[64 * 64 + y * 64..64 * 64 + (y + 1) * 64];
            assert!(row.iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn device_init_and_uninit() {
        let (device, _context) = SoftwareDevice::new(full_format_support(), 4);
        let mut ctx = AVHWDeviceContext::default();
        ctx.hwctx.device = Some(device);
        // device_init creates the mutex + QI's the contexts.
        assert_eq!(d3d11va_device_init(&mut ctx), 0);
        assert!(ctx.hwctx.lock.is_some());
        assert!(ctx.hwctx.unlock.is_some());
        assert!(ctx.hwctx.lock_ctx.is_some());
        assert!(ctx.hwctx.device_context.is_some());
        assert!(ctx.hwctx.video_device.is_some());
        assert!(ctx.hwctx.video_context.is_some());
        // idempotent
        assert_eq!(d3d11va_device_init(&mut ctx), 0);

        // uninit releases everything and clears the default lock (not unlock).
        d3d11va_device_uninit(&mut ctx);
        assert!(ctx.hwctx.device.is_none());
        assert!(ctx.hwctx.device_context.is_none());
        assert!(ctx.hwctx.video_device.is_none());
        assert!(ctx.hwctx.video_context.is_none());
        assert!(ctx.hwctx.lock.is_none());
        assert!(ctx.hwctx.lock_ctx.is_none());
        assert!(ctx.hwctx.unlock.is_some()); // C leaves unlock set
    }

    #[test]
    fn default_lock_is_recursive() {
        // Same-thread recursion (the C contract requires a recursive mutex).
        let mutex = Arc::new(D3D11VALockCtx::new());
        let ctx: Box<dyn Any + Send + Sync> = Box::new(mutex.clone());
        let r = ctx.as_ref() as &(dyn Any + Send + Sync);
        d3d11va_default_lock(Some(r));
        d3d11va_default_lock(Some(r)); // recursive acquire
        d3d11va_default_unlock(Some(r));
        d3d11va_default_unlock(Some(r));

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
        crate::opt::av_dict_set(&mut opts, Some("SHADER"), Some("1"), 0);
        crate::opt::av_dict_set(&mut opts, Some("UAV"), Some("1"), 0);
        crate::opt::av_dict_set(&mut opts, Some("RTV"), Some("1"), 0);
        crate::opt::av_dict_set(&mut opts, Some("SHARED"), Some("1"), 0);
        let ret = d3d11va_device_create(&mut ctx, None, opts.as_ref(), 0);
        assert_eq!(ret, 0);
        assert!(ctx.hwctx.device.is_some());
        assert_eq!(
            ctx.hwctx.bind_flags,
            D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_RENDER_TARGET
        );
        assert_eq!(ctx.hwctx.misc_flags, D3D11_RESOURCE_MISC_SHARED);
    }

    #[test]
    fn device_create_debug_flag() {
        let _g = lock();
        install_software_functions();

        let mut ctx = AVHWDeviceContext::default();
        let mut opts: Option<AVDictionary> = None;
        crate::opt::av_dict_set(&mut opts, Some("debug"), Some("1"), 0);
        let ret = d3d11va_device_create(&mut ctx, None, opts.as_ref(), 0);
        assert_eq!(ret, 0);
        // The software device is created; the debug creation flag is passed
        // through to D3D11CreateDevice (the software model accepts it).
        assert!(ctx.hwctx.device.is_some());
    }

    #[test]
    fn device_create_adapter_selection() {
        let _g = lock();
        install_software_functions();

        // Explicit adapter index 0.
        let mut ctx = AVHWDeviceContext::default();
        let ret = d3d11va_device_create(&mut ctx, Some("0"), None, 0);
        assert_eq!(ret, 0);
        assert!(ctx.hwctx.device.is_some());

        // Out-of-range adapter index: pAdapter = NULL -> hardware driver type.
        let mut ctx = AVHWDeviceContext::default();
        let ret = d3d11va_device_create(&mut ctx, Some("99"), None, 0);
        assert_eq!(ret, 0);
        assert!(ctx.hwctx.device.is_some());

        // vendor_id lookup.
        let mut ctx = AVHWDeviceContext::default();
        let mut opts: Option<AVDictionary> = None;
        crate::opt::av_dict_set(&mut opts, Some("vendor_id"), Some("0x10DE"), 0);
        let ret = d3d11va_device_create(&mut ctx, None, opts.as_ref(), 0);
        assert_eq!(ret, 0);
        assert!(ctx.hwctx.device.is_some());

        // Unknown vendor_id -> AVERROR_UNKNOWN.
        let mut ctx = AVHWDeviceContext::default();
        let mut opts: Option<AVDictionary> = None;
        crate::opt::av_dict_set(&mut opts, Some("vendor_id"), Some("0xDEAD"), 0);
        let ret = d3d11va_device_create(&mut ctx, None, opts.as_ref(), 0);
        assert_eq!(ret, AVERROR_UNKNOWN);
    }

    #[test]
    fn device_create_no_functions_loaded() {
        // The function table is process-global and already installed by the
        // other tests; the "not loaded" path is covered by the oracle test
        // (which runs in a fresh process).  Here we only check the once
        // semantics: a second installation is a no-op.
        let _g = lock();
        install_software_functions();
        assert!(!set_d3d11_functions(software_fn_table(full_format_support(), 4)));
    }

    #[test]
    fn image_helpers_nv12() {
        // av_image_fill_pointers for NV12 64x64 with linesize 64.
        let (offsets, total) =
            av_image_fill_pointers(AV_PIX_FMT_NV12, 64, &[64, 64, 0, 0]).unwrap();
        assert_eq!(offsets, [0, 64 * 64, 0, 0]);
        assert_eq!(total, 64 * 64 + 64 * 32);
        // fill_texture_ptrs: all linesizes are the RowPitch.
        let map = D3D11MappedSubresource {
            data: Arc::new(Mutex::new(vec![0u8; 64 * 64 + 64 * 32])),
            row_pitch: 64,
            depth_pitch: 0,
        };
        let (offsets, linesizes) = fill_texture_ptrs(AV_PIX_FMT_NV12, 64, &map).unwrap();
        assert_eq!(offsets, [0, 64 * 64, 0, 0]);
        assert_eq!(linesizes, [64, 64, 64, 64]);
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
}
