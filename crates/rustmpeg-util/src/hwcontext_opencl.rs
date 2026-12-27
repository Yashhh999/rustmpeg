//! Port of `libavutil/hwcontext_opencl.c` (FFmpeg release/9.1).
//!
//! This is the OpenCL hardware-context backend: device enumeration and
//! creation, frame-pool allocation, software<->OpenCL transfers, frame
//! mapping, and the vendor interop paths (VAAPI/QSV, DXVA2, D3D11, DRM,
//! VideoToolbox).  Every function is a literal port of its C counterpart;
//! see the per-function docs for the exact C source line each one tracks.
//!
//! # Rust model (read this before auditing the port)
//!
//! The crate is `#![forbid(unsafe_code)]` and links no OpenCL library, so the
//! C `cl*` API (which upstream gets from `libOpenCL`) is modeled as the
//! [`Opencl`] driver trait.  Every ported function that touches OpenCL takes
//! the contexts that own the driver; the driver itself is injected once into
//! [`AVHWDeviceContext::cl`] (a `Arc<dyn Opencl>`) exactly where C would have
//! the linked library.  Opaque C handles (`cl_platform_id`, `cl_context`,
//! `cl_mem`, ...) are `usize` bit patterns (`0` == `NULL`), and host pointers
//! are the frame `data_offset` values — the crate's `AVFrame` models `data[]`
//! as offsets, not pointers.  A real embedder implements `Opencl` over FFI in
//! `rustmpeg-ffi`; the logic here is driver-agnostic and bit-exact.
//!
//! * `AVHWDeviceContext` / `AVHWFramesContext` / `HWContextType` /
//!   `HWMapDescriptor` are local stand-ins for `libavutil/hwcontext.h` /
//!   `hwcontext_internal.h` (that file is not ported yet — `hwcontext.rs` is
//!   empty).  Only the fields `hwcontext_opencl.c` touches are modeled.
//!   `AVHWFramesContext` owns a deep clone of its device context (C shares it
//!   through an `AVBufferRef`); the OpenCL logic never mutates a device
//!   through a frames context, so this is behaviorally identical.
//! * The generic-layer helpers `ff_hwframe_map_create()` /
//!   `ff_hwframe_map_replace()` are ported as stand-ins that take the frames
//!   context directly (C extracts it from `hwframe_ref->data`).  The map
//!   descriptor is stored in `dst.opaque` (C stores it in `dst->buf[0]`).
//! * The `#if HAVE_OPENCL_*` configure guards are lifted: all interop paths
//!   are compiled in (a "kitchen sink" configure).  Where C would have
//!   duplicate `case` labels (DRM/VAAPI are claimed by both the Beignet and
//!   the Intel-Media/DRM-ARM paths), the port follows C *source order*:
//!   `opencl_device_derive()` uses the Beignet selector for DRM/VAAPI, and
//!   the Intel-Media VAAPI / DRM-ARM selectors are ported as separate
//!   functions (`opencl_device_derive_intel_media_vaapi()`,
//!   `opencl_device_derive_drm_arm()`) for embedders that want them.
//! * `cl_image_desc`'s C `union { cl_mem buffer; cl_mem mem_object; }` is
//!   modeled as the `buffer` field only (FFmpeg only ever sets `buffer`).
//! * `opencl_get_plane_format()`'s `order * 10 + ...` and `step * width`
//!   use `wrapping_*` where C `int` arithmetic could overflow (C UB, the
//!   practical wrap is matched).  `width & wsub - 1` is C's
//!   `width & (wsub - 1)` precedence, preserved.
//! * `sscanf("%d.%d")` is ported with the real ffmpeg 9.1 (Gyan UCRT)
//!   semantics: optional whitespace, optional sign, digits accumulated into
//!   `i64` saturated at `i64::MIN/MAX`, then **clamped** to `i32::MIN/MAX`.
//!   C leaves `%d` overflow undefined; the gcc C oracle (msvcrt and ucrt64,
//!   static and dynamic) *truncates* instead, so the two oracles disagree on
//!   the 2 overflow fixture cases — the port matches the real ffmpeg CLI
//!   (the project's primary oracle) and the difference is pinned by
//!   `device_parse_matches_c_oracle`.
//!
//! # Documented limits
//!
//! * No real OpenCL driver is linked (safe-Rust invariant); `Opencl` must be
//!   provided by the embedder.  The oracle tests use a mock driver plus the
//!   real ffmpeg 9.1 CLI (`-init_hw_device opencl=...`) as differential
//!   oracle where the host has an OpenCL ICD.
//! * The DXVA2/D3D11/VAAPI/QSV/DRM/VideoToolbox interop map/derive paths are
//!   ported structurally but need their platform SDKs (and devices) to run;
//!   they are exercised with the mock driver only.
//! * `av_assert0` becomes `assert!`/`panic!` (same abort-on-failure
//!   semantics); allocation failure is modeled where the crate's `mem`
//!   helpers allow it (`Option`), otherwise Rust's infallible allocation is
//!   noted at the site.

#![allow(non_snake_case)] // C-verbatim cl* / AV_PIX_FMT_* names

use crate::avstring::av_stristr;
use crate::buffer::{
    av_buffer_create, av_buffer_get_opaque, av_buffer_pool_get, av_buffer_pool_init2,
    AVBufferPool, AVBufferRef,
};
use crate::error::{averror, AVERROR_EXTERNAL, AVERROR_UNKNOWN};
use crate::frame::{av_frame_alloc, av_frame_replace, AVFrame, AV_NUM_DATA_POINTERS};
use crate::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_VERBOSE, AV_LOG_WARNING};
use crate::mem::av_malloc;
use crate::opt::{av_dict_get, AVClass, AVDictionary, OptObject};
use crate::pixdesc_data::av_pix_fmt_desc_get;
use crate::pixfmt::{
    AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_FLAG_BE, AV_PIX_FMT_FLAG_BITSTREAM, AV_PIX_FMT_FLAG_HWACCEL,
    AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_NONE, AV_PIX_FMT_NB,
};
use std::any::Any;
use std::sync::Arc;

// ------------------------------------------------------------ errno values
//
// Linux/generic errno values (the crate's convention, see error.rs /
// file_open.rs).  ENODEV is not defined elsewhere in the crate yet.

const ENOENT: i32 = 2;
const EIO: i32 = 5;
const ENOMEM: i32 = 12;
const ENODEV: i32 = 19;
const EINVAL: i32 = 22;
const ENOSYS: i32 = 38;

// ------------------------------------------------------- extra AVPixelFormat
//
// The crate's pixfmt.rs exports only a subset of the enum; the hwaccel
// formats and a few test formats used by hwcontext_opencl.c are defined here
// with their release/9.1 enum ordinals (verified against the crate's
// oracle-checked pixfmt descriptor table).

/// `AV_PIX_FMT_VAAPI` (44).
pub const AV_PIX_FMT_VAAPI: i32 = 44;
/// `AV_PIX_FMT_DXVA2_VLD` (51).
pub const AV_PIX_FMT_DXVA2_VLD: i32 = 51;
/// `AV_PIX_FMT_YUV420P10BE` (61).
pub const AV_PIX_FMT_YUV420P10BE: i32 = 61;
/// `AV_PIX_FMT_QSV` (114).
pub const AV_PIX_FMT_QSV: i32 = 114;
/// `AV_PIX_FMT_VIDEOTOOLBOX` (157).
pub const AV_PIX_FMT_VIDEOTOOLBOX: i32 = 157;
/// `AV_PIX_FMT_D3D11` (171).
pub const AV_PIX_FMT_D3D11: i32 = 171;
/// `AV_PIX_FMT_DRM_PRIME` (178).
pub const AV_PIX_FMT_DRM_PRIME: i32 = 178;
/// `AV_PIX_FMT_OPENCL` (179).
pub const AV_PIX_FMT_OPENCL: i32 = 179;
/// `AV_PIX_FMT_GRAYF32LE` (183).
pub const AV_PIX_FMT_GRAYF32LE: i32 = 183;

// ------------------------------------------------------- hwcontext.h enums

/// `enum AVHWDeviceType` (hwcontext.h).  Values are the C enum ordinals.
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
pub const AV_HWDEVICE_TYPE_OHCODEC: i32 = 14;

/// `enum AVHWFrameTransferDirection` (hwcontext.h).
pub const AV_HWFRAME_TRANSFER_DIRECTION_FROM: i32 = 0;
pub const AV_HWFRAME_TRANSFER_DIRECTION_TO: i32 = 1;

/// `AV_HWFRAME_MAP_*` (hwcontext.h).
pub const AV_HWFRAME_MAP_READ: i32 = 1 << 0;
pub const AV_HWFRAME_MAP_WRITE: i32 = 1 << 1;
pub const AV_HWFRAME_MAP_OVERWRITE: i32 = 1 << 2;
pub const AV_HWFRAME_MAP_DIRECT: i32 = 1 << 3;

// ------------------------------------------------------- OpenCL scalar types
//
// Mirrors CL/cl.h + CL/cl_platform.h (Khronos OpenCL-Headers).

pub type ClInt = i32;
pub type ClUint = u32;
pub type ClUlong = u64;
pub type ClBitfield = u64;
pub type ClBool = u32;
pub type ClDeviceType = ClBitfield;
pub type ClPlatformInfo = ClUint;
pub type ClDeviceInfo = ClUint;
pub type ClContextInfo = ClUint;
pub type ClContextProperties = i64; // intptr_t
pub type ClMemFlags = ClBitfield;
pub type ClMapFlags = ClBitfield;
pub type ClMemObjectType = ClUint;
pub type ClChannelOrder = ClUint;
pub type ClChannelType = ClUint;
pub type ClBufferSizeCreateType = ClUint;
pub type ClCommandQueueProperties = ClBitfield;
pub type ClDx9MediaAdapterTypeKhr = ClUint;
pub type ClDx9MediaAdapterSetKhr = ClUint;
pub type ClD3d11DeviceSourceKhr = ClUint;
pub type ClD3d11DeviceSetKhr = ClUint;
pub type ClVaApiDeviceSourceIntel = ClUint;
pub type ClVaApiDeviceSetIntel = ClUint;
pub type ClImportPropertiesArm = i64; // intptr_t
pub type ClIosurfacePropertiesApple = i64; // intptr_t
pub type VASurfaceID = u32;
pub type VADisplay = usize;
pub type CVPixelBufferRef = usize;
pub type IOSurfaceRef = usize;

/// Opaque OpenCL handles (C pointers).  `0` is `NULL`.
pub type ClPlatformId = usize;
pub type ClDeviceId = usize;
pub type ClContext = usize;
pub type ClCommandQueue = usize;
pub type ClMem = usize;
pub type ClEvent = usize;

// ------------------------------------------------------- OpenCL constants
//
// Verbatim values from Khronos OpenCL-Headers (CL/cl.h, CL/cl_ext.h,
// CL/cl_dx9_media_sharing.h, CL/cl_d3d11.h,
// CL/cl_va_api_media_sharing_intel.h), Intel cl_intel.h, ARM
// cl_arm_import_memory.h and Apple OpenCL/cl_gl_ext.h.

pub const CL_SUCCESS: ClInt = 0;
pub const CL_DEVICE_NOT_FOUND: ClInt = -1;
pub const CL_INVALID_VALUE: ClInt = -30;

pub const CL_FALSE: ClBool = 0;
pub const CL_TRUE: ClBool = 1;

pub const CL_PLATFORM_PROFILE: ClPlatformInfo = 0x0900;
pub const CL_PLATFORM_VERSION: ClPlatformInfo = 0x0901;
pub const CL_PLATFORM_NAME: ClPlatformInfo = 0x0902;
pub const CL_PLATFORM_VENDOR: ClPlatformInfo = 0x0903;
pub const CL_PLATFORM_EXTENSIONS: ClPlatformInfo = 0x0904;

pub const CL_DEVICE_TYPE_DEFAULT: ClDeviceType = 1 << 0;
pub const CL_DEVICE_TYPE_CPU: ClDeviceType = 1 << 1;
pub const CL_DEVICE_TYPE_GPU: ClDeviceType = 1 << 2;
pub const CL_DEVICE_TYPE_ACCELERATOR: ClDeviceType = 1 << 3;
pub const CL_DEVICE_TYPE_CUSTOM: ClDeviceType = 1 << 4;
pub const CL_DEVICE_TYPE_ALL: ClDeviceType = 0xFFFF_FFFF;

pub const CL_DEVICE_TYPE: ClDeviceInfo = 0x1000;
pub const CL_DEVICE_IMAGE2D_MAX_WIDTH: ClDeviceInfo = 0x1011;
pub const CL_DEVICE_IMAGE2D_MAX_HEIGHT: ClDeviceInfo = 0x1012;
pub const CL_DEVICE_NAME: ClDeviceInfo = 0x102B;
pub const CL_DEVICE_VENDOR: ClDeviceInfo = 0x102C;
pub const CL_DRIVER_VERSION: ClDeviceInfo = 0x102D;
pub const CL_DEVICE_PROFILE: ClDeviceInfo = 0x102E;
pub const CL_DEVICE_VERSION: ClDeviceInfo = 0x102F;
pub const CL_DEVICE_EXTENSIONS: ClDeviceInfo = 0x1030;
pub const CL_DEVICE_PLATFORM: ClDeviceInfo = 0x1031;

pub const CL_CONTEXT_PROPERTIES: ClContextInfo = 0x1082;
pub const CL_CONTEXT_PLATFORM: ClContextProperties = 0x1084;
pub const CL_CONTEXT_INTEROP_USER_SYNC: ClContextProperties = 0x1085;

pub const CL_MEM_READ_WRITE: ClMemFlags = 1 << 0;
pub const CL_MEM_WRITE_ONLY: ClMemFlags = 1 << 1;
pub const CL_MEM_READ_ONLY: ClMemFlags = 1 << 2;

pub const CL_R: ClChannelOrder = 0x10B0;
pub const CL_A: ClChannelOrder = 0x10B1;
pub const CL_RG: ClChannelOrder = 0x10B2;
pub const CL_RA: ClChannelOrder = 0x10B3;
pub const CL_RGB: ClChannelOrder = 0x10B4;
pub const CL_RGBA: ClChannelOrder = 0x10B5;
pub const CL_BGRA: ClChannelOrder = 0x10B6;
pub const CL_ARGB: ClChannelOrder = 0x10B7;
pub const CL_INTENSITY: ClChannelOrder = 0x10B8;
pub const CL_LUMINANCE: ClChannelOrder = 0x10B9;
pub const CL_ABGR: ClChannelOrder = 0x10C3;

pub const CL_SNORM_INT8: ClChannelType = 0x10D0;
pub const CL_UNORM_INT8: ClChannelType = 0x10D2;
pub const CL_UNORM_INT16: ClChannelType = 0x10D3;
pub const CL_FLOAT: ClChannelType = 0x10DE;

pub const CL_MEM_OBJECT_BUFFER: ClMemObjectType = 0x10F0;
pub const CL_MEM_OBJECT_IMAGE2D: ClMemObjectType = 0x10F1;

pub const CL_MAP_READ: ClMapFlags = 1 << 0;
pub const CL_MAP_WRITE: ClMapFlags = 1 << 1;
pub const CL_MAP_WRITE_INVALIDATE_REGION: ClMapFlags = 1 << 2;

pub const CL_BUFFER_CREATE_TYPE_REGION: ClBufferSizeCreateType = 0x1220;

// cl_khr_dx9_media_sharing
pub const CL_ADAPTER_D3D9EX_KHR: ClDx9MediaAdapterTypeKhr = 0x2021;
pub const CL_PREFERRED_DEVICES_FOR_DX9_MEDIA_ADAPTER_KHR: ClDx9MediaAdapterSetKhr = 0x2023;
pub const CL_CONTEXT_ADAPTER_D3D9EX_KHR: ClContextProperties = 0x2026;

// cl_khr_d3d11_sharing
pub const CL_D3D11_DEVICE_KHR: ClD3d11DeviceSourceKhr = 0x4019;
pub const CL_PREFERRED_DEVICES_FOR_D3D11_KHR: ClD3d11DeviceSetKhr = 0x401B;
pub const CL_CONTEXT_D3D11_DEVICE_KHR: ClContextProperties = 0x401D;

// cl_intel_va_api_media_sharing
pub const CL_VA_API_DISPLAY_INTEL: ClVaApiDeviceSourceIntel = 0x4094;
pub const CL_PREFERRED_DEVICES_FOR_VA_API_INTEL: ClVaApiDeviceSetIntel = 0x4095;
pub const CL_CONTEXT_VA_API_DISPLAY_INTEL: ClContextProperties = 0x4097;

// cl_arm_import_memory
pub const CL_IMPORT_TYPE_ARM: ClImportPropertiesArm = 0x40B2;
pub const CL_IMPORT_TYPE_DMA_BUF_ARM: ClImportPropertiesArm = 0x40B4;

// Apple cl_gl_ext.h
pub const CL_IOSURFACE_REF_APPLE: ClIosurfacePropertiesApple = 0x1000_0019;
pub const CL_IOSURFACE_PLANE_APPLE: ClIosurfacePropertiesApple = 0x1000_001A;

// ------------------------------------------------------- OpenCL structs

/// `cl_image_format` (CL/cl.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClImageFormat {
    pub image_channel_order: ClChannelOrder,
    pub image_channel_data_type: ClChannelType,
}

/// `cl_image_desc` (CL/cl.h).  The C `union { cl_mem buffer; cl_mem
/// mem_object; }` is modeled as `buffer` (FFmpeg only sets `buffer`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClImageDesc {
    pub image_type: ClMemObjectType,
    pub image_width: usize,
    pub image_height: usize,
    pub image_depth: usize,
    pub image_array_size: usize,
    pub image_row_pitch: usize,
    pub image_slice_pitch: usize,
    pub num_mip_levels: ClUint,
    pub num_samples: ClUint,
    pub buffer: ClMem,
}

/// `cl_buffer_region` (CL/cl.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClBufferRegion {
    pub origin: usize,
    pub size: usize,
}

/// `cl_dx9_surface_info_khr` (CL/cl_dx9_media_sharing.h, _WIN32 variant):
/// `{ IDirect3DSurface9 *resource; HANDLE shared_handle; }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClDx9SurfaceInfoKhr {
    pub resource: usize,
    pub shared_handle: usize,
}

/// `cl_import_image_info_intel` (Intel cl_intel.h, Beignet):
/// `{ int fd; int size; cl_mem_object_type type; cl_image_format fmt;
/// uint32_t offset; uint32_t width; uint32_t height; uint32_t row_pitch; }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClImportImageInfoIntel {
    pub fd: i32,
    pub size: i32,
    pub type_: ClMemObjectType,
    pub fmt: ClImageFormat,
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    pub row_pitch: u32,
}

/// C `void (CL_CALLBACK *)(const char *errinfo, const void *private_info,
/// size_t cb, void *user_data)` — the context-creation error callback.
pub type ClErrorCallback = fn(&str, Option<&()>, usize, &mut AVHWDeviceContext);

// ------------------------------------------------------- hwcontext_opencl.h

/// `AVOpenCLFrameDescriptor` (hwcontext_opencl.h): the pool buffer payload.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AVOpenCLFrameDescriptor {
    /// `int nb_planes`.
    pub nb_planes: i32,
    /// `cl_mem planes[AV_NUM_DATA_POINTERS]`.
    pub planes: [ClMem; AV_NUM_DATA_POINTERS],
}

impl AVOpenCLFrameDescriptor {
    /// `av_mallocz(sizeof(*desc))` zero-initialization.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `AVOpenCLDeviceContext` (hwcontext_opencl.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AVOpenCLDeviceContext {
    /// `cl_device_id device_id`.
    pub device_id: ClDeviceId,
    /// `cl_context context`.
    pub context: ClContext,
    /// `cl_command_queue command_queue`.
    pub command_queue: ClCommandQueue,
}

/// `AVOpenCLFramesContext` (hwcontext_opencl.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AVOpenCLFramesContext {
    /// `cl_command_queue command_queue`.
    pub command_queue: ClCommandQueue,
}

// ------------------------------------------------------- hwcontext.h stand-ins

/// The format-specific device context (C: `void *hwctx` cast to the
/// `hwcontext_*.h` type).  Only the OpenCL variant is a real context; the
/// others carry the fields `opencl_device_derive()` reads from its source
/// device (the VAAPI/DXVA2/D3D11 device contexts are not ported).
#[derive(Clone, Debug, Default)]
pub enum DeriveSourceDeviceContext {
    /// `AVVAAPIDeviceContext` (hwcontext_vaapi.h): `VADisplay display`.
    #[default]
    None,
    Vaapi { display: VADisplay },
    /// `AVDXVA2DeviceContext` (hwcontext_dxva2.h): `IDirect3DDeviceManager9
    /// *devmgr`.
    Dxva2 { devmgr: usize },
    /// `AVD3D11VADeviceContext` (hwcontext_d3d11va.h): `ID3D11Device
    /// *device`.
    D3d11va { device: usize },
}

/// Stand-in for `AVHWDeviceContext` (hwcontext.h).  Only the fields
/// `hwcontext_opencl.c` touches are modeled: `type`, `hwctx`, `free`, plus
/// the AVClass-backed log context and the injected OpenCL driver.
#[derive(Clone)]
pub struct AVHWDeviceContext {
    /// C `enum AVHWDeviceType type`.
    pub device_ctx_type: i32,
    /// C `void *hwctx` — `OpenCLDeviceContext` for OpenCL devices.
    pub hwctx: Option<Box<OpenCLDeviceContext>>,
    /// C `void (*free)(AVHWDeviceContext *ctx)`.
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// AVClass-backed log context (C `av_log(hwdev, ...)`).
    pub log: OptObject,
    /// Port extension: the injected OpenCL driver (C links libOpenCL).
    pub cl: Arc<dyn Opencl>,
    /// Port extension: the source device context for `opencl_device_derive()`
    /// (C casts `src_ctx->hwctx` to the VAAPI/DXVA2/D3D11 type).
    pub derive_source: DeriveSourceDeviceContext,
}

impl std::fmt::Debug for AVHWDeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWDeviceContext")
            .field("device_ctx_type", &self.device_ctx_type)
            .field("hwctx", &self.hwctx)
            .field("free", &self.free.map(|_| "fn"))
            .finish()
    }
}

impl AVHWDeviceContext {
    /// `av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_OPENCL)` + zeroed hwctx.
    #[must_use]
    pub fn new_opencl(cl: Arc<dyn Opencl>) -> Self {
        Self::new_with_type(AV_HWDEVICE_TYPE_OPENCL, cl)
    }

    /// `av_hwdevice_ctx_alloc(type)` for an arbitrary device type.
    #[must_use]
    pub fn new_with_type(device_ctx_type: i32, cl: Arc<dyn Opencl>) -> Self {
        let class = AVClass::new("AVHWDeviceContext");
        let log = OptObject::with_size(Arc::new(class), 8);
        Self {
            device_ctx_type,
            hwctx: Some(Box::new(OpenCLDeviceContext::default())),
            free: None,
            log,
            cl,
            derive_source: DeriveSourceDeviceContext::None,
        }
    }

    /// The OpenCL device context (`hwdev->hwctx` cast).
    #[must_use]
    pub fn opencl_ctx(&self) -> Option<&OpenCLDeviceContext> {
        self.hwctx.as_deref()
    }

    /// The OpenCL device context, mutable (`hwdev->hwctx` cast).
    #[must_use]
    pub fn opencl_ctx_mut(&mut self) -> Option<&mut OpenCLDeviceContext> {
        self.hwctx.as_deref_mut()
    }
}

/// Stand-in for `AVHWFramesContext` (hwcontext.h).  Owns a deep clone of the
/// device context (see the module docs) and the fields the OpenCL backend
/// reads/writes.
pub struct AVHWFramesContext {
    /// C `AVHWDeviceContext *device_ctx` (owned clone in the port).
    pub device_ctx: AVHWDeviceContext,
    /// C `void *hwctx` — `OpenCLFramesContext`.
    pub hwctx: Option<Box<OpenCLFramesContext>>,
    /// C `AVBufferPool *pool`.
    pub pool: Option<AVBufferPool>,
    /// C `FFHWFramesContext.pool_internal` (hwcontext_internal.h).
    pub pool_internal: Option<AVBufferPool>,
    /// C `int initial_pool_size`.
    pub initial_pool_size: i32,
    /// C `enum AVPixelFormat format`.
    pub format: i32,
    /// C `enum AVPixelFormat sw_format`.
    pub sw_format: i32,
    /// C `int width`.
    pub width: i32,
    /// C `int height`.
    pub height: i32,
    /// AVClass-backed log context (C `av_log(hwfc, ...)`).
    pub log: OptObject,
    /// Port extension: the platform-specific frames context stand-in
    /// (`AVDXVA2FramesContext` / `AVD3D11VAFramesContext`, not ported).  C
    /// reads it from `hwfc->hwctx`; the OpenCL frames context lives in
    /// `hwctx` instead, so interop sources keep theirs here.
    pub src_hwctx: Option<Box<dyn Any + Send + Sync>>,
}

impl Clone for AVHWFramesContext {
    /// Deep clone; the pool handles are dropped (C shares them by reference;
    /// the port's clones are only used as pool/buffer opaques, which never
    /// touch the pools themselves).
    fn clone(&self) -> Self {
        Self {
            device_ctx: self.device_ctx.clone(),
            hwctx: self.hwctx.clone(),
            pool: None,
            pool_internal: None,
            initial_pool_size: self.initial_pool_size,
            format: self.format,
            sw_format: self.sw_format,
            width: self.width,
            height: self.height,
            log: self.log.clone(),
            src_hwctx: None,
        }
    }
}

impl std::fmt::Debug for AVHWFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWFramesContext")
            .field("device_ctx_type", &self.device_ctx.device_ctx_type)
            .field("hwctx", &self.hwctx)
            .field("pool", &self.pool.is_some())
            .field("pool_internal", &self.pool_internal.is_some())
            .field("initial_pool_size", &self.initial_pool_size)
            .field("format", &self.format)
            .field("sw_format", &self.sw_format)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

impl AVHWFramesContext {
    /// `av_hwframe_ctx_alloc(device_ref)` with the port's owned device clone.
    #[must_use]
    pub fn new(device_ctx: AVHWDeviceContext) -> Self {
        let class = AVClass::new("AVHWFramesContext");
        let log = OptObject::with_size(Arc::new(class), 8);
        Self {
            device_ctx,
            hwctx: Some(Box::new(OpenCLFramesContext::default())),
            pool: None,
            pool_internal: None,
            initial_pool_size: 0,
            format: AV_PIX_FMT_NONE,
            sw_format: AV_PIX_FMT_NONE,
            width: 0,
            height: 0,
            log,
            src_hwctx: None,
        }
    }

    /// The platform-specific frames context stand-in (C `hwfc->hwctx` cast
    /// for interop source contexts).
    #[must_use]
    pub fn src_hwctx<T: Any + Send + Sync>(&self) -> Option<&T> {
        self.src_hwctx.as_ref()?.downcast_ref::<T>()
    }

    /// Mutable platform-specific frames context stand-in.
    #[must_use]
    pub fn src_hwctx_mut<T: Any + Send + Sync>(&mut self) -> Option<&mut T> {
        self.src_hwctx.as_mut()?.downcast_mut::<T>()
    }

    /// The OpenCL frames context (`hwfc->hwctx` cast).
    #[must_use]
    pub fn opencl_ctx(&self) -> Option<&OpenCLFramesContext> {
        self.hwctx.as_deref()
    }

    /// The OpenCL frames context, mutable (`hwfc->hwctx` cast).
    #[must_use]
    pub fn opencl_ctx_mut(&mut self) -> Option<&mut OpenCLFramesContext> {
        self.hwctx.as_deref_mut()
    }
}

/// `AVHWFramesConstraints` (hwcontext.h).  The format lists are owned
/// `Vec`s (C: `enum AVPixelFormat *` terminated by `AV_PIX_FMT_NONE`).
#[derive(Clone, Debug, Default)]
pub struct AVHWFramesConstraints {
    /// C `enum AVPixelFormat *valid_hw_formats`.
    pub valid_hw_formats: Option<Vec<i32>>,
    /// C `enum AVPixelFormat *valid_sw_formats`.
    pub valid_sw_formats: Option<Vec<i32>>,
    /// C `int min_width`.
    pub min_width: i32,
    /// C `int min_height`.
    pub min_height: i32,
    /// C `int max_width`.
    pub max_width: i32,
    /// C `int max_height`.
    pub max_height: i32,
}

/// `HWContextType` (hwcontext_internal.h) — the OpenCL backend's vtable.
/// Function pointers are `Option<fn>`; the C NULL-terminated `pix_fmts`
/// array is a `Vec<i32>`.  The driver is reached through the contexts
/// (`hwdev.cl` / `hwfc.device_ctx.cl`), exactly where C has the linked
/// libOpenCL.
#[derive(Clone, Debug, Default)]
pub struct HWContextType {
    pub type_: i32,
    pub name: &'static str,
    pub pix_fmts: &'static [i32],
    pub device_hwctx_size: usize,
    pub device_hwconfig_size: usize,
    pub frames_hwctx_size: usize,
    pub device_create: Option<fn(&mut AVHWDeviceContext, Option<&str>, Option<&AVDictionary>, i32) -> i32>,
    pub device_derive: Option<fn(&mut AVHWDeviceContext, &AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32>,
    pub device_init: Option<fn(&mut AVHWDeviceContext) -> i32>,
    pub device_uninit: Option<fn(&mut AVHWDeviceContext)>,
    pub frames_get_constraints: Option<fn(&AVHWDeviceContext, &mut AVHWFramesConstraints) -> i32>,
    pub frames_init: Option<fn(&mut AVHWFramesContext) -> i32>,
    pub frames_uninit: Option<fn(&mut AVHWFramesContext)>,
    pub frames_get_buffer: Option<fn(&mut AVHWFramesContext, &mut AVFrame) -> i32>,
    pub transfer_get_formats: Option<fn(&mut AVHWFramesContext, i32, &mut Option<Vec<i32>>) -> i32>,
    pub transfer_data_to: Option<fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32>,
    pub transfer_data_from: Option<fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32>,
    pub map_to: Option<fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32>,
    pub map_from: Option<fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32>,
    pub frames_derive_to: Option<fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32>,
}

/// `HWMapDescriptor` (hwcontext_internal.h).  `priv` is the backend's
/// mapping state (`OpenCLMapping`, `AVOpenCLFrameDescriptor`, ...).
pub struct HWMapDescriptor {
    /// C `AVFrame *source` (a reference to the mapped source frame).
    pub source: AVFrame,
    /// C `AVBufferRef *hw_frames_ctx`.
    pub hw_frames_ctx: Option<AVBufferRef>,
    /// C `void (*unmap)(AVHWFramesContext *ctx, HWMapDescriptor *hwmap)`.
    pub unmap: Option<HWMapUnmapFn>,
    /// C `void *priv`.
    pub priv_: Option<Box<dyn Any + Send + Sync>>,
}

/// C `void (*unmap)(AVHWFramesContext *ctx, HWMapDescriptor *hwmap)`.
pub type HWMapUnmapFn = fn(&mut AVHWFramesContext, &HWMapDescriptor);

// ------------------------------------------------------- OpenCLDeviceContext

/// `OpenCLDeviceContext` (hwcontext_opencl.c).  The extension-function
/// pointers are `Option<usize>` handles (the address returned by
/// `clGetExtensionFunctionAddressForPlatform`); calls dispatch through the
/// driver with the handle as first argument, exactly as C calls through the
/// stored pointer.
#[derive(Clone, Debug, Default)]
pub struct OpenCLDeviceContext {
    /// The public `AVOpenCLDeviceContext`.
    pub p: AVOpenCLDeviceContext,
    /// Default command queue for transfer/mapping operations.
    pub command_queue: ClCommandQueue,
    /// The platform the context exists on.
    pub platform_id: ClPlatformId,
    /// `int beignet_drm_mapping_usable`.
    pub beignet_drm_mapping_usable: i32,
    /// `clCreateImageFromFdINTEL_fn clCreateImageFromFdINTEL`.
    pub clCreateImageFromFdINTEL: Option<usize>,
    /// `int qsv_mapping_usable`.
    pub qsv_mapping_usable: i32,
    /// `clCreateFromVA_APIMediaSurfaceINTEL_fn`.
    pub clCreateFromVA_APIMediaSurfaceINTEL: Option<usize>,
    /// `clEnqueueAcquireVA_APIMediaSurfacesINTEL_fn`.
    pub clEnqueueAcquireVA_APIMediaSurfacesINTEL: Option<usize>,
    /// `clEnqueueReleaseVA_APIMediaSurfacesINTEL_fn`.
    pub clEnqueueReleaseVA_APIMediaSurfacesINTEL: Option<usize>,
    /// `int dxva2_mapping_usable`.
    pub dxva2_mapping_usable: i32,
    /// `cl_dx9_media_adapter_type_khr dx9_media_adapter_type`.
    pub dx9_media_adapter_type: ClDx9MediaAdapterTypeKhr,
    /// `clCreateFromDX9MediaSurfaceKHR_fn`.
    pub clCreateFromDX9MediaSurfaceKHR: Option<usize>,
    /// `clEnqueueAcquireDX9MediaSurfacesKHR_fn`.
    pub clEnqueueAcquireDX9MediaSurfacesKHR: Option<usize>,
    /// `clEnqueueReleaseDX9MediaSurfacesKHR_fn`.
    pub clEnqueueReleaseDX9MediaSurfacesKHR: Option<usize>,
    /// `int d3d11_mapping_usable`.
    pub d3d11_mapping_usable: i32,
    /// `clCreateFromD3D11Texture2DKHR_fn`.
    pub clCreateFromD3D11Texture2DKHR: Option<usize>,
    /// `clEnqueueAcquireD3D11ObjectsKHR_fn`.
    pub clEnqueueAcquireD3D11ObjectsKHR: Option<usize>,
    /// `clEnqueueReleaseD3D11ObjectsKHR_fn`.
    pub clEnqueueReleaseD3D11ObjectsKHR: Option<usize>,
    /// `int drm_arm_mapping_usable`.
    pub drm_arm_mapping_usable: i32,
}

/// `OpenCLFramesContext` (hwcontext_opencl.c).
#[derive(Clone, Debug, Default)]
pub struct OpenCLFramesContext {
    /// The public `AVOpenCLFramesContext`.
    pub p: AVOpenCLFramesContext,
    /// Command queue for transfer/mapping operations on this frames context.
    pub command_queue: ClCommandQueue,
    /// `int nb_mapped_frames` (DXVA2/D3D11 mapping).
    pub nb_mapped_frames: i32,
    /// `AVOpenCLFrameDescriptor *mapped_frames`.
    pub mapped_frames: Option<Vec<AVOpenCLFrameDescriptor>>,
}

/// `void *context` of `OpenCLDeviceSelector`: the options dictionary for the
/// generic selectors, or the platform handle for the interop selectors.
#[derive(Clone, Debug)]
pub enum SelectorContext {
    /// `AVDictionary *opts` (generic selectors).
    Opts(Option<AVDictionary>),
    /// `VADisplay` (Intel Media VAAPI).
    VaDisplay(VADisplay),
    /// `IDirect3DDevice9 *` (DXVA2).
    Dx9Device(usize),
    /// `ID3D11Device *` (D3D11).
    D3d11Device(usize),
}

impl Default for SelectorContext {
    fn default() -> Self {
        SelectorContext::Opts(None)
    }
}

/// `int (*enumerate_platforms)(...)` selector callback.
pub type EnumeratePlatformsFn = fn(&AVHWDeviceContext, &mut u32, &mut Option<Vec<ClPlatformId>>, SelectorContext) -> i32;
/// `int (*filter_platform)(...)` selector callback.
pub type FilterPlatformFn = fn(&AVHWDeviceContext, ClPlatformId, &str, SelectorContext) -> i32;
/// `int (*enumerate_devices)(...)` selector callback.
pub type EnumerateDevicesFn = fn(&AVHWDeviceContext, ClPlatformId, &str, &mut u32, &mut Option<Vec<ClDeviceId>>, SelectorContext) -> i32;
/// `int (*filter_device)(...)` selector callback.
pub type FilterDeviceFn = fn(&AVHWDeviceContext, ClDeviceId, &str, SelectorContext) -> i32;

/// `OpenCLDeviceSelector` (hwcontext_opencl.c).
#[derive(Clone, Debug, Default)]
pub struct OpenCLDeviceSelector {
    pub platform_index: i32,
    pub device_index: i32,
    pub context: SelectorContext,
    pub enumerate_platforms: Option<EnumeratePlatformsFn>,
    pub filter_platform: Option<FilterPlatformFn>,
    pub enumerate_devices: Option<EnumerateDevicesFn>,
    pub filter_device: Option<FilterDeviceFn>,
}

/// `OpenCLMapping` (hwcontext_opencl.c): the mapped addresses per plane.
#[derive(Clone, Debug, Default)]
pub struct OpenCLMapping {
    pub address: [usize; AV_NUM_DATA_POINTERS],
}

// ------------------------------------------------------- Opencl driver trait

/// The OpenCL C API (CL/cl.h + the vendor extension headers), abstracted so
/// the backend is testable without linking libOpenCL.  Every method mirrors
/// the C function of the same name; `void *` out-parameters are
/// `Option<&mut [u8]>` byte buffers and opaque handles are `usize`.
///
/// The embedder implements this over FFI (rustmpeg-ffi); the oracle tests
/// implement it with a mock driver.
pub trait Opencl: Send + Sync {
    /// `clGetPlatformIDs()`.
    fn clGetPlatformIDs(&self, num_entries: u32, platforms: &mut [ClPlatformId], num_platforms: Option<&mut u32>) -> ClInt;
    /// `clGetPlatformInfo()`.
    fn clGetPlatformInfo(&self, platform: ClPlatformId, param_name: ClPlatformInfo, param_value_size: usize, param_value: Option<&mut [u8]>, param_value_size_ret: Option<&mut usize>) -> ClInt;
    /// `clGetDeviceIDs()`.
    fn clGetDeviceIDs(&self, platform: ClPlatformId, device_type: ClDeviceType, num_entries: u32, devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt;
    /// `clGetDeviceInfo()`.
    fn clGetDeviceInfo(&self, device: ClDeviceId, param_name: ClDeviceInfo, param_value_size: usize, param_value: Option<&mut [u8]>, param_value_size_ret: Option<&mut usize>) -> ClInt;
    /// `clCreateContext()`.  `notify` is the C `pfn_notify` callback.
    fn clCreateContext(&self, properties: Option<&[ClContextProperties]>, devices: Option<&[ClDeviceId]>, notify: Option<ClErrorCallback>, user_data: Option<&mut AVHWDeviceContext>, errcode_ret: Option<&mut ClInt>) -> ClContext;
    /// `clReleaseContext()`.
    fn clReleaseContext(&self, context: ClContext) -> ClInt;
    /// `clCreateCommandQueue()` (deprecated OpenCL 1.2 API, as used by C).
    fn clCreateCommandQueue(&self, context: ClContext, device: ClDeviceId, properties: ClCommandQueueProperties, errcode_ret: Option<&mut ClInt>) -> ClCommandQueue;
    /// `clRetainCommandQueue()`.
    fn clRetainCommandQueue(&self, command_queue: ClCommandQueue) -> ClInt;
    /// `clReleaseCommandQueue()`.
    fn clReleaseCommandQueue(&self, command_queue: ClCommandQueue) -> ClInt;
    /// `clGetExtensionFunctionAddressForPlatform()` (NULL -> `None`).
    fn clGetExtensionFunctionAddressForPlatform(&self, platform: ClPlatformId, ext_name: &str) -> Option<usize>;
    /// `clGetContextInfo()`.
    fn clGetContextInfo(&self, context: ClContext, param_name: ClContextInfo, param_value_size: usize, param_value: Option<&mut [u8]>, param_value_size_ret: Option<&mut usize>) -> ClInt;
    /// `clGetSupportedImageFormats()`.
    fn clGetSupportedImageFormats(&self, context: ClContext, flags: ClMemFlags, image_type: ClMemObjectType, num_entries: u32, image_formats: Option<&mut [ClImageFormat]>, num_image_formats: Option<&mut u32>) -> ClInt;
    /// `clCreateImage()`.  `host_ptr` is the C `void *host_ptr` (NULL).
    fn clCreateImage(&self, context: ClContext, flags: ClMemFlags, image_format: &ClImageFormat, image_desc: &ClImageDesc, host_ptr: Option<usize>, errcode_ret: Option<&mut ClInt>) -> ClMem;
    /// `clReleaseMemObject()`.
    fn clReleaseMemObject(&self, memobj: ClMem) -> ClInt;
    /// `clCreateSubBuffer()`.
    fn clCreateSubBuffer(&self, buffer: ClMem, flags: ClMemFlags, buffer_create_type: ClBufferSizeCreateType, buffer_create_info: &ClBufferRegion, errcode_ret: Option<&mut ClInt>) -> ClMem;
    /// `clEnqueueReadImage()`.  `ptr` is the C host pointer (a frame
    /// `data_offset` value in the port).
    fn clEnqueueReadImage(&self, command_queue: ClCommandQueue, image: ClMem, blocking_read: ClBool, origin: &[usize; 3], region: &[usize; 3], row_pitch: usize, slice_pitch: usize, ptr: usize, num_events_in_wait_list: u32, event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt;
    /// `clEnqueueWriteImage()`.
    fn clEnqueueWriteImage(&self, command_queue: ClCommandQueue, image: ClMem, blocking_write: ClBool, origin: &[usize; 3], region: &[usize; 3], row_pitch: usize, slice_pitch: usize, ptr: usize, num_events_in_wait_list: u32, event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt;
    /// `clEnqueueMapImage()`.  Returns the mapped address (C `void *`,
    /// NULL -> `None`).
    fn clEnqueueMapImage(&self, command_queue: ClCommandQueue, image: ClMem, blocking_map: ClBool, map_flags: ClMapFlags, origin: &[usize; 3], region: &[usize; 3], image_row_pitch: &mut usize, image_slice_pitch: &mut usize, num_events_in_wait_list: u32, event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>, errcode_ret: &mut ClInt) -> Option<usize>;
    /// `clEnqueueUnmapMemObject()`.
    fn clEnqueueUnmapMemObject(&self, command_queue: ClCommandQueue, memobj: ClMem, mapped_ptr: usize, num_events_in_wait_list: u32, event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt;
    /// `clWaitForEvents()`.
    fn clWaitForEvents(&self, num_events: u32, event_list: &[ClEvent]) -> ClInt;
    /// `clReleaseEvent()`.
    fn clReleaseEvent(&self, event: ClEvent) -> ClInt;

    // ---- extension functions (handle = address from
    //      clGetExtensionFunctionAddressForPlatform, or the statically-linked
    //      clImportMemoryARM / clCreateImageFromIOSurfaceWithPropertiesAPPLE)

    /// `clCreateImageFromFdINTEL()` (Beignet).
    fn clCreateImageFromFdINTEL(&self, handle: usize, context: ClContext, image_info: &ClImportImageInfoIntel, errcode_ret: &mut ClInt) -> ClMem;
    /// `clCreateFromVA_APIMediaSurfaceINTEL()`.  C passes `VASurfaceID *`;
    /// the port passes the value.
    fn clCreateFromVA_APIMediaSurfaceINTEL(&self, handle: usize, context: ClContext, flags: ClMemFlags, surface: VASurfaceID, plane: u32, errcode_ret: &mut ClInt) -> ClMem;
    /// `clEnqueueAcquireVA_APIMediaSurfacesINTEL()`.
    fn clEnqueueAcquireVA_APIMediaSurfacesINTEL(&self, handle: usize, command_queue: ClCommandQueue, num_objects: u32, mem_objects: &[ClMem], num_events_in_wait_list: u32, event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt;
    /// `clEnqueueReleaseVA_APIMediaSurfacesINTEL()`.
    fn clEnqueueReleaseVA_APIMediaSurfacesINTEL(&self, handle: usize, command_queue: ClCommandQueue, num_objects: u32, mem_objects: &[ClMem], num_events_in_wait_list: u32, event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt;
    /// `clCreateFromDX9MediaSurfaceKHR()`.
    fn clCreateFromDX9MediaSurfaceKHR(&self, handle: usize, context: ClContext, flags: ClMemFlags, adapter_type: ClDx9MediaAdapterTypeKhr, surface_info: &ClDx9SurfaceInfoKhr, plane: u32, errcode_ret: &mut ClInt) -> ClMem;
    /// `clEnqueueAcquireDX9MediaSurfacesKHR()`.
    fn clEnqueueAcquireDX9MediaSurfacesKHR(&self, handle: usize, command_queue: ClCommandQueue, num_objects: u32, mem_objects: &[ClMem], num_events_in_wait_list: u32, event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt;
    /// `clEnqueueReleaseDX9MediaSurfacesKHR()`.
    fn clEnqueueReleaseDX9MediaSurfacesKHR(&self, handle: usize, command_queue: ClCommandQueue, num_objects: u32, mem_objects: &[ClMem], num_events_in_wait_list: u32, event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt;
    /// `clCreateFromD3D11Texture2DKHR()`.  C passes `ID3D11Texture2D *`;
    /// the port passes the handle value.
    fn clCreateFromD3D11Texture2DKHR(&self, handle: usize, context: ClContext, flags: ClMemFlags, resource: usize, subresource: u32, errcode_ret: &mut ClInt) -> ClMem;
    /// `clEnqueueAcquireD3D11ObjectsKHR()`.
    fn clEnqueueAcquireD3D11ObjectsKHR(&self, handle: usize, command_queue: ClCommandQueue, num_objects: u32, mem_objects: &[ClMem], num_events_in_wait_list: u32, event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt;
    /// `clEnqueueReleaseD3D11ObjectsKHR()`.
    fn clEnqueueReleaseD3D11ObjectsKHR(&self, handle: usize, command_queue: ClCommandQueue, num_objects: u32, mem_objects: &[ClMem], num_events_in_wait_list: u32, event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt;
    /// `clGetDeviceIDsFromVA_APIMediaAdapterINTEL()`.
    fn clGetDeviceIDsFromVA_APIMediaAdapterINTEL(&self, handle: usize, platform: ClPlatformId, media_adapter_type: ClVaApiDeviceSourceIntel, media_adapter: usize, media_adapter_set: ClVaApiDeviceSetIntel, num_entries: u32, devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt;
    /// `clGetDeviceIDsFromDX9MediaAdapterKHR()`.
    fn clGetDeviceIDsFromDX9MediaAdapterKHR(&self, handle: usize, platform: ClPlatformId, num_media_adapters: u32, media_adapter_type: &mut ClDx9MediaAdapterTypeKhr, media_adapters: Option<&mut [usize]>, media_adapter_set: ClDx9MediaAdapterSetKhr, num_entries: u32, devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt;
    /// `clGetDeviceIDsFromD3D11KHR()`.
    fn clGetDeviceIDsFromD3D11KHR(&self, handle: usize, platform: ClPlatformId, d3d_device_source: ClD3d11DeviceSourceKhr, d3d_object: usize, d3d_device_set: ClD3d11DeviceSetKhr, num_entries: u32, devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt;
    /// `clImportMemoryARM()` (statically linked).  C passes `&fd`; the port
    /// passes the fd value.
    fn clImportMemoryARM(&self, context: ClContext, flags: ClMemFlags, properties: &[ClImportPropertiesArm], fd: i32, size: usize, errcode_ret: &mut ClInt) -> ClMem;
    /// `clCreateImageFromIOSurfaceWithPropertiesAPPLE()`.
    fn clCreateImageFromIOSurfaceWithPropertiesAPPLE(&self, context: ClContext, flags: ClMemFlags, image_format: &ClImageFormat, image_desc: &ClImageDesc, properties: &[ClIosurfacePropertiesApple], errcode_ret: &mut ClInt) -> ClMem;

    // ---- platform helpers (libva / VideoToolbox / libavcodec / d3d9)

    /// `vaDisplayIsValid()` (libva).
    fn va_display_is_valid(&self, display: VADisplay) -> bool;
    /// `CVPixelBufferGetIOSurface()` (VideoToolbox).
    fn cv_pixel_buffer_get_iosurface(&self, pixbuf: CVPixelBufferRef) -> Option<IOSurfaceRef>;
    /// `ff_qsv_get_surface_base_handle()` (libavcodec/qsv.c, CONFIG_LIBMFX).
    fn ff_qsv_get_surface_base_handle(&self, surf: usize, base_dev_typ: i32, base_handle: &mut usize) -> i32;
    /// `IDirect3DDeviceManager9_OpenDeviceHandle()` (HRESULT return).
    fn d3d9_open_device_handle(&self, devmgr: usize, device_handle: &mut usize) -> i32;
    /// `IDirect3DDeviceManager9_LockDevice()` (HRESULT return).
    fn d3d9_lock_device(&self, devmgr: usize, device_handle: usize, device: &mut usize, locked: &mut bool) -> i32;
    /// `IDirect3DDeviceManager9_UnlockDevice()`.
    fn d3d9_unlock_device(&self, devmgr: usize, device_handle: usize, locked: bool) -> i32;
    /// `IDirect3DDeviceManager9_CloseDeviceHandle()`.
    fn d3d9_close_device_handle(&self, devmgr: usize, device_handle: usize) -> i32;
}

// ------------------------------------------------------------ static tables

/// `opencl_platform_params[]` (hwcontext_opencl.c).
pub struct OpenCLPlatformParam {
    pub key: &'static str,
    pub name: ClPlatformInfo,
}

/// `opencl_platform_params[]` (hwcontext_opencl.c).
pub const OPENCL_PLATFORM_PARAMS: [OpenCLPlatformParam; 5] = [
    OpenCLPlatformParam { key: "platform_profile", name: CL_PLATFORM_PROFILE },
    OpenCLPlatformParam { key: "platform_version", name: CL_PLATFORM_VERSION },
    OpenCLPlatformParam { key: "platform_name", name: CL_PLATFORM_NAME },
    OpenCLPlatformParam { key: "platform_vendor", name: CL_PLATFORM_VENDOR },
    OpenCLPlatformParam { key: "platform_extensions", name: CL_PLATFORM_EXTENSIONS },
];

/// `opencl_device_params[]` (hwcontext_opencl.c).
pub struct OpenCLDeviceParam {
    pub key: &'static str,
    pub name: ClDeviceInfo,
}

/// `opencl_device_params[]` (hwcontext_opencl.c).
pub const OPENCL_DEVICE_PARAMS: [OpenCLDeviceParam; 6] = [
    OpenCLDeviceParam { key: "device_name", name: CL_DEVICE_NAME },
    OpenCLDeviceParam { key: "device_vendor", name: CL_DEVICE_VENDOR },
    OpenCLDeviceParam { key: "driver_version", name: CL_DRIVER_VERSION },
    OpenCLDeviceParam { key: "device_version", name: CL_DEVICE_VERSION },
    OpenCLDeviceParam { key: "device_profile", name: CL_DEVICE_PROFILE },
    OpenCLDeviceParam { key: "device_extensions", name: CL_DEVICE_EXTENSIONS },
];

/// `opencl_device_types[]` (hwcontext_opencl.c).
pub struct OpenCLDeviceTypeParam {
    pub key: &'static str,
    pub type_: ClDeviceType,
}

/// `opencl_device_types[]` (hwcontext_opencl.c).
pub const OPENCL_DEVICE_TYPES: [OpenCLDeviceTypeParam; 6] = [
    OpenCLDeviceTypeParam { key: "cpu", type_: CL_DEVICE_TYPE_CPU },
    OpenCLDeviceTypeParam { key: "gpu", type_: CL_DEVICE_TYPE_GPU },
    OpenCLDeviceTypeParam { key: "accelerator", type_: CL_DEVICE_TYPE_ACCELERATOR },
    OpenCLDeviceTypeParam { key: "custom", type_: CL_DEVICE_TYPE_CUSTOM },
    OpenCLDeviceTypeParam { key: "default", type_: CL_DEVICE_TYPE_DEFAULT },
    OpenCLDeviceTypeParam { key: "all", type_: CL_DEVICE_TYPE_ALL },
];

// ------------------------------------------------------------ string helpers

/// `opencl_get_platform_string()` (hwcontext_opencl.c).
pub fn opencl_get_platform_string(cl: &Arc<dyn Opencl>, platform_id: ClPlatformId, key: ClPlatformInfo) -> Option<String> {
    let mut size = 0usize;
    let cle = cl.clGetPlatformInfo(platform_id, key, 0, None, Some(&mut size));
    if cle != CL_SUCCESS {
        return None;
    }
    let mut str_ = av_malloc(size)?;
    let cle = cl.clGetPlatformInfo(platform_id, key, size, Some(&mut str_), Some(&mut size));
    if cle != CL_SUCCESS {
        // C: av_free(str); return NULL;
        return None;
    }
    // C: av_assert0(strlen(str) + 1 == size);
    let nul = str_.iter().position(|&b| b == 0).expect("av_assert0(strlen(str) + 1 == size)");
    assert_eq!(nul + 1, size, "av_assert0(strlen(str) + 1 == size)");
    Some(String::from_utf8_lossy(&str_[..nul]).into_owned())
}

/// `opencl_get_device_string()` (hwcontext_opencl.c).
pub fn opencl_get_device_string(cl: &Arc<dyn Opencl>, device_id: ClDeviceId, key: ClDeviceInfo) -> Option<String> {
    let mut size = 0usize;
    let cle = cl.clGetDeviceInfo(device_id, key, 0, None, Some(&mut size));
    if cle != CL_SUCCESS {
        return None;
    }
    let mut str_ = av_malloc(size)?;
    let cle = cl.clGetDeviceInfo(device_id, key, size, Some(&mut str_), Some(&mut size));
    if cle != CL_SUCCESS {
        // C: av_free(str); return NULL;
        return None;
    }
    // C: av_assert0(strlen(str) + 1 == size);
    let nul = str_.iter().position(|&b| b == 0).expect("av_assert0(strlen(str) + 1 == size)");
    assert_eq!(nul + 1, size, "av_assert0(strlen(str) + 1 == size)");
    Some(String::from_utf8_lossy(&str_[..nul]).into_owned())
}

/// `opencl_check_platform_extension()` (hwcontext_opencl.c).
pub fn opencl_check_platform_extension(cl: &Arc<dyn Opencl>, platform_id: ClPlatformId, name: &str) -> i32 {
    let mut found = 0;
    if let Some(str_) = opencl_get_platform_string(cl, platform_id, CL_PLATFORM_EXTENSIONS) {
        if av_stristr(&str_, name).is_some() {
            found = 1;
        }
    }
    found
}

/// `opencl_check_device_extension()` (hwcontext_opencl.c).
pub fn opencl_check_device_extension(cl: &Arc<dyn Opencl>, device_id: ClDeviceId, name: &str) -> i32 {
    let mut found = 0;
    if let Some(str_) = opencl_get_device_string(cl, device_id, CL_DEVICE_EXTENSIONS) {
        if av_stristr(&str_, name).is_some() {
            found = 1;
        }
    }
    found
}

/// `opencl_check_extension()` (hwcontext_opencl.c, `av_unused` upstream).
pub fn opencl_check_extension(hwdev: &AVHWDeviceContext, name: &str) -> i32 {
    let cl = &hwdev.cl;
    let priv_ = hwdev.opencl_ctx().expect("hwctx");
    if opencl_check_platform_extension(cl, priv_.platform_id, name) != 0 {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!("{} found as platform extension.\n", name),
        );
        return 1;
    }
    let hwctx = &priv_.p;
    if opencl_check_device_extension(cl, hwctx.device_id, name) != 0 {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!("{} found as device extension.\n", name),
        );
        return 1;
    }
    0
}

// ------------------------------------------------------------ error callback

/// `opencl_error_callback()` (hwcontext_opencl.c, `CL_CALLBACK`).
pub fn opencl_error_callback(errinfo: &str, _private_info: Option<&()>, _cb: usize, user_data: &mut AVHWDeviceContext) {
    av_log(
        Some(&user_data.log),
        AV_LOG_ERROR,
        &format!("OpenCL error: {}\n", errinfo),
    );
}

/// `opencl_device_free()` (hwcontext_opencl.c).
pub fn opencl_device_free(hwdev: &mut AVHWDeviceContext) {
    let cl = hwdev.cl.clone();
    let context = hwdev.opencl_ctx().expect("hwctx").p.context;
    let cle = cl.clReleaseContext(context);
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!("Failed to release OpenCL context: {}.\n", cle),
        );
    }
}

// ------------------------------------------------------------ enumeration

/// `opencl_enumerate_platforms()` (hwcontext_opencl.c).
pub fn opencl_enumerate_platforms(
    hwdev: &AVHWDeviceContext,
    nb_platforms: &mut u32,
    platforms: &mut Option<Vec<ClPlatformId>>,
    _context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let cle = cl.clGetPlatformIDs(0, &mut [], Some(nb_platforms));
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!("Failed to get number of OpenCL platforms: {}.\n", cle),
        );
        return averror(ENODEV);
    }
    av_log(
        Some(&hwdev.log),
        AV_LOG_DEBUG,
        &format!("{} OpenCL platforms found.\n", *nb_platforms),
    );

    let mut plat = vec![0usize; *nb_platforms as usize];
    let cle = cl.clGetPlatformIDs(*nb_platforms, &mut plat, None);
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!("Failed to get list of OpenCL platforms: {}.\n", cle),
        );
        *platforms = None; // C: av_freep(platforms)
        return averror(ENODEV);
    }
    *platforms = Some(plat);
    0
}

/// `opencl_filter_platform()` (hwcontext_opencl.c).
pub fn opencl_filter_platform(
    hwdev: &AVHWDeviceContext,
    platform_id: ClPlatformId,
    platform_name: &str,
    context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let opts = match context {
        SelectorContext::Opts(opts) => opts,
        _ => None,
    };
    let mut ret = 0;
    for param in &OPENCL_PLATFORM_PARAMS {
        let param_entry = match av_dict_get(opts.as_ref(), param.key, None, 0) {
            Some(e) => e,
            None => continue,
        };
        let str_ = match opencl_get_platform_string(cl, platform_id, param.name) {
            Some(s) => s,
            None => {
                av_log(
                    Some(&hwdev.log),
                    AV_LOG_ERROR,
                    &format!(
                        "Failed to query {} of platform \"{}\".\n",
                        param.key, platform_name
                    ),
                );
                return AVERROR_UNKNOWN;
            }
        };
        let value = param_entry.value.clone().unwrap_or_default();
        if av_stristr(&str_, &value).is_none() {
            av_log(
                Some(&hwdev.log),
                AV_LOG_DEBUG,
                &format!("{} does not match (\"{}\").\n", param_entry.key, str_),
            );
            ret = 1;
        }
    }
    ret
}

/// `opencl_enumerate_devices()` (hwcontext_opencl.c).
pub fn opencl_enumerate_devices(
    hwdev: &AVHWDeviceContext,
    platform_id: ClPlatformId,
    platform_name: &str,
    nb_devices: &mut u32,
    devices: &mut Option<Vec<ClDeviceId>>,
    _context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let cle = cl.clGetDeviceIDs(platform_id, CL_DEVICE_TYPE_ALL, 0, &mut [], Some(nb_devices));
    if cle == CL_DEVICE_NOT_FOUND {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!("No devices found on platform \"{}\".\n", platform_name),
        );
        *nb_devices = 0;
        return 0;
    } else if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!(
                "Failed to get number of devices on platform \"{}\": {}.\n",
                platform_name, cle
            ),
        );
        return averror(ENODEV);
    }
    av_log(
        Some(&hwdev.log),
        AV_LOG_DEBUG,
        &format!(
            "{} OpenCL devices found on platform \"{}\".\n",
            *nb_devices, platform_name
        ),
    );

    let mut devs = vec![0usize; *nb_devices as usize];
    let cle = cl.clGetDeviceIDs(platform_id, CL_DEVICE_TYPE_ALL, *nb_devices, &mut devs, None);
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!(
                "Failed to get list of devices on platform \"{}\": {}.\n",
                platform_name, cle
            ),
        );
        *devices = None; // C: av_freep(devices)
        return averror(ENODEV);
    }
    *devices = Some(devs);
    0
}

/// `opencl_filter_device()` (hwcontext_opencl.c).
pub fn opencl_filter_device(
    hwdev: &AVHWDeviceContext,
    device_id: ClDeviceId,
    device_name: &str,
    context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let opts = match context {
        SelectorContext::Opts(opts) => opts,
        _ => None,
    };
    let mut ret = 0;

    if let Some(param) = av_dict_get(opts.as_ref(), "device_type", None, 0) {
        let mut match_type: ClDeviceType = 0;
        let mut device_type: ClDeviceType = 0;
        for t in &OPENCL_DEVICE_TYPES {
            if t.key == param.value.clone().unwrap_or_default() {
                match_type = t.type_;
                break;
            }
        }
        if match_type == 0 {
            av_log(
                Some(&hwdev.log),
                AV_LOG_ERROR,
                &format!("Unknown device type {}.\n", param.value.clone().unwrap_or_default()),
            );
            return averror(EINVAL);
        }

        let mut bytes = device_type.to_ne_bytes();
        let cle = cl.clGetDeviceInfo(device_id, CL_DEVICE_TYPE, bytes.len(), Some(&mut bytes), None);
        if cle != CL_SUCCESS {
            av_log(
                Some(&hwdev.log),
                AV_LOG_ERROR,
                &format!("Failed to query device type of device \"{}\".\n", device_name),
            );
            return AVERROR_UNKNOWN;
        }
        device_type = ClDeviceType::from_ne_bytes(bytes);

        if device_type & match_type == 0 {
            av_log(Some(&hwdev.log), AV_LOG_DEBUG, "device_type does not match.\n");
            return 1;
        }
    }

    for param in &OPENCL_DEVICE_PARAMS {
        let param_entry = match av_dict_get(opts.as_ref(), param.key, None, 0) {
            Some(e) => e,
            None => continue,
        };
        let str_ = match opencl_get_device_string(cl, device_id, param.name) {
            Some(s) => s,
            None => {
                av_log(
                    Some(&hwdev.log),
                    AV_LOG_ERROR,
                    &format!(
                        "Failed to query {} of device \"{}\".\n",
                        param.key, device_name
                    ),
                );
                return AVERROR_UNKNOWN;
            }
        };
        let value = param_entry.value.clone().unwrap_or_default();
        if av_stristr(&str_, &value).is_none() {
            av_log(
                Some(&hwdev.log),
                AV_LOG_DEBUG,
                &format!("{} does not match (\"{}\").\n", param_entry.key, str_),
            );
            ret = 1;
        }
    }
    ret
}

// ------------------------------------------------------------ device create

/// `opencl_device_create_internal()` (hwcontext_opencl.c).
pub fn opencl_device_create_internal(
    hwdev: &mut AVHWDeviceContext,
    selector: &OpenCLDeviceSelector,
    props: Option<&mut [ClContextProperties]>,
) -> i32 {
    let cl = hwdev.cl.clone();
    let mut nb_platforms: u32 = 0;
    let mut platforms: Option<Vec<ClPlatformId>> = None;
    let mut platform_id: ClPlatformId = 0;
    let mut nb_devices: u32 = 0;
    let mut devices: Option<Vec<ClDeviceId>> = None;
    let mut default_props = [0i64; 3];
    let mut platform_name_src: Option<String> = None;
    let mut device_name_src: Option<String> = None;
    let enumerate_platforms = selector.enumerate_platforms.expect("selector->enumerate_platforms");
    let enumerate_devices = selector.enumerate_devices.expect("selector->enumerate_devices");
    // C: av_assert0(selector->enumerate_platforms && selector->enumerate_devices);

    let err = enumerate_platforms(hwdev, &mut nb_platforms, &mut platforms, selector.context.clone());
    if err != 0 {
        return err;
    }

    let err = 'create: {
        let mut found: i32 = 0;
        let mut err: i32;
        let platform_count = nb_platforms as usize;
        for p in 0..platform_count {
            let platforms_vec = platforms.as_ref().expect("platforms");
            let platform = platforms_vec[p];

            if selector.platform_index >= 0 && selector.platform_index != p as i32 {
                continue;
            }

            platform_name_src = opencl_get_platform_string(&cl, platform, CL_PLATFORM_NAME);
            let platform_name: String = platform_name_src
                .clone()
                .unwrap_or_else(|| "Unknown Platform".to_string());

            if let Some(filter_platform) = selector.filter_platform {
                err = filter_platform(hwdev, platform, &platform_name, selector.context.clone());
                if err < 0 {
                    break 'create err;
                }
                if err > 0 {
                    continue;
                }
            }

            err = enumerate_devices(
                hwdev,
                platform,
                &platform_name,
                &mut nb_devices,
                &mut devices,
                selector.context.clone(),
            );
            if err < 0 {
                continue;
            }

            let device_count = nb_devices as usize;
            for d in 0..device_count {
                let devices_vec = devices.as_ref().expect("devices");
                let device = devices_vec[d];

                if selector.device_index >= 0 && selector.device_index != d as i32 {
                    continue;
                }

                device_name_src = opencl_get_device_string(&cl, device, CL_DEVICE_NAME);
                let device_name: String = device_name_src
                    .clone()
                    .unwrap_or_else(|| "Unknown Device".to_string());

                if let Some(filter_device) = selector.filter_device {
                    err = filter_device(hwdev, device, &device_name, selector.context.clone());
                    if err < 0 {
                        break 'create err;
                    }
                    if err > 0 {
                        continue;
                    }
                }

                av_log(
                    Some(&hwdev.log),
                    AV_LOG_VERBOSE,
                    &format!("{}.{}: {} / {}\n", p, d, platform_name, device_name),
                );

                found += 1;
                platform_id = platform;
                hwdev.opencl_ctx_mut().expect("hwctx").p.device_id = device;
            }
            devices = None; // C: av_freep(&devices)
        }

        if found == 0 {
            av_log(Some(&hwdev.log), AV_LOG_ERROR, "No matching devices found.\n");
            break 'create averror(ENODEV);
        }
        if found > 1 {
            av_log(
                Some(&hwdev.log),
                AV_LOG_ERROR,
                "More than one matching device found.\n",
            );
            break 'create averror(ENODEV);
        }

        let props_slice: &mut [ClContextProperties] = match props {
            Some(p) => {
                if p[0] == CL_CONTEXT_PLATFORM && p[1] == 0 {
                    p[1] = platform_id as i64;
                }
                p
            }
            None => {
                default_props[0] = CL_CONTEXT_PLATFORM;
                default_props[1] = platform_id as i64;
                default_props[2] = 0;
                &mut default_props
            }
        };

        let device_id = hwdev.opencl_ctx().expect("hwctx").p.device_id;
        let mut cle: ClInt = 0;
        let context = cl.clCreateContext(
            Some(props_slice),
            Some(&[device_id]),
            Some(opencl_error_callback),
            Some(hwdev),
            Some(&mut cle),
        );
        if context == 0 {
            av_log(
                Some(&hwdev.log),
                AV_LOG_ERROR,
                &format!("Failed to create OpenCL context: {}.\n", cle),
            );
            break 'create averror(ENODEV);
        }
        hwdev.opencl_ctx_mut().expect("hwctx").p.context = context;

        hwdev.free = Some(opencl_device_free);

        0
    };

    // C: fail: label — av_freep everything.  The Rust locals drop here,
    // which is the same deallocation (the C av_freep calls only matter
    // because C has no drop glue).
    let _ = (platform_name_src, device_name_src, platforms, devices);
    err
}

/// `opencl_device_create()` (hwcontext_opencl.c).
pub fn opencl_device_create(
    hwdev: &mut AVHWDeviceContext,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    let mut selector = OpenCLDeviceSelector {
        platform_index: -1,
        device_index: -1,
        context: SelectorContext::Opts(opts.cloned()),
        enumerate_platforms: Some(opencl_enumerate_platforms),
        filter_platform: Some(opencl_filter_platform),
        enumerate_devices: Some(opencl_enumerate_devices),
        filter_device: Some(opencl_filter_device),
    };

    if let Some(device) = device {
        if !device.is_empty() {
            // C: if (device && device[0]) — match one or both indices.
            let (p, d, ret) = opencl_sscanf_device(device);
            if ret < 1 {
                av_log(
                    Some(&hwdev.log),
                    AV_LOG_ERROR,
                    &format!(
                        "Invalid OpenCL platform/device index specification \"{}\".\n",
                        device
                    ),
                );
                return averror(EINVAL);
            }
            selector.platform_index = p;
            selector.device_index = d;
        }
    }

    opencl_device_create_internal(hwdev, &selector, None)
}

/// One `%d` conversion of `sscanf`: skip C `isspace`, optional sign, digits
/// accumulated into `i64` saturated at the `i64` bounds, then clamped to
/// `i32::MIN/MAX` (the real ffmpeg 9.1 Gyan UCRT oracle saturates; gcc's
/// msvcrt/ucrt64 runtimes truncate — C UB, see the module docs).  `Eof` =
/// input failure before the conversion completed, `Match` = matching
/// failure.
fn scan_int(bytes: &[u8], pos: &mut usize) -> Result<i32, SscanfFailure> {
    while *pos < bytes.len() && is_c_isspace(bytes[*pos]) {
        *pos += 1;
    }
    if *pos >= bytes.len() {
        return Err(SscanfFailure::Eof);
    }
    let mut neg = false;
    if bytes[*pos] == b'+' || bytes[*pos] == b'-' {
        neg = bytes[*pos] == b'-';
        *pos += 1;
    }
    let mut val: i64 = 0;
    let mut any = false;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        any = true;
        let digit = (bytes[*pos] - b'0') as i64;
        val = if neg {
            val.saturating_mul(10).saturating_sub(digit)
        } else {
            val.saturating_mul(10).saturating_add(digit)
        };
        *pos += 1;
    }
    if !any {
        return Err(if *pos >= bytes.len() {
            SscanfFailure::Eof
        } else {
            SscanfFailure::Match
        });
    }
    // C UB on %d overflow: the real ffmpeg 9.1 (Gyan UCRT) clamps to the
    // i32 bounds; gcc's runtimes truncate.  Match the real ffmpeg oracle.
    Ok(val.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
}

/// `sscanf` failure kinds (C `EOF` vs `0` return).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SscanfFailure {
    Eof,
    Match,
}

/// C `isspace()` (the "C" locale).
fn is_c_isspace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// The `sscanf(device, ".%d", &d)` / `sscanf(device, "%d.%d", &p, &d)` block
/// of `opencl_device_create()` (hwcontext_opencl.c), ported with MSVC/UCRT
/// semantics (see the module docs).  Returns `(p, d, ret)`.
pub fn opencl_sscanf_device(device: &str) -> (i32, i32, i32) {
    let bytes = device.as_bytes();
    let mut p: i32 = -1;
    let mut d: i32 = -1;
    let mut ret: i32;
    if bytes.first() == Some(&b'.') {
        // ret = sscanf(device, ".%d", &d);
        let mut pos = 1usize; // the '.' directive matches bytes[0]
        match scan_int(bytes, &mut pos) {
            Ok(v) => {
                d = v;
                ret = 1;
            }
            Err(SscanfFailure::Eof) => ret = -1,
            Err(SscanfFailure::Match) => ret = 0,
        }
    } else {
        // ret = sscanf(device, "%d.%d", &p, &d);
        let mut pos = 0usize;
        match scan_int(bytes, &mut pos) {
            Ok(v) => {
                p = v;
                ret = 1;
                if pos < bytes.len() && bytes[pos] == b'.' {
                    pos += 1;
                    if let Ok(v) = scan_int(bytes, &mut pos) {
                        d = v;
                        ret = 2;
                    }
                }
            }
            Err(SscanfFailure::Eof) => ret = -1,
            Err(SscanfFailure::Match) => ret = 0,
        }
    }
    (p, d, ret)
}

// ------------------------------------------------------------ device init

/// `opencl_device_init()` (hwcontext_opencl.c).
pub fn opencl_device_init(hwdev: &mut AVHWDeviceContext) -> i32 {
    let cl = hwdev.cl.clone();
    let log = hwdev.log.clone();

    let (context, device_id, user_command_queue) = {
        let hwctx = hwdev.opencl_ctx().expect("hwctx").p;
        (hwctx.context, hwctx.device_id, hwctx.command_queue)
    };

    let priv_command_queue: ClCommandQueue;
    if user_command_queue != 0 {
        let cle = cl.clRetainCommandQueue(user_command_queue);
        if cle != CL_SUCCESS {
            av_log(
                Some(&log),
                AV_LOG_ERROR,
                &format!("Failed to retain external command queue: {}.\n", cle),
            );
            return averror(EIO);
        }
        priv_command_queue = user_command_queue;
    } else {
        let mut qcle: ClInt = 0;
        let q = cl.clCreateCommandQueue(context, device_id, 0, Some(&mut qcle));
        if q == 0 {
            av_log(
                Some(&log),
                AV_LOG_ERROR,
                &format!("Failed to create internal command queue: {}.\n", qcle),
            );
            return averror(EIO);
        }
        priv_command_queue = q;
    }

    let platform_id: ClPlatformId;
    {
        let mut bytes = [0u8; std::mem::size_of::<ClPlatformId>()];
        let cle = cl.clGetDeviceInfo(
            device_id,
            CL_DEVICE_PLATFORM,
            bytes.len(),
            Some(&mut bytes),
            None,
        );
        if cle != CL_SUCCESS {
            av_log(
                Some(&log),
                AV_LOG_ERROR,
                "Failed to determine the OpenCL platform containing the device.\n",
            );
            return averror(EIO);
        }
        platform_id = usize::from_ne_bytes(bytes);
    }

    // C writes priv->command_queue / priv->platform_id before the extension
    // checks (opencl_check_extension reads priv->platform_id); the remaining
    // fields are written at the end.
    hwdev.opencl_ctx_mut().expect("hwctx").command_queue = priv_command_queue;
    hwdev.opencl_ctx_mut().expect("hwctx").platform_id = platform_id;

    // The CL_FUNC macro: look up each extension function, log, and record
    // the handle.  `fail` short-circuits the remaining lookups.  The handles
    // are collected into locals and written to the device context at the end
    // (the extension checks below borrow `hwdev` immutably).
    macro_rules! cl_func {
        ($name:ident, $desc:expr, $fail:ident, $out:ident) => {
            if $fail == 0 {
                let addr = cl.clGetExtensionFunctionAddressForPlatform(platform_id, stringify!($name));
                $out = addr;
                if addr.is_none() {
                    av_log(
                        Some(&log),
                        AV_LOG_VERBOSE,
                        &format!("{} function not found ({}).\n", $desc, stringify!($name)),
                    );
                    $fail = 1;
                } else {
                    av_log(
                        Some(&log),
                        AV_LOG_VERBOSE,
                        &format!("{} function found ({}).\n", $desc, stringify!($name)),
                    );
                }
            }
        };
    }

    let mut clCreateImageFromFdINTEL: Option<usize> = None;
    let mut clCreateFromVA_APIMediaSurfaceINTEL: Option<usize> = None;
    let mut clEnqueueAcquireVA_APIMediaSurfacesINTEL: Option<usize> = None;
    let mut clEnqueueReleaseVA_APIMediaSurfacesINTEL: Option<usize> = None;
    let mut clCreateFromDX9MediaSurfaceKHR: Option<usize> = None;
    let mut clEnqueueAcquireDX9MediaSurfacesKHR: Option<usize> = None;
    let mut clEnqueueReleaseDX9MediaSurfacesKHR: Option<usize> = None;
    let mut clCreateFromD3D11Texture2DKHR: Option<usize> = None;
    let mut clEnqueueAcquireD3D11ObjectsKHR: Option<usize> = None;
    let mut clEnqueueReleaseD3D11ObjectsKHR: Option<usize> = None;

    // HAVE_OPENCL_DRM_BEIGNET
    let beignet_drm_mapping_usable;
    {
        let mut fail = 0;
        cl_func!(clCreateImageFromFdINTEL, "Beignet DRM to OpenCL image mapping", fail, clCreateImageFromFdINTEL);
        if fail != 0 {
            av_log(Some(&log), AV_LOG_WARNING, "Beignet DRM to OpenCL mapping not usable.\n");
            beignet_drm_mapping_usable = 0;
        } else {
            beignet_drm_mapping_usable = 1;
        }
    }

    // HAVE_OPENCL_VAAPI_INTEL_MEDIA
    let qsv_mapping_usable;
    {
        let va_ext = "cl_intel_va_api_media_sharing";
        let mut usable = false;
        if opencl_check_extension(hwdev, va_ext) == 0 {
            av_log(
                Some(&log),
                AV_LOG_VERBOSE,
                &format!("The {} extension is required for QSV to OpenCL mapping.\n", va_ext),
            );
        } else {
            let mut props_size: usize = 0;
            let cle = cl.clGetContextInfo(context, CL_CONTEXT_PROPERTIES, 0, None, Some(&mut props_size));
            if cle != CL_SUCCESS {
                av_log(
                    Some(&log),
                    AV_LOG_VERBOSE,
                    &format!("Failed to get context properties: {}.\n", cle),
                );
            } else if props_size == 0 {
                av_log(
                    Some(&log),
                    AV_LOG_VERBOSE,
                    "Media sharing must be enabled on context creation to use QSV to OpenCL mapping.\n",
                );
            } else {
                let mut props = av_malloc(props_size);
                if props.is_none() {
                    return averror(ENOMEM);
                }
                let mut props_vec = props.take().expect("props allocated");
                let cle = cl.clGetContextInfo(context, CL_CONTEXT_PROPERTIES, props_size, Some(&mut props_vec), None);
                if cle != CL_SUCCESS {
                    av_log(
                        Some(&log),
                        AV_LOG_VERBOSE,
                        &format!("Failed to get context properties: {}.\n", cle),
                    );
                } else {
                    let nprops = props_size / std::mem::size_of::<ClContextProperties>();
                    let mut va_display: VADisplay = 0;
                    let mut i = 0usize;
                    // C: for (i = 0; i < (props_size / sizeof(*props) - 1); i++)
                    // (saturating: C underflows to a huge loop on props_size < 8,
                    // which is driver UB; the port treats it as "no display").
                    while i + 1 < nprops {
                        let mut b = [0u8; 8];
                        b.copy_from_slice(&props_vec[i * 8..i * 8 + 8]);
                        if i64::from_ne_bytes(b) == CL_CONTEXT_VA_API_DISPLAY_INTEL {
                            let mut b2 = [0u8; 8];
                            b2.copy_from_slice(&props_vec[(i + 1) * 8..(i + 1) * 8 + 8]);
                            va_display = i64::from_ne_bytes(b2) as usize;
                            break;
                        }
                        i += 1;
                    }
                    if va_display == 0 {
                        av_log(
                            Some(&log),
                            AV_LOG_VERBOSE,
                            "Media sharing must be enabled on context creation to use QSV to OpenCL mapping.\n",
                        );
                    } else if !cl.va_display_is_valid(va_display) {
                        av_log(
                            Some(&log),
                            AV_LOG_VERBOSE,
                            "A valid VADisplay is required on context creation to use QSV to OpenCL mapping.\n",
                        );
                    } else {
                        let mut fail = 0;
                        cl_func!(clCreateFromVA_APIMediaSurfaceINTEL, "Intel QSV to OpenCL mapping", fail, clCreateFromVA_APIMediaSurfaceINTEL);
                        cl_func!(clEnqueueAcquireVA_APIMediaSurfacesINTEL, "Intel QSV in OpenCL acquire", fail, clEnqueueAcquireVA_APIMediaSurfacesINTEL);
                        cl_func!(clEnqueueReleaseVA_APIMediaSurfacesINTEL, "Intel QSV in OpenCL release", fail, clEnqueueReleaseVA_APIMediaSurfacesINTEL);
                        usable = fail == 0;
                    }
                }
                // C: av_free(props)
            }
        }
        if !usable {
            av_log(Some(&log), AV_LOG_WARNING, "QSV to OpenCL mapping not usable.\n");
            qsv_mapping_usable = 0;
        } else {
            qsv_mapping_usable = 1;
        }
    }

    // HAVE_OPENCL_DXVA2
    let dxva2_mapping_usable;
    let mut dx9_media_adapter_type: ClDx9MediaAdapterTypeKhr = 0;
    {
        let mut fail = 0;
        cl_func!(clCreateFromDX9MediaSurfaceKHR, "DXVA2 to OpenCL mapping", fail, clCreateFromDX9MediaSurfaceKHR);
        cl_func!(clEnqueueAcquireDX9MediaSurfacesKHR, "DXVA2 in OpenCL acquire", fail, clEnqueueAcquireDX9MediaSurfacesKHR);
        cl_func!(clEnqueueReleaseDX9MediaSurfacesKHR, "DXVA2 in OpenCL release", fail, clEnqueueReleaseDX9MediaSurfacesKHR);
        if fail != 0 {
            av_log(Some(&log), AV_LOG_WARNING, "DXVA2 to OpenCL mapping not usable.\n");
            dxva2_mapping_usable = 0;
        } else {
            dx9_media_adapter_type = CL_ADAPTER_D3D9EX_KHR;
            dxva2_mapping_usable = 1;
        }
    }

    // HAVE_OPENCL_D3D11
    let d3d11_mapping_usable;
    {
        let d3d11_ext = "cl_khr_d3d11_sharing";
        let nv12_ext = "cl_intel_d3d11_nv12_media_sharing";
        let mut fail = 0;
        if opencl_check_extension(hwdev, d3d11_ext) == 0 {
            av_log(
                Some(&log),
                AV_LOG_VERBOSE,
                &format!("The {} extension is required for D3D11 to OpenCL mapping.\n", d3d11_ext),
            );
            fail = 1;
        } else if opencl_check_extension(hwdev, nv12_ext) == 0 {
            av_log(
                Some(&log),
                AV_LOG_VERBOSE,
                &format!("The {} extension may be required for D3D11 to OpenCL mapping.\n", nv12_ext),
            );
            // Not fatal.
        }
        cl_func!(clCreateFromD3D11Texture2DKHR, "D3D11 to OpenCL mapping", fail, clCreateFromD3D11Texture2DKHR);
        cl_func!(clEnqueueAcquireD3D11ObjectsKHR, "D3D11 in OpenCL acquire", fail, clEnqueueAcquireD3D11ObjectsKHR);
        cl_func!(clEnqueueReleaseD3D11ObjectsKHR, "D3D11 in OpenCL release", fail, clEnqueueReleaseD3D11ObjectsKHR);
        if fail != 0 {
            av_log(Some(&log), AV_LOG_WARNING, "D3D11 to OpenCL mapping not usable.\n");
            d3d11_mapping_usable = 0;
        } else {
            d3d11_mapping_usable = 1;
        }
    }

    // HAVE_OPENCL_DRM_ARM
    let drm_arm_mapping_usable;
    {
        let drm_arm_ext = "cl_arm_import_memory";
        let image_ext = "cl_khr_image2d_from_buffer";
        let mut fail = 0;
        if opencl_check_extension(hwdev, drm_arm_ext) == 0 {
            av_log(
                Some(&log),
                AV_LOG_VERBOSE,
                &format!("The {} extension is required for DRM to OpenCL mapping on ARM.\n", drm_arm_ext),
            );
            fail = 1;
        }
        if opencl_check_extension(hwdev, image_ext) == 0 {
            av_log(
                Some(&log),
                AV_LOG_VERBOSE,
                &format!("The {} extension is required for DRM to OpenCL mapping on ARM.\n", image_ext),
            );
            fail = 1;
        }
        // clImportMemoryARM() is linked statically.
        if fail != 0 {
            av_log(Some(&log), AV_LOG_WARNING, "DRM to OpenCL mapping on ARM not usable.\n");
            drm_arm_mapping_usable = 0;
        } else {
            drm_arm_mapping_usable = 1;
        }
    }

    let priv_ = hwdev.opencl_ctx_mut().expect("hwctx");
    priv_.command_queue = priv_command_queue;
    priv_.platform_id = platform_id;
    priv_.clCreateImageFromFdINTEL = clCreateImageFromFdINTEL;
    priv_.clCreateFromVA_APIMediaSurfaceINTEL = clCreateFromVA_APIMediaSurfaceINTEL;
    priv_.clEnqueueAcquireVA_APIMediaSurfacesINTEL = clEnqueueAcquireVA_APIMediaSurfacesINTEL;
    priv_.clEnqueueReleaseVA_APIMediaSurfacesINTEL = clEnqueueReleaseVA_APIMediaSurfacesINTEL;
    priv_.clCreateFromDX9MediaSurfaceKHR = clCreateFromDX9MediaSurfaceKHR;
    priv_.clEnqueueAcquireDX9MediaSurfacesKHR = clEnqueueAcquireDX9MediaSurfacesKHR;
    priv_.clEnqueueReleaseDX9MediaSurfacesKHR = clEnqueueReleaseDX9MediaSurfacesKHR;
    priv_.clCreateFromD3D11Texture2DKHR = clCreateFromD3D11Texture2DKHR;
    priv_.clEnqueueAcquireD3D11ObjectsKHR = clEnqueueAcquireD3D11ObjectsKHR;
    priv_.clEnqueueReleaseD3D11ObjectsKHR = clEnqueueReleaseD3D11ObjectsKHR;
    priv_.beignet_drm_mapping_usable = beignet_drm_mapping_usable;
    priv_.qsv_mapping_usable = qsv_mapping_usable;
    priv_.dxva2_mapping_usable = dxva2_mapping_usable;
    priv_.dx9_media_adapter_type = dx9_media_adapter_type;
    priv_.d3d11_mapping_usable = d3d11_mapping_usable;
    priv_.drm_arm_mapping_usable = drm_arm_mapping_usable;

    0
}

/// `opencl_device_uninit()` (hwcontext_opencl.c).
pub fn opencl_device_uninit(hwdev: &mut AVHWDeviceContext) {
    let cl = hwdev.cl.clone();
    let priv_command_queue: ClCommandQueue;
    {
        let priv_ = hwdev.opencl_ctx().expect("hwctx");
        priv_command_queue = priv_.command_queue;
    }
    if priv_command_queue != 0 {
        let cle = cl.clReleaseCommandQueue(priv_command_queue);
        if cle != CL_SUCCESS {
            av_log(
                Some(&hwdev.log),
                AV_LOG_ERROR,
                &format!("Failed to release internal command queue reference: {}.\n", cle),
            );
        }
        hwdev.opencl_ctx_mut().expect("hwctx").command_queue = 0;
    }
}

// ------------------------------------------------------------ interop selectors

/// `opencl_filter_intel_media_vaapi_platform()` (hwcontext_opencl.c).
pub fn opencl_filter_intel_media_vaapi_platform(
    hwdev: &AVHWDeviceContext,
    platform_id: ClPlatformId,
    platform_name: &str,
    _context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    // This doesn't exist as a platform extension, so just test whether the
    // function we will use for device enumeration exists.
    if cl
        .clGetExtensionFunctionAddressForPlatform(platform_id, "clGetDeviceIDsFromVA_APIMediaAdapterINTEL")
        .is_none()
    {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!(
                "Platform {} does not export the VAAPI device enumeration function.\n",
                platform_name
            ),
        );
        1
    } else {
        0
    }
}

/// `opencl_enumerate_intel_media_vaapi_devices()` (hwcontext_opencl.c).
pub fn opencl_enumerate_intel_media_vaapi_devices(
    hwdev: &AVHWDeviceContext,
    platform_id: ClPlatformId,
    platform_name: &str,
    nb_devices: &mut u32,
    devices: &mut Option<Vec<ClDeviceId>>,
    context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let va_display = match context {
        SelectorContext::VaDisplay(d) => d,
        _ => 0,
    };
    let handle = match cl.clGetExtensionFunctionAddressForPlatform(
        platform_id,
        "clGetDeviceIDsFromVA_APIMediaAdapterINTEL",
    ) {
        Some(h) => h,
        None => {
            av_log(
                Some(&hwdev.log),
                AV_LOG_ERROR,
                "Failed to get address of clGetDeviceIDsFromVA_APIMediaAdapterINTEL().\n",
            );
            return AVERROR_UNKNOWN;
        }
    };

    let mut cle = cl.clGetDeviceIDsFromVA_APIMediaAdapterINTEL(
        handle,
        platform_id,
        CL_VA_API_DISPLAY_INTEL,
        va_display,
        CL_PREFERRED_DEVICES_FOR_VA_API_INTEL,
        0,
        &mut [],
        Some(nb_devices),
    );
    if cle == CL_DEVICE_NOT_FOUND {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!(
                "No VAAPI-supporting devices found on platform \"{}\".\n",
                platform_name
            ),
        );
        *nb_devices = 0;
        return 0;
    } else if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!(
                "Failed to get number of devices on platform \"{}\": {}.\n",
                platform_name, cle
            ),
        );
        return AVERROR_UNKNOWN;
    }

    let mut devs = vec![0usize; *nb_devices as usize];
    cle = cl.clGetDeviceIDsFromVA_APIMediaAdapterINTEL(
        handle,
        platform_id,
        CL_VA_API_DISPLAY_INTEL,
        va_display,
        CL_PREFERRED_DEVICES_FOR_VA_API_INTEL,
        *nb_devices,
        &mut devs,
        None,
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!(
                "Failed to get list of VAAPI-supporting devices on platform \"{}\": {}.\n",
                platform_name, cle
            ),
        );
        *devices = None; // C: av_freep(devices)
        return AVERROR_UNKNOWN;
    }
    *devices = Some(devs);
    0
}

/// `opencl_filter_intel_media_vaapi_device()` (hwcontext_opencl.c).
pub fn opencl_filter_intel_media_vaapi_device(
    hwdev: &AVHWDeviceContext,
    device_id: ClDeviceId,
    device_name: &str,
    _context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let va_ext = "cl_intel_va_api_media_sharing";
    if opencl_check_device_extension(cl, device_id, va_ext) != 0 {
        0
    } else {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!("Device {} does not support the {} extension.\n", device_name, va_ext),
        );
        1
    }
}

/// `opencl_filter_dxva2_platform()` (hwcontext_opencl.c).
pub fn opencl_filter_dxva2_platform(
    hwdev: &AVHWDeviceContext,
    platform_id: ClPlatformId,
    platform_name: &str,
    _context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let dx9_ext = "cl_khr_dx9_media_sharing";
    if opencl_check_platform_extension(cl, platform_id, dx9_ext) != 0 {
        0
    } else {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!("Platform {} does not support the {} extension.\n", platform_name, dx9_ext),
        );
        1
    }
}

/// `opencl_enumerate_dxva2_devices()` (hwcontext_opencl.c).
pub fn opencl_enumerate_dxva2_devices(
    hwdev: &AVHWDeviceContext,
    platform_id: ClPlatformId,
    platform_name: &str,
    nb_devices: &mut u32,
    devices: &mut Option<Vec<ClDeviceId>>,
    context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let device = match context {
        SelectorContext::Dx9Device(d) => d,
        _ => 0,
    };
    let mut media_adapter_type: ClDx9MediaAdapterTypeKhr = CL_ADAPTER_D3D9EX_KHR;
    let handle = match cl.clGetExtensionFunctionAddressForPlatform(
        platform_id,
        "clGetDeviceIDsFromDX9MediaAdapterKHR",
    ) {
        Some(h) => h,
        None => {
            av_log(
                Some(&hwdev.log),
                AV_LOG_ERROR,
                "Failed to get address of clGetDeviceIDsFromDX9MediaAdapterKHR().\n",
            );
            return AVERROR_UNKNOWN;
        }
    };

    let mut cle = cl.clGetDeviceIDsFromDX9MediaAdapterKHR(
        handle,
        platform_id,
        1,
        &mut media_adapter_type,
        Some(&mut [device]),
        CL_PREFERRED_DEVICES_FOR_DX9_MEDIA_ADAPTER_KHR,
        0,
        &mut [],
        Some(nb_devices),
    );
    if cle == CL_DEVICE_NOT_FOUND {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!(
                "No DXVA2-supporting devices found on platform \"{}\".\n",
                platform_name
            ),
        );
        *nb_devices = 0;
        return 0;
    } else if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!(
                "Failed to get number of devices on platform \"{}\": {}.\n",
                platform_name, cle
            ),
        );
        return AVERROR_UNKNOWN;
    }

    let mut devs = vec![0usize; *nb_devices as usize];
    cle = cl.clGetDeviceIDsFromDX9MediaAdapterKHR(
        handle,
        platform_id,
        1,
        &mut media_adapter_type,
        Some(&mut [device]),
        CL_PREFERRED_DEVICES_FOR_DX9_MEDIA_ADAPTER_KHR,
        *nb_devices,
        &mut devs,
        None,
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!(
                "Failed to get list of DXVA2-supporting devices on platform \"{}\": {}.\n",
                platform_name, cle
            ),
        );
        *devices = None; // C: av_freep(devices)
        return AVERROR_UNKNOWN;
    }
    *devices = Some(devs);
    0
}

/// `opencl_filter_d3d11_platform()` (hwcontext_opencl.c).
pub fn opencl_filter_d3d11_platform(
    hwdev: &AVHWDeviceContext,
    platform_id: ClPlatformId,
    platform_name: &str,
    _context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let d3d11_ext = "cl_khr_d3d11_sharing";
    if opencl_check_platform_extension(cl, platform_id, d3d11_ext) != 0 {
        0
    } else {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!("Platform {} does not support the {} extension.\n", platform_name, d3d11_ext),
        );
        1
    }
}

/// `opencl_enumerate_d3d11_devices()` (hwcontext_opencl.c).
pub fn opencl_enumerate_d3d11_devices(
    hwdev: &AVHWDeviceContext,
    platform_id: ClPlatformId,
    platform_name: &str,
    nb_devices: &mut u32,
    devices: &mut Option<Vec<ClDeviceId>>,
    context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let device = match context {
        SelectorContext::D3d11Device(d) => d,
        _ => 0,
    };
    let handle = match cl
        .clGetExtensionFunctionAddressForPlatform(platform_id, "clGetDeviceIDsFromD3D11KHR")
    {
        Some(h) => h,
        None => {
            av_log(
                Some(&hwdev.log),
                AV_LOG_ERROR,
                "Failed to get address of clGetDeviceIDsFromD3D11KHR().\n",
            );
            return AVERROR_UNKNOWN;
        }
    };

    let mut cle = cl.clGetDeviceIDsFromD3D11KHR(
        handle,
        platform_id,
        CL_D3D11_DEVICE_KHR,
        device,
        CL_PREFERRED_DEVICES_FOR_D3D11_KHR,
        0,
        &mut [],
        Some(nb_devices),
    );
    if cle == CL_DEVICE_NOT_FOUND {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!(
                "No D3D11-supporting devices found on platform \"{}\".\n",
                platform_name
            ),
        );
        *nb_devices = 0;
        return 0;
    } else if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!(
                "Failed to get number of devices on platform \"{}\": {}.\n",
                platform_name, cle
            ),
        );
        return AVERROR_UNKNOWN;
    }

    let mut devs = vec![0usize; *nb_devices as usize];
    cle = cl.clGetDeviceIDsFromD3D11KHR(
        handle,
        platform_id,
        CL_D3D11_DEVICE_KHR,
        device,
        CL_PREFERRED_DEVICES_FOR_D3D11_KHR,
        *nb_devices,
        &mut devs,
        None,
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!(
                "Failed to get list of D3D11-supporting devices on platform \"{}\": {}.\n",
                platform_name, cle
            ),
        );
        *devices = None; // C: av_freep(devices)
        return AVERROR_UNKNOWN;
    }
    *devices = Some(devs);
    0
}

/// `opencl_filter_gpu_device()` (hwcontext_opencl.c, `#if HAVE_OPENCL_DXVA2
/// || HAVE_OPENCL_D3D11`).
pub fn opencl_filter_gpu_device(
    hwdev: &AVHWDeviceContext,
    device_id: ClDeviceId,
    device_name: &str,
    _context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let mut bytes = [0u8; std::mem::size_of::<ClDeviceType>()];
    let cle = cl.clGetDeviceInfo(device_id, CL_DEVICE_TYPE, bytes.len(), Some(&mut bytes), None);
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!("Failed to query device type of device \"{}\".\n", device_name),
        );
        return AVERROR_UNKNOWN;
    }
    let device_type = ClDeviceType::from_ne_bytes(bytes);
    if device_type & CL_DEVICE_TYPE_GPU == 0 {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!("Device {} skipped (not GPU).\n", device_name),
        );
        return 1;
    }
    0
}

/// `opencl_filter_drm_arm_platform()` (hwcontext_opencl.c).
pub fn opencl_filter_drm_arm_platform(
    hwdev: &AVHWDeviceContext,
    platform_id: ClPlatformId,
    platform_name: &str,
    _context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let drm_arm_ext = "cl_arm_import_memory";
    if opencl_check_platform_extension(cl, platform_id, drm_arm_ext) != 0 {
        0
    } else {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!("Platform {} does not support the {} extension.\n", platform_name, drm_arm_ext),
        );
        1
    }
}

/// `opencl_filter_drm_arm_device()` (hwcontext_opencl.c).
pub fn opencl_filter_drm_arm_device(
    hwdev: &AVHWDeviceContext,
    device_id: ClDeviceId,
    device_name: &str,
    _context: SelectorContext,
) -> i32 {
    let cl = &hwdev.cl;
    let drm_arm_ext = "cl_arm_import_memory";
    if opencl_check_device_extension(cl, device_id, drm_arm_ext) != 0 {
        0
    } else {
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!("Device {} does not support the {} extension.\n", device_name, drm_arm_ext),
        );
        1
    }
}

// ------------------------------------------------------------ device derive

/// `opencl_device_derive()` (hwcontext_opencl.c).  The DRM/VAAPI arms follow
/// C source order (Beignet first); the Intel-Media VAAPI and DRM-ARM arms are
/// ported as [`opencl_device_derive_intel_media_vaapi`] /
/// [`opencl_device_derive_drm_arm`] (see the module docs).
pub fn opencl_device_derive(
    hwdev: &mut AVHWDeviceContext,
    src_ctx: &AVHWDeviceContext,
    _opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    match src_ctx.device_ctx_type {
        // #if HAVE_OPENCL_DRM_BEIGNET
        AV_HWDEVICE_TYPE_DRM | AV_HWDEVICE_TYPE_VAAPI => {
            // Surface mapping works via DRM PRIME fds with no special
            // initialisation required in advance.  This just finds the
            // Beignet ICD by name.
            let mut selector_opts: Option<AVDictionary> = None;
            let mut err = crate::opt::av_dict_set(&mut selector_opts, Some("platform_vendor"), Some("Intel"), 0);
            if err >= 0 {
                err = crate::opt::av_dict_set(&mut selector_opts, Some("platform_version"), Some("beignet"), 0);
            }
            if err >= 0 {
                let selector = OpenCLDeviceSelector {
                    platform_index: -1,
                    device_index: 0,
                    context: SelectorContext::Opts(selector_opts.clone()),
                    enumerate_platforms: Some(opencl_enumerate_platforms),
                    filter_platform: Some(opencl_filter_platform),
                    enumerate_devices: Some(opencl_enumerate_devices),
                    filter_device: None,
                };
                err = opencl_device_create_internal(hwdev, &selector, None);
            }
            // C: av_dict_free(&selector_opts)
            err
        }
        // #if HAVE_OPENCL_DXVA2
        AV_HWDEVICE_TYPE_DXVA2 => {
            let cl = hwdev.cl.clone();
            let devmgr = match src_ctx.derive_source {
                DeriveSourceDeviceContext::Dxva2 { devmgr } => devmgr,
                _ => 0,
            };
            let mut device_handle: usize = 0;
            let mut hr = cl.d3d9_open_device_handle(devmgr, &mut device_handle);
            if hr < 0 {
                // FAILED(hr)
                av_log(
                    Some(&hwdev.log),
                    AV_LOG_ERROR,
                    &format!("Failed to open device handle for Direct3D9 device: {:#x}.\n", hr as u32),
                );
                return AVERROR_UNKNOWN;
            }
            let mut device: usize = 0;
            let mut locked = false;
            hr = cl.d3d9_lock_device(devmgr, device_handle, &mut device, &mut locked);
            let err;
            if hr >= 0 {
                // SUCCEEDED(hr)
                let mut props = [
                    CL_CONTEXT_PLATFORM,
                    0,
                    CL_CONTEXT_ADAPTER_D3D9EX_KHR,
                    device as i64,
                    0,
                ];
                let selector = OpenCLDeviceSelector {
                    platform_index: -1,
                    device_index: -1,
                    context: SelectorContext::Dx9Device(device),
                    enumerate_platforms: Some(opencl_enumerate_platforms),
                    filter_platform: Some(opencl_filter_dxva2_platform),
                    enumerate_devices: Some(opencl_enumerate_dxva2_devices),
                    filter_device: Some(opencl_filter_gpu_device),
                };
                err = opencl_device_create_internal(hwdev, &selector, Some(&mut props));
                cl.d3d9_unlock_device(devmgr, device_handle, false);
            } else {
                av_log(
                    Some(&hwdev.log),
                    AV_LOG_ERROR,
                    &format!("Failed to lock device handle for Direct3D9 device: {:#x}.\n", hr as u32),
                );
                err = AVERROR_UNKNOWN;
            }
            cl.d3d9_close_device_handle(devmgr, device_handle);
            err
        }
        // #if HAVE_OPENCL_D3D11
        AV_HWDEVICE_TYPE_D3D11VA => {
            let device = match src_ctx.derive_source {
                DeriveSourceDeviceContext::D3d11va { device } => device,
                _ => 0,
            };
            let mut props = [
                CL_CONTEXT_PLATFORM,
                0,
                CL_CONTEXT_D3D11_DEVICE_KHR,
                device as i64,
                0,
            ];
            let selector = OpenCLDeviceSelector {
                platform_index: -1,
                device_index: -1,
                context: SelectorContext::D3d11Device(device),
                enumerate_platforms: Some(opencl_enumerate_platforms),
                filter_platform: Some(opencl_filter_d3d11_platform),
                enumerate_devices: Some(opencl_enumerate_d3d11_devices),
                filter_device: Some(opencl_filter_gpu_device),
            };
            opencl_device_create_internal(hwdev, &selector, Some(&mut props))
        }
        // #if HAVE_OPENCL_VIDEOTOOLBOX
        AV_HWDEVICE_TYPE_VIDEOTOOLBOX => opencl_device_create(hwdev, None, None, 0),
        _ => averror(ENOSYS),
    }
}

/// The `#if HAVE_OPENCL_VAAPI_INTEL_MEDIA` arm of `opencl_device_derive()`
/// (ported separately because C would not compile it together with the
/// Beignet VAAPI arm — see the module docs).
pub fn opencl_device_derive_intel_media_vaapi(
    hwdev: &mut AVHWDeviceContext,
    src_ctx: &AVHWDeviceContext,
    _opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    let display = match src_ctx.derive_source {
        DeriveSourceDeviceContext::Vaapi { display } => display,
        _ => 0,
    };
    // The generic code automatically attempts to derive from all ancestors
    // of the given device, so we can ignore QSV devices here and just
    // consider the inner VAAPI device it was derived from.
    let mut props = [
        CL_CONTEXT_PLATFORM,
        0,
        CL_CONTEXT_VA_API_DISPLAY_INTEL,
        display as i64,
        CL_CONTEXT_INTEROP_USER_SYNC,
        CL_FALSE as i64,
        0,
    ];
    let selector = OpenCLDeviceSelector {
        platform_index: -1,
        device_index: -1,
        context: SelectorContext::VaDisplay(display),
        enumerate_platforms: Some(opencl_enumerate_platforms),
        filter_platform: Some(opencl_filter_intel_media_vaapi_platform),
        enumerate_devices: Some(opencl_enumerate_intel_media_vaapi_devices),
        filter_device: Some(opencl_filter_intel_media_vaapi_device),
    };
    opencl_device_create_internal(hwdev, &selector, Some(&mut props))
}

/// The `#if HAVE_OPENCL_DRM_ARM` arm of `opencl_device_derive()` (ported
/// separately — see the module docs).
pub fn opencl_device_derive_drm_arm(
    hwdev: &mut AVHWDeviceContext,
    _src_ctx: &AVHWDeviceContext,
    _opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    let selector = OpenCLDeviceSelector {
        platform_index: -1,
        device_index: -1,
        context: SelectorContext::Opts(None),
        enumerate_platforms: Some(opencl_enumerate_platforms),
        filter_platform: Some(opencl_filter_drm_arm_platform),
        enumerate_devices: Some(opencl_enumerate_devices),
        filter_device: Some(opencl_filter_drm_arm_device),
    };
    opencl_device_create_internal(hwdev, &selector, None)
}

// ------------------------------------------------------------ plane format

/// `opencl_get_plane_format()` (hwcontext_opencl.c).  Returns the CL image
/// format/desc for one plane of `pixfmt`, or the AVERROR code.
pub fn opencl_get_plane_format(
    pixfmt: i32,
    plane: i32,
    width: i32,
    height: i32,
) -> Result<(ClImageFormat, ClImageDesc), i32> {
    // C: if (plane >= AV_NUM_DATA_POINTERS) return AVERROR(ENOENT);
    if plane >= AV_NUM_DATA_POINTERS as i32 {
        return Err(averror(ENOENT));
    }

    let desc = av_pix_fmt_desc_get(pixfmt).expect("av_pix_fmt_desc_get(pixfmt)");

    // Only normal images are allowed.
    if desc.flags
        & (AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PALETTE)
        != 0
    {
        return Err(averror(EINVAL));
    }

    let wsub = 1i32 << desc.log2_chroma_w;
    let hsub = 1i32 << desc.log2_chroma_h;
    // Subsampled components must be exact.
    if (width & (wsub - 1)) != 0 || (height & (hsub - 1)) != 0 {
        return Err(averror(EINVAL));
    }

    let mut channels = 0i32;
    let mut order = 0i32;
    let mut depth = 0i32;
    let mut step = 0i32;
    let mut alpha = false;
    for c in 0..desc.nb_components {
        let comp = &desc.comp[c as usize];
        if comp.plane != plane {
            continue;
        }
        // The step size must be a power of two.
        if comp.step != 1 && comp.step != 2 && comp.step != 4 && comp.step != 8 {
            return Err(averror(EINVAL));
        }
        // The bits in each component must be packed in the
        // most-significant-bits of the relevant bytes.
        if comp.shift + comp.depth != 8 && comp.shift + comp.depth != 16 && comp.shift + comp.depth != 32 {
            return Err(averror(EINVAL));
        }
        // The depth must not vary between components.
        if depth != 0 && comp.depth != depth {
            return Err(averror(EINVAL));
        }
        // If a single data element crosses multiple bytes then
        // it must match the native endianness.
        // C: HAVE_BIGENDIAN == !(desc->flags & AV_PIX_FMT_FLAG_BE)
        const HAVE_BIGENDIAN: bool = false;
        if comp.depth > 8 && HAVE_BIGENDIAN == ((desc.flags & AV_PIX_FMT_FLAG_BE) == 0) {
            return Err(averror(EINVAL));
        }
        // A single data element must not contain multiple samples
        // from the same component.
        if step != 0 && comp.step != step {
            return Err(averror(EINVAL));
        }

        depth = comp.depth;
        order = order
            .wrapping_mul(10)
            .wrapping_add(comp.offset / ((depth + 7) / 8))
            .wrapping_add(1);
        step = comp.step;
        alpha = (desc.flags & AV_PIX_FMT_FLAG_ALPHA) != 0 && c == desc.nb_components - 1;
        channels += 1;
    }
    if channels == 0 {
        return Err(averror(ENOENT));
    }

    let mut image_format = ClImageFormat::default();
    let mut image_desc = ClImageDesc::default();
    image_desc.image_type = CL_MEM_OBJECT_IMAGE2D;

    if plane == 0 || alpha {
        image_desc.image_width = width as usize;
        image_desc.image_height = height as usize;
        image_desc.image_row_pitch = step.wrapping_mul(width) as usize;
    } else {
        image_desc.image_width = (width / wsub) as usize;
        image_desc.image_height = (height / hsub) as usize;
        image_desc.image_row_pitch = (step.wrapping_mul(width) / wsub) as usize;
    }

    if depth <= 8 {
        image_format.image_channel_data_type = CL_UNORM_INT8;
    } else {
        if depth <= 16 {
            image_format.image_channel_data_type = CL_UNORM_INT16;
        } else if depth == 32 {
            image_format.image_channel_data_type = CL_FLOAT;
        } else {
            return Err(averror(EINVAL));
        }
    }

    // C: CHANNEL_ORDER(order, type) switch; CL_ABGR is defined by the
    // Khronos headers so the #ifdef arm is compiled in.
    image_format.image_channel_order = match order {
        1 => CL_R,
        12 => CL_RG,
        1234 => CL_RGBA,
        2341 => CL_ARGB,
        3214 => CL_BGRA,
        4321 => CL_ABGR,
        _ => return Err(averror(EINVAL)),
    };

    Ok((image_format, image_desc))
}

/// `av_reallocp_array()` over `Option<Vec<i32>>` (the
/// `constraints->valid_sw_formats` growth in `opencl_frames_get_constraints`).
fn av_reallocp_array_i32(ptr: &mut Option<Vec<i32>>, nmemb: usize) -> i32 {
    let mut new_vec: Vec<i32> = Vec::new();
    if new_vec.try_reserve(nmemb).is_err() {
        *ptr = None; // C: av_freep(ptr)
        return averror(ENOMEM);
    }
    if let Some(old) = ptr.take() {
        let n = old.len().min(nmemb);
        new_vec.extend_from_slice(&old[..n]);
    }
    new_vec.resize(nmemb, 0);
    *ptr = Some(new_vec);
    0
}

/// `opencl_frames_get_constraints()` (hwcontext_opencl.c).
pub fn opencl_frames_get_constraints(
    hwdev: &AVHWDeviceContext,
    constraints: &mut AVHWFramesConstraints,
) -> i32 {
    let cl = &hwdev.cl;
    let hwctx = hwdev.opencl_ctx().expect("hwctx").p;
    let mut err: i32;

    let mut bytes = [0u8; std::mem::size_of::<usize>()];
    let cle = cl.clGetDeviceInfo(
        hwctx.device_id,
        CL_DEVICE_IMAGE2D_MAX_WIDTH,
        bytes.len(),
        Some(&mut bytes),
        None,
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!("Failed to query maximum supported image width: {}.\n", cle),
        );
    } else {
        constraints.max_width = usize::from_ne_bytes(bytes) as i32;
    }
    let cle = cl.clGetDeviceInfo(
        hwctx.device_id,
        CL_DEVICE_IMAGE2D_MAX_HEIGHT,
        bytes.len(),
        Some(&mut bytes),
        None,
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!("Failed to query maximum supported image height: {}.\n", cle),
        );
    } else {
        constraints.max_height = usize::from_ne_bytes(bytes) as i32;
    }
    av_log(
        Some(&hwdev.log),
        AV_LOG_DEBUG,
        &format!(
            "Maximum supported image size {}x{}.\n",
            constraints.max_width, constraints.max_height
        ),
    );

    let mut nb_image_formats: u32 = 0;
    let cle = cl.clGetSupportedImageFormats(
        hwctx.context,
        CL_MEM_READ_WRITE,
        CL_MEM_OBJECT_IMAGE2D,
        0,
        None,
        Some(&mut nb_image_formats),
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!("Failed to query supported image formats: {}.\n", cle),
        );
        return averror(ENOSYS);
    }
    if nb_image_formats == 0 {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            "No image support in OpenCL driver (zero supported image formats).\n",
        );
        return averror(ENOSYS);
    }

    let mut image_formats = vec![ClImageFormat::default(); nb_image_formats as usize];
    let cle = cl.clGetSupportedImageFormats(
        hwctx.context,
        CL_MEM_READ_WRITE,
        CL_MEM_OBJECT_IMAGE2D,
        nb_image_formats,
        Some(&mut image_formats),
        None,
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwdev.log),
            AV_LOG_ERROR,
            &format!("Failed to query supported image formats: {}.\n", cle),
        );
        return averror(ENOSYS);
    }

    let mut pix_fmts_found = 0i32;
    for pix_fmt in 0..AV_PIX_FMT_NB {
        let mut plane = 0i32;
        let plane_err: i32;
        loop {
            match opencl_get_plane_format(pix_fmt, plane, 0, 0) {
                Ok((image_format, _image_desc)) => {
                    let mut i = 0usize;
                    while i < nb_image_formats as usize {
                        if image_formats[i].image_channel_order == image_format.image_channel_order
                            && image_formats[i].image_channel_data_type
                                == image_format.image_channel_data_type
                        {
                            break;
                        }
                        i += 1;
                    }
                    if i == nb_image_formats as usize {
                        plane_err = averror(EINVAL);
                        break;
                    }
                    plane += 1;
                }
                Err(e) => {
                    plane_err = e;
                    break;
                }
            }
        }
        if plane_err != averror(ENOENT) {
            continue;
        }

        let name = crate::pixfmt::av_pix_fmt_name(pix_fmt).unwrap_or("(null)");
        av_log(
            Some(&hwdev.log),
            AV_LOG_DEBUG,
            &format!("Format {} supported.\n", name),
        );

        err = av_reallocp_array_i32(&mut constraints.valid_sw_formats, (pix_fmts_found + 2) as usize);
        if err < 0 {
            return err;
        }
        let v = constraints.valid_sw_formats.as_mut().expect("valid_sw_formats");
        v[pix_fmts_found as usize] = pix_fmt;
        v[pix_fmts_found as usize + 1] = AV_PIX_FMT_NONE;
        pix_fmts_found += 1;
    }

    constraints.valid_hw_formats = Some(vec![AV_PIX_FMT_OPENCL, AV_PIX_FMT_NONE]);
    0
}

// ------------------------------------------------------------ frame pool

/// Pool opaque (C: the `AVHWFramesContext *` passed to
/// `av_buffer_pool_init2`).  The port keeps the fields the allocator and the
/// per-buffer free callback need.
struct OpenCLPoolOpaque {
    cl: Arc<dyn Opencl>,
    log: OptObject,
    context: ClContext,
    sw_format: i32,
    width: i32,
    height: i32,
}

/// Per-buffer opaque (C: the buffer data is the `AVOpenCLFrameDescriptor`
/// bytes and the opaque is the frames context; the port keeps the driver and
/// log context here — the descriptor itself is serialized into the buffer
/// data, exactly like C, because the crate's pool wraps the buffer opaque in
/// its own `PoolRelease`).
struct OpenCLPoolBuffer {
    cl: Arc<dyn Opencl>,
    log: OptObject,
}

/// Serialize an `AVOpenCLFrameDescriptor` to the C struct bytes
/// (`int nb_planes` + 4 bytes padding + `cl_mem planes[8]` = 72 bytes on
/// 64-bit hosts, matching `sizeof(AVOpenCLFrameDescriptor)`).
fn serialize_opencl_frame_descriptor(desc: &AVOpenCLFrameDescriptor) -> Vec<u8> {
    let mut v = Vec::with_capacity(72);
    v.extend_from_slice(&desc.nb_planes.to_ne_bytes());
    v.extend_from_slice(&[0u8; 4]);
    for p in 0..AV_NUM_DATA_POINTERS {
        v.extend_from_slice(&desc.planes[p].to_ne_bytes());
    }
    v
}

/// Parse the C struct bytes back (`serialize_opencl_frame_descriptor`).
fn parse_opencl_frame_descriptor(data: &[u8]) -> Option<AVOpenCLFrameDescriptor> {
    if data.len() < 72 {
        return None;
    }
    let nb_planes = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
    if !(0..=AV_NUM_DATA_POINTERS as i32).contains(&nb_planes) {
        return None;
    }
    let mut planes = [0usize; AV_NUM_DATA_POINTERS];
    for p in 0..AV_NUM_DATA_POINTERS {
        let off = 8 + p * 8;
        planes[p] = usize::from_ne_bytes(data[off..off + 8].try_into().ok()?);
    }
    Some(AVOpenCLFrameDescriptor { nb_planes, planes })
}

/// `opencl_pool_free()` (hwcontext_opencl.c, the pool buffer's free callback).
pub fn opencl_pool_free(opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    let Some(opaque) = opaque else { return };
    let Some(buf) = opaque.downcast_mut::<OpenCLPoolBuffer>() else {
        return;
    };
    // C: desc = (AVOpenCLFrameDescriptor*)data
    let Some(desc) = parse_opencl_frame_descriptor(&data) else {
        return;
    };
    for p in 0..desc.nb_planes as usize {
        let cle = buf.cl.clReleaseMemObject(desc.planes[p]);
        if cle != CL_SUCCESS {
            av_log(
                Some(&buf.log),
                AV_LOG_ERROR,
                &format!("Failed to release plane {}: {}.\n", p, cle),
            );
        }
    }
    // C: av_free(desc)
}

/// `opencl_pool_alloc()` (hwcontext_opencl.c, the pool allocator).
pub fn opencl_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    _size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let pool = opaque.downcast_mut::<OpenCLPoolOpaque>()?;
    let cl = pool.cl.clone();
    let context = pool.context;
    let log = pool.log.clone();
    let mut desc = AVOpenCLFrameDescriptor::new();
    let mut p = 0usize;
    loop {
        let (image_format, mut image_desc) = match opencl_get_plane_format(
            pool.sw_format,
            p as i32,
            pool.width,
            pool.height,
        ) {
            Ok(v) => v,
            Err(e) => {
                if e == averror(ENOENT) {
                    break;
                }
                // C: goto fail
                for q in 0..p {
                    cl.clReleaseMemObject(desc.planes[q]);
                }
                return None;
            }
        };

        // For generic image objects, the pitch is determined by the
        // implementation.
        image_desc.image_row_pitch = 0;

        let mut cle: ClInt = 0;
        let image = cl.clCreateImage(
            context,
            CL_MEM_READ_WRITE,
            &image_format,
            &image_desc,
            None,
            Some(&mut cle),
        );
        if image == 0 {
            av_log(
                Some(&log),
                AV_LOG_ERROR,
                &format!("Failed to create image for plane {}: {}.\n", p, cle),
            );
            // C: goto fail
            for q in 0..p {
                cl.clReleaseMemObject(desc.planes[q]);
            }
            return None;
        }

        desc.planes[p] = image;
        p += 1;
    }

    desc.nb_planes = p as i32;

    // C: av_buffer_create((uint8_t*)desc, sizeof(*desc), &opencl_pool_free,
    // hwfc, 0) — the buffer data IS the descriptor bytes.
    let data = serialize_opencl_frame_descriptor(&desc);
    let buf = OpenCLPoolBuffer { cl, log };
    av_buffer_create(data, Some(opencl_pool_free), Some(Box::new(buf)), 0)
}

/// `opencl_frames_init_command_queue()` (hwcontext_opencl.c).
pub fn opencl_frames_init_command_queue(hwfc: &mut AVHWFramesContext) -> i32 {
    let cl = hwfc.device_ctx.cl.clone();
    let hwctx_queue = hwfc.opencl_ctx().expect("hwctx").p.command_queue;
    let devpriv_queue = hwfc.device_ctx.opencl_ctx().expect("hwctx").command_queue;
    let queue = if hwctx_queue != 0 {
        hwctx_queue
    } else {
        devpriv_queue
    };
    hwfc.opencl_ctx_mut().expect("hwctx").command_queue = queue;
    let cle = cl.clRetainCommandQueue(queue);
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwfc.log),
            AV_LOG_ERROR,
            &format!("Failed to retain frame command queue: {}.\n", cle),
        );
        return averror(EIO);
    }
    0
}

/// `opencl_frames_init()` (hwcontext_opencl.c).
pub fn opencl_frames_init(hwfc: &mut AVHWFramesContext) -> i32 {
    if hwfc.pool.is_none() {
        let dev = hwfc.device_ctx.opencl_ctx().expect("hwctx");
        let opaque = OpenCLPoolOpaque {
            cl: hwfc.device_ctx.cl.clone(),
            log: hwfc.log.clone(),
            context: dev.p.context,
            sw_format: hwfc.sw_format,
            width: hwfc.width,
            height: hwfc.height,
        };
        hwfc.pool_internal = av_buffer_pool_init2(
            std::mem::size_of::<ClMem>(),
            Some(Box::new(opaque)),
            opencl_pool_alloc,
            None,
        );
        if hwfc.pool_internal.is_none() {
            return averror(ENOMEM);
        }
    }
    opencl_frames_init_command_queue(hwfc)
}

/// `opencl_frames_uninit()` (hwcontext_opencl.c).
pub fn opencl_frames_uninit(hwfc: &mut AVHWFramesContext) {
    let cl = hwfc.device_ctx.cl.clone();

    // C: #if HAVE_OPENCL_DXVA2 || HAVE_OPENCL_D3D11
    let nb_mapped_frames = hwfc.opencl_ctx().expect("hwctx").nb_mapped_frames;
    let mapped_frames = hwfc.opencl_ctx_mut().expect("hwctx").mapped_frames.take();
    if let Some(mapped) = mapped_frames {
        for i in 0..nb_mapped_frames as usize {
            let desc = &mapped[i];
            for p in 0..desc.nb_planes as usize {
                let cle = cl.clReleaseMemObject(desc.planes[p]);
                if cle != CL_SUCCESS {
                    av_log(
                        Some(&hwfc.log),
                        AV_LOG_ERROR,
                        &format!(
                            "Failed to release mapped frame object (frame {} plane {}): {}.\n",
                            i, p, cle
                        ),
                    );
                }
            }
        }
        // C: av_freep(&priv->mapped_frames) — nb_mapped_frames is not reset.
    }

    let queue = hwfc.opencl_ctx().expect("hwctx").command_queue;
    if queue != 0 {
        let cle = cl.clReleaseCommandQueue(queue);
        if cle != CL_SUCCESS {
            av_log(
                Some(&hwfc.log),
                AV_LOG_ERROR,
                &format!("Failed to release frame command queue: {}.\n", cle),
            );
        }
        hwfc.opencl_ctx_mut().expect("hwctx").command_queue = 0;
    }
}

/// `opencl_get_buffer()` (hwcontext_opencl.c).
pub fn opencl_get_buffer(hwfc: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    let Some(pool) = &hwfc.pool else {
        // C dereferences hwfc->pool unconditionally; the port returns ENOMEM.
        return averror(ENOMEM);
    };
    let Some(buf) = av_buffer_pool_get(pool) else {
        return averror(ENOMEM);
    };
    // C: desc = (AVOpenCLFrameDescriptor*)frame->buf[0]->data
    let Some(desc) = parse_opencl_frame_descriptor(buf.data()) else {
        return averror(ENOMEM);
    };

    for p in 0..desc.nb_planes as usize {
        frame.data_offset[p] = desc.planes[p];
    }

    frame.format = AV_PIX_FMT_OPENCL;
    frame.width = hwfc.width;
    frame.height = hwfc.height;

    // C: frame->buf[0] = av_buffer_pool_get(hwfc->pool) and the descriptor
    // lives at buf[0]->data.  The port keeps the pool buffer alive in
    // frame.opaque and mirrors it into buf[0] (see the module docs).
    frame.buf[0] = Some(crate::frame::AVBuffer::from_bytes(buf.data()));
    frame.opaque.0 = Some(Arc::new(buf));
    0
}

// ------------------------------------------------------------ transfers

/// `opencl_transfer_get_formats()` (hwcontext_opencl.c).
pub fn opencl_transfer_get_formats(
    hwfc: &mut AVHWFramesContext,
    _dir: i32,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    let fmts = vec![hwfc.sw_format, AV_PIX_FMT_NONE];
    *formats = Some(fmts);
    0
}

/// `opencl_wait_events()` (hwcontext_opencl.c).
pub fn opencl_wait_events(hwfc: &AVHWFramesContext, events: &[ClEvent], nb_events: i32) -> i32 {
    let cl = &hwfc.device_ctx.cl;
    let cle = cl.clWaitForEvents(nb_events as u32, events);
    if cle != CL_SUCCESS {
        av_log(
            Some(&hwfc.log),
            AV_LOG_ERROR,
            &format!("Failed to wait for event completion: {}.\n", cle),
        );
        return averror(EIO);
    }
    for i in 0..nb_events as usize {
        let cle = cl.clReleaseEvent(events[i]);
        if cle != CL_SUCCESS {
            av_log(
                Some(&hwfc.log),
                AV_LOG_ERROR,
                &format!("Failed to release event: {}.\n", cle),
            );
        }
    }
    0
}

/// `opencl_transfer_data_from()` (hwcontext_opencl.c).
pub fn opencl_transfer_data_from(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    let cl = hwfc.device_ctx.cl.clone();
    let queue = hwfc.opencl_ctx().expect("hwctx").command_queue;
    let mut events = [0usize; AV_NUM_DATA_POINTERS];

    if dst.format != hwfc.sw_format {
        return averror(EINVAL);
    }

    let mut p = 0usize;
    let err = 'transfer: {
        loop {
            let ( _image_format, image_desc) = match opencl_get_plane_format(
                hwfc.sw_format,
                p as i32,
                src.width,
                src.height,
            ) {
                Ok(v) => v,
                Err(e) => {
                    break 'transfer if e == averror(ENOENT) { 0 } else { e };
                }
            };

            if dst.data_offset[p] == 0 {
                av_log(
                    Some(&hwfc.log),
                    AV_LOG_ERROR,
                    &format!("Plane {} missing on destination frame for transfer.\n", p),
                );
                break 'transfer averror(EINVAL);
            }

            let mut region = [0usize; 3];
            region[0] = image_desc.image_width;
            region[1] = image_desc.image_height;
            region[2] = 1;
            let origin = [0usize; 3];

            let mut event: ClEvent = 0;
            let cle = cl.clEnqueueReadImage(
                queue,
                src.data_offset[p],
                CL_FALSE,
                &origin,
                &region,
                dst.linesize[p] as usize,
                0,
                dst.data_offset[p],
                0,
                None,
                Some(&mut event),
            );
            if cle != CL_SUCCESS {
                av_log(
                    Some(&hwfc.log),
                    AV_LOG_ERROR,
                    &format!("Failed to enqueue read of OpenCL image plane {}: {}.\n", p, cle),
                );
                break 'transfer averror(EIO);
            }
            events[p] = event;
            p += 1;
        }
    };

    opencl_wait_events(hwfc, &events[..p.min(AV_NUM_DATA_POINTERS)], p as i32);
    err
}

/// `opencl_transfer_data_to()` (hwcontext_opencl.c).
pub fn opencl_transfer_data_to(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    let cl = hwfc.device_ctx.cl.clone();
    let queue = hwfc.opencl_ctx().expect("hwctx").command_queue;
    let mut events = [0usize; AV_NUM_DATA_POINTERS];

    if src.format != hwfc.sw_format {
        return averror(EINVAL);
    }

    let mut p = 0usize;
    let err = 'transfer: {
        loop {
            let ( _image_format, image_desc) = match opencl_get_plane_format(
                hwfc.sw_format,
                p as i32,
                src.width,
                src.height,
            ) {
                Ok(v) => v,
                Err(e) => {
                    break 'transfer if e == averror(ENOENT) { 0 } else { e };
                }
            };

            if src.data_offset[p] == 0 {
                av_log(
                    Some(&hwfc.log),
                    AV_LOG_ERROR,
                    &format!("Plane {} missing on source frame for transfer.\n", p),
                );
                break 'transfer averror(EINVAL);
            }

            let mut region = [0usize; 3];
            region[0] = image_desc.image_width;
            region[1] = image_desc.image_height;
            region[2] = 1;
            let origin = [0usize; 3];

            let mut event: ClEvent = 0;
            let cle = cl.clEnqueueWriteImage(
                queue,
                dst.data_offset[p],
                CL_FALSE,
                &origin,
                &region,
                src.linesize[p] as usize,
                0,
                src.data_offset[p],
                0,
                None,
                Some(&mut event),
            );
            if cle != CL_SUCCESS {
                av_log(
                    Some(&hwfc.log),
                    AV_LOG_ERROR,
                    &format!("Failed to enqueue write of OpenCL image plane {}: {}.\n", p, cle),
                );
                break 'transfer averror(EIO);
            }
            events[p] = event;
            p += 1;
        }
    };

    opencl_wait_events(hwfc, &events[..p.min(AV_NUM_DATA_POINTERS)], p as i32);
    err
}

// ------------------------------------------------------------ mapping

/// `opencl_mem_flags_for_mapping()` (hwcontext_opencl.c, `static inline`).
pub fn opencl_mem_flags_for_mapping(map_flags: i32) -> ClMemFlags {
    if map_flags & AV_HWFRAME_MAP_READ != 0 && map_flags & AV_HWFRAME_MAP_WRITE != 0 {
        CL_MEM_READ_WRITE
    } else if map_flags & AV_HWFRAME_MAP_READ != 0 {
        CL_MEM_READ_ONLY
    } else if map_flags & AV_HWFRAME_MAP_WRITE != 0 {
        CL_MEM_WRITE_ONLY
    } else {
        0
    }
}

/// `opencl_unmap_frame()` (hwcontext_opencl.c).
pub fn opencl_unmap_frame(hwfc: &mut AVHWFramesContext, hwmap: &HWMapDescriptor) {
    let cl = hwfc.device_ctx.cl.clone();
    let queue = hwfc.opencl_ctx().expect("hwctx").command_queue;
    let map = hwmap
        .priv_
        .as_ref()
        .expect("hwmap->priv")
        .downcast_ref::<OpenCLMapping>()
        .expect("OpenCLMapping");
    let mut events = [0usize; AV_NUM_DATA_POINTERS];
    let mut e = 0usize;
    for p in 0..map.address.len() {
        if map.address[p] == 0 {
            break;
        }
        let mut event: ClEvent = 0;
        let cle = cl.clEnqueueUnmapMemObject(
            queue,
            hwmap.source.data_offset[p],
            map.address[p],
            0,
            None,
            Some(&mut event),
        );
        if cle != CL_SUCCESS {
            av_log(
                Some(&hwfc.log),
                AV_LOG_ERROR,
                &format!("Failed to unmap OpenCL image plane {}: {}.\n", p, cle),
            );
        }
        events[e] = event;
        e += 1;
    }
    opencl_wait_events(hwfc, &events[..e], e as i32);
    // C: av_free(map)
}

/// `opencl_map_frame()` (hwcontext_opencl.c).
pub fn opencl_map_frame(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    let cl = hwfc.device_ctx.cl.clone();
    let queue = hwfc.opencl_ctx().expect("hwctx").command_queue;
    let map_flags: ClMapFlags = if flags & AV_HWFRAME_MAP_OVERWRITE != 0
        && flags & AV_HWFRAME_MAP_READ == 0
    {
        // This is mutually exclusive with the read/write flags, so
        // there is no way to map with read here.
        CL_MAP_WRITE_INVALIDATE_REGION
    } else {
        let mut m: ClMapFlags = 0;
        if flags & AV_HWFRAME_MAP_READ != 0 {
            m |= CL_MAP_READ;
        }
        if flags & AV_HWFRAME_MAP_WRITE != 0 {
            m |= CL_MAP_WRITE;
        }
        m
    };

    let mut map = OpenCLMapping::default();
    let mut events = [0usize; AV_NUM_DATA_POINTERS];

    let err = 'map: {
        let mut p = 0usize;
        loop {
            let ( _image_format, image_desc) = match opencl_get_plane_format(
                hwfc.sw_format,
                p as i32,
                src.width,
                src.height,
            ) {
                Ok(v) => v,
                Err(e) => {
                    if e == averror(ENOENT) {
                        break;
                    }
                    break 'map e;
                }
            };

            let mut region = [0usize; 3];
            region[0] = image_desc.image_width;
            region[1] = image_desc.image_height;
            region[2] = 1;
            let origin = [0usize; 3];

            let mut row_pitch: usize = 0;
            let mut slice_pitch: usize = 0;
            let mut event: ClEvent = 0;
            let mut cle: ClInt = 0;
            let address = cl.clEnqueueMapImage(
                queue,
                src.data_offset[p],
                CL_FALSE,
                map_flags,
                &origin,
                &region,
                &mut row_pitch,
                &mut slice_pitch,
                0,
                None,
                Some(&mut event),
                &mut cle,
            );
            let Some(address) = address else {
                av_log(
                    Some(&hwfc.log),
                    AV_LOG_ERROR,
                    &format!("Failed to map OpenCL image plane {}: {}.\n", p, cle),
                );
                break 'map averror(EIO);
            };

            map.address[p] = address;
            dst.data_offset[p] = address;
            dst.linesize[p] = row_pitch as i32;
            events[p] = event;

            av_log(
                Some(&hwfc.log),
                AV_LOG_DEBUG,
                &format!(
                    "Map plane {} ({} -> {}).\n",
                    p, src.data_offset[p], dst.data_offset[p]
                ),
            );
            p += 1;
        }

        let err = opencl_wait_events(hwfc, &events[..p.min(AV_NUM_DATA_POINTERS)], p as i32);
        if err < 0 {
            break 'map err;
        }

        // C: ff_hwframe_map_create(src->hw_frames_ctx, dst, src, &opencl_unmap_frame, map)
        let map_for_buffer = map.clone();
        match ff_hwframe_map_create(hwfc, dst, src, opencl_unmap_frame, Some(Box::new(map_for_buffer))) {
            Ok(()) => {}
            Err(err) => {
                // C runs the unmap cleanup here; the port drops `map` inside
                // ff_hwframe_map_create on this (OOM-only) path — see its docs.
                return err;
            }
        }

        dst.width = src.width;
        dst.height = src.height;
        0
    };

    if err != 0 {
        // C: fail: unmap every plane that was mapped, then wait.
        let mut p = 0usize;
        while p < AV_NUM_DATA_POINTERS && map.address[p] != 0 {
            let mut event: ClEvent = 0;
            cl.clEnqueueUnmapMemObject(
                queue,
                src.data_offset[p],
                map.address[p],
                0,
                None,
                Some(&mut event),
            );
            events[p] = event;
            p += 1;
        }
        if p > 0 {
            opencl_wait_events(hwfc, &events[..p], p as i32);
        }
        // C: av_freep(&map)
    }
    err
}

// ------------------------------------------------------------ DRM (Beignet)

/// Stand-in for `AVDRMObjectDescriptor` (hwcontext_drm.h, not ported).
#[derive(Clone, Debug, Default)]
pub struct AVDRMObjectDescriptor {
    /// C `int fd`.
    pub fd: i32,
    /// C `size_t size`.
    pub size: usize,
    /// C `uint64_t format_modifier`.
    pub format_modifier: u64,
    /// C `void *obj_ptr`.
    pub obj_ptr: usize,
}

/// Stand-in for `AVDRMPlaneDescriptor` (hwcontext_drm.h, not ported).
#[derive(Clone, Debug, Default)]
pub struct AVDRMPlaneDescriptor {
    /// C `uint32_t object_index`.
    pub object_index: i32,
    /// C `size_t offset`.
    pub offset: usize,
    /// C `size_t pitch`.
    pub pitch: usize,
}

/// Stand-in for `AVDRMLayerDescriptor` (hwcontext_drm.h, not ported).
#[derive(Clone, Debug, Default)]
pub struct AVDRMLayerDescriptor {
    /// C `uint32_t nb_planes`.
    pub nb_planes: i32,
    /// C `AVDRMPlaneDescriptor planes[AV_DRM_MAX_PLANES]`.
    pub planes: Vec<AVDRMPlaneDescriptor>,
}

/// Stand-in for `AVDRMFrameDescriptor` (hwcontext_drm.h, not ported).  C
/// reads it from `src->data[0]`; the port reads it from `src.opaque`.
#[derive(Clone, Debug, Default)]
pub struct AVDRMFrameDescriptor {
    /// C `uint32_t nb_objects`.
    pub nb_objects: i32,
    /// C `AVDRMObjectDescriptor objects[AV_DRM_MAX_OBJECTS]`.
    pub objects: Vec<AVDRMObjectDescriptor>,
    /// C `uint32_t nb_layers`.
    pub nb_layers: i32,
    /// C `AVDRMLayerDescriptor layers[AV_DRM_MAX_LAYERS]`.
    pub layers: Vec<AVDRMLayerDescriptor>,
}

/// `DRMBeignetToOpenCLMapping` (hwcontext_opencl.c).
#[derive(Clone, Debug, Default)]
pub struct DRMBeignetToOpenCLMapping {
    /// C `AVOpenCLFrameDescriptor frame` (the drm_frame/drm_desc fields are
    /// unused by the port — see the C source).
    pub frame: AVOpenCLFrameDescriptor,
}

/// Port extension: the interop source frame state.  C reads the source
/// frames context from `src->hw_frames_ctx->data` and the DRM frame
/// descriptor from `src->data[0]`; the port keeps both in `src.opaque`.
#[derive(Clone, Debug)]
pub struct InteropSourceFrame {
    /// C `src->hw_frames_ctx->data` (the source AVHWFramesContext).
    pub hw_frames_ctx: AVHWFramesContext,
    /// C `src->data[0]` (the AVDRMFrameDescriptor), DRM paths only.
    pub drm_desc: Option<AVDRMFrameDescriptor>,
}

/// The [`InteropSourceFrame`] stored in `frame.opaque`.
fn interop_source(frame: &AVFrame) -> Option<&InteropSourceFrame> {
    frame.opaque.0.as_ref()?.downcast_ref::<InteropSourceFrame>()
}

/// `opencl_unmap_from_drm_beignet()` (hwcontext_opencl.c).
pub fn opencl_unmap_from_drm_beignet(dst_fc: &mut AVHWFramesContext, hwmap: &HWMapDescriptor) {
    let cl = dst_fc.device_ctx.cl.clone();
    let mapping = hwmap
        .priv_
        .as_ref()
        .expect("hwmap->priv")
        .downcast_ref::<DRMBeignetToOpenCLMapping>()
        .expect("DRMBeignetToOpenCLMapping");
    for i in 0..mapping.frame.nb_planes as usize {
        let cle = cl.clReleaseMemObject(mapping.frame.planes[i]);
        if cle != CL_SUCCESS {
            av_log(
                Some(&dst_fc.log),
                AV_LOG_ERROR,
                &format!("Failed to release CL image of plane {} of DRM frame: {}.\n", i, cle),
            );
        }
    }
    // C: av_free(mapping)
}

/// `opencl_map_from_drm_beignet()` (hwcontext_opencl.c).
pub fn opencl_map_from_drm_beignet(
    dst_fc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    _flags: i32,
) -> i32 {
    let cl = dst_fc.device_ctx.cl.clone();
    let hwctx = dst_fc.device_ctx.opencl_ctx().expect("hwctx").p;
    let create_fd = dst_fc
        .device_ctx
        .opencl_ctx()
        .expect("hwctx")
        .clCreateImageFromFdINTEL
        .expect("clCreateImageFromFdINTEL");
    let desc = interop_source(src)
        .expect("src->data[0] (AVDRMFrameDescriptor)")
        .drm_desc
        .as_ref()
        .expect("AVDRMFrameDescriptor");

    let mut mapping = DRMBeignetToOpenCLMapping::default();
    let mut p = 0i32;
    let err = 'beignet: {
        for i in 0..desc.nb_layers as usize {
            let layer = &desc.layers[i];
            for j in 0..layer.nb_planes as usize {
                let plane = &layer.planes[j];
                let object = &desc.objects[plane.object_index as usize];

                let mut image_info = ClImportImageInfoIntel {
                    fd: object.fd,
                    size: object.size as i32,
                    type_: CL_MEM_OBJECT_IMAGE2D,
                    fmt: ClImageFormat::default(),
                    offset: plane.offset as u32,
                    width: 0,
                    height: 0,
                    row_pitch: plane.pitch as u32,
                };

                let (image_format, image_desc) = match opencl_get_plane_format(
                    dst_fc.sw_format,
                    p,
                    src.width,
                    src.height,
                ) {
                    Ok(v) => v,
                    Err(err) => {
                        av_log(
                            Some(&dst_fc.log),
                            AV_LOG_ERROR,
                            &format!(
                                "DRM frame layer {} plane {} is not representable in OpenCL: {}.\n",
                                i, j, err
                            ),
                        );
                        break 'beignet err;
                    }
                };
                image_info.fmt = image_format;
                image_info.width = image_desc.image_width as u32;
                image_info.height = image_desc.image_height as u32;

                let mut cle: ClInt = 0;
                let image = cl.clCreateImageFromFdINTEL(
                    create_fd,
                    hwctx.context,
                    &image_info,
                    &mut cle,
                );
                mapping.frame.planes[p as usize] = image;
                if image == 0 {
                    av_log(
                        Some(&dst_fc.log),
                        AV_LOG_ERROR,
                        &format!(
                            "Failed to create CL image from layer {} plane {} of DRM frame: {}.\n",
                            i, j, cle
                        ),
                    );
                    break 'beignet averror(EIO);
                }

                dst.data_offset[p as usize] = image;
                mapping.frame.nb_planes = p + 1;
                p += 1;
            }
        }

        let mapping_for_buffer = mapping.clone();
        match ff_hwframe_map_create(
            dst_fc,
            dst,
            src,
            opencl_unmap_from_drm_beignet,
            Some(Box::new(mapping_for_buffer)),
        ) {
            Ok(()) => {}
            Err(err) => return err,
        }
        dst.width = src.width;
        dst.height = src.height;
        0
    };

    if err != 0 {
        for p in 0..mapping.frame.nb_planes as usize {
            if mapping.frame.planes[p] != 0 {
                cl.clReleaseMemObject(mapping.frame.planes[p]);
            }
        }
        // C: av_free(mapping); memset(dst->data, 0, sizeof(dst->data));
        dst.data_offset = [0; AV_NUM_DATA_POINTERS];
    }
    err
}

/// Stand-in for `av_hwframe_map()` (hwcontext.c, not ported): the generic
/// hwframe mapping layer is unavailable, so the VAAPI->DRM_PRIME step of
/// `opencl_map_from_vaapi()` returns ENOSYS.
fn av_hwframe_map(_dst: &mut AVFrame, _src: &AVFrame, _flags: i32) -> i32 {
    averror(ENOSYS)
}

/// `opencl_map_from_vaapi()` (hwcontext_opencl.c, `#if HAVE_OPENCL_VAAPI_BEIGNET`).
pub fn opencl_map_from_vaapi(
    dst_fc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    let mut tmp = av_frame_alloc();
    tmp.format = AV_PIX_FMT_DRM_PRIME;

    let err = av_hwframe_map(&mut tmp, src, flags);
    if err < 0 {
        // C: goto fail; av_frame_free(&tmp)
        return err;
    }

    let err = opencl_map_from_drm_beignet(dst_fc, &mut tmp, src, flags);
    if err < 0 {
        return err;
    }

    // C: ff_hwframe_map_replace(dst, src) — the descriptor lives in
    // tmp.buf[0]; the port's stand-in takes it directly.
    let mut hwmap = HWMapDescriptor {
        source: tmp.clone(),
        hw_frames_ctx: None,
        unmap: None,
        priv_: None,
    };
    ff_hwframe_map_replace(dst, src, &mut hwmap)
}

// ------------------------------------------------------------ QSV / VAAPI (Intel Media)

/// `opencl_unmap_from_qsv()` (hwcontext_opencl.c).
pub fn opencl_unmap_from_qsv(dst_fc: &mut AVHWFramesContext, hwmap: &HWMapDescriptor) {
    let cl = dst_fc.device_ctx.cl.clone();
    let desc = hwmap
        .priv_
        .as_ref()
        .expect("hwmap->priv")
        .downcast_ref::<AVOpenCLFrameDescriptor>()
        .expect("AVOpenCLFrameDescriptor");
    let device_priv = dst_fc.device_ctx.opencl_ctx().expect("hwctx");
    let frames_priv = dst_fc.opencl_ctx().expect("hwctx");
    let mut event: ClEvent = 0;

    av_log(Some(&dst_fc.log), AV_LOG_DEBUG, "Unmap QSV/VAAPI surface from OpenCL.\n");

    let cle = cl.clEnqueueReleaseVA_APIMediaSurfacesINTEL(
        device_priv.clEnqueueReleaseVA_APIMediaSurfacesINTEL.expect("clEnqueueReleaseVA_APIMediaSurfacesINTEL"),
        frames_priv.command_queue,
        desc.nb_planes as u32,
        &desc.planes[..desc.nb_planes as usize],
        0,
        None,
        Some(&mut event),
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            &format!("Failed to release surface handles: {}.\n", cle),
        );
    }

    opencl_wait_events(dst_fc, &[event], 1);

    for p in 0..desc.nb_planes as usize {
        let cle = cl.clReleaseMemObject(desc.planes[p]);
        if cle != CL_SUCCESS {
            av_log(
                Some(&dst_fc.log),
                AV_LOG_ERROR,
                &format!("Failed to release CL image of plane {} of QSV/VAAPI surface: {}\n", p, cle),
            );
        }
    }
    // C: av_free(desc)
}

/// `opencl_map_from_qsv()` (hwcontext_opencl.c).
pub fn opencl_map_from_qsv(
    dst_fc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    let cl = dst_fc.device_ctx.cl.clone();
    let src_fc = &interop_source(src)
        .expect("src->hw_frames_ctx->data")
        .hw_frames_ctx;
    let (create_surface, acquire) = {
        let d = dst_fc.device_ctx.opencl_ctx().expect("hwctx");
        (
            d.clCreateFromVA_APIMediaSurfaceINTEL.expect("clCreateFromVA_APIMediaSurfaceINTEL"),
            d.clEnqueueAcquireVA_APIMediaSurfacesINTEL.expect("clEnqueueAcquireVA_APIMediaSurfacesINTEL"),
        )
    };
    let dst_dev = dst_fc.device_ctx.opencl_ctx().expect("hwctx").p;
    let queue = dst_fc.opencl_ctx().expect("hwctx").command_queue;
    let va_surface: VASurfaceID;

    // CONFIG_LIBMFX
    if src.format == AV_PIX_FMT_QSV {
        let mut base_handle: usize = 0;
        let err = cl.ff_qsv_get_surface_base_handle(
            src.data_offset[3],
            AV_HWDEVICE_TYPE_VAAPI,
            &mut base_handle,
        );
        if err < 0 {
            return err;
        }
        // C: va_surface = *(VASurfaceID *)base_handle — the port's driver
        // returns the surface id value directly (see the trait docs).
        va_surface = base_handle as VASurfaceID;
    } else if src.format == AV_PIX_FMT_VAAPI {
        va_surface = src.data_offset[3] as VASurfaceID; // C: (VASurfaceID)(uintptr_t)src->data[3]
    } else {
        return averror(ENOSYS);
    }

    let cl_flags = opencl_mem_flags_for_mapping(flags);
    if cl_flags == 0 {
        return averror(EINVAL);
    }

    av_log(
        Some(&src_fc.log),
        AV_LOG_DEBUG,
        &format!("Map QSV/VAAPI surface {:#x} to OpenCL.\n", va_surface),
    );

    let mut desc = AVOpenCLFrameDescriptor::new();
    // The cl_intel_va_api_media_sharing extension only supports NV12
    // surfaces, so for now there are always exactly two planes.
    desc.nb_planes = 2;

    let err = 'qsv: {
        for p in 0..desc.nb_planes as usize {
            let mut cle: ClInt = 0;
            desc.planes[p] = cl.clCreateFromVA_APIMediaSurfaceINTEL(
                create_surface,
                dst_dev.context,
                cl_flags,
                va_surface,
                p as u32,
                &mut cle,
            );
            if desc.planes[p] == 0 {
                av_log(
                    Some(&dst_fc.log),
                    AV_LOG_ERROR,
                    &format!(
                        "Failed to create CL image from plane {} of QSV/VAAPI surface {:#x}: {}.\n",
                        p, va_surface, cle
                    ),
                );
                break 'qsv averror(EIO);
            }
            dst.data_offset[p] = desc.planes[p];
        }

        let mut event: ClEvent = 0;
        let cle = cl.clEnqueueAcquireVA_APIMediaSurfacesINTEL(
            acquire,
            queue,
            desc.nb_planes as u32,
            &desc.planes[..desc.nb_planes as usize],
            0,
            None,
            Some(&mut event),
        );
        if cle != CL_SUCCESS {
            av_log(
                Some(&dst_fc.log),
                AV_LOG_ERROR,
                &format!("Failed to acquire surface handles: {}.\n", cle),
            );
            break 'qsv averror(EIO);
        }

        let err = opencl_wait_events(dst_fc, &[event], 1);
        if err < 0 {
            break 'qsv err;
        }

        let desc_for_buffer = desc.clone();
        match ff_hwframe_map_create(dst_fc, dst, src, opencl_unmap_from_qsv, Some(Box::new(desc_for_buffer))) {
            Ok(()) => {}
            Err(err) => return err,
        }
        dst.width = src.width;
        dst.height = src.height;
        0
    };

    if err != 0 {
        for p in 0..desc.nb_planes as usize {
            if desc.planes[p] != 0 {
                cl.clReleaseMemObject(desc.planes[p]);
            }
        }
        // C: av_freep(&desc); memset(dst->data, 0, sizeof(dst->data));
        dst.data_offset = [0; AV_NUM_DATA_POINTERS];
    }
    err
}

// ------------------------------------------------------------ DXVA2

/// Stand-in for `AVDXVA2FramesContext` (hwcontext_dxva2.h, not ported).
#[derive(Clone, Debug, Default)]
pub struct AVDXVA2FramesContext {
    /// C `IDirect3DSurface9 **surfaces` (handle values).
    pub surfaces: Vec<usize>,
    /// C `int nb_surfaces`.
    pub nb_surfaces: i32,
}

/// `opencl_unmap_from_dxva2()` (hwcontext_opencl.c).
pub fn opencl_unmap_from_dxva2(dst_fc: &mut AVHWFramesContext, hwmap: &HWMapDescriptor) {
    let cl = dst_fc.device_ctx.cl.clone();
    let desc = hwmap
        .priv_
        .as_ref()
        .expect("hwmap->priv")
        .downcast_ref::<AVOpenCLFrameDescriptor>()
        .expect("AVOpenCLFrameDescriptor");
    let device_priv = dst_fc.device_ctx.opencl_ctx().expect("hwctx");
    let frames_priv = dst_fc.opencl_ctx().expect("hwctx");
    let mut event: ClEvent = 0;

    av_log(Some(&dst_fc.log), AV_LOG_DEBUG, "Unmap DXVA2 surface from OpenCL.\n");

    let cle = cl.clEnqueueReleaseDX9MediaSurfacesKHR(
        device_priv.clEnqueueReleaseDX9MediaSurfacesKHR.expect("clEnqueueReleaseDX9MediaSurfacesKHR"),
        frames_priv.command_queue,
        desc.nb_planes as u32,
        &desc.planes[..desc.nb_planes as usize],
        0,
        None,
        Some(&mut event),
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            &format!("Failed to release surface handle: {}.\n", cle),
        );
        return;
    }
    opencl_wait_events(dst_fc, &[event], 1);
}

/// `opencl_map_from_dxva2()` (hwcontext_opencl.c).
pub fn opencl_map_from_dxva2(
    dst_fc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    _flags: i32,
) -> i32 {
    let cl = dst_fc.device_ctx.cl.clone();
    let src_fc = &interop_source(src)
        .expect("src->hw_frames_ctx->data")
        .hw_frames_ctx;
    let src_hwctx = src_fc
        .src_hwctx::<AVDXVA2FramesContext>()
        .expect("src_fc->hwctx (AVDXVA2FramesContext)");
    let (acquire, release) = {
        let d = dst_fc.device_ctx.opencl_ctx().expect("hwctx");
        (
            d.clEnqueueAcquireDX9MediaSurfacesKHR.expect("clEnqueueAcquireDX9MediaSurfacesKHR"),
            d.clEnqueueReleaseDX9MediaSurfacesKHR.expect("clEnqueueReleaseDX9MediaSurfacesKHR"),
        )
    };
    let queue = dst_fc.opencl_ctx().expect("hwctx").command_queue;

    av_log(
        Some(&dst_fc.log),
        AV_LOG_DEBUG,
        &format!("Map DXVA2 surface {} to OpenCL.\n", src.data_offset[3]),
    );

    let mut i = 0usize;
    let mut found = false;
    while i < src_hwctx.nb_surfaces as usize {
        if src_hwctx.surfaces[i] == src.data_offset[3] {
            found = true;
            break;
        }
        i += 1;
    }
    if !found {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            "Trying to map from a surface which is not in the mapped frames context.\n",
        );
        return averror(EINVAL);
    }

    let desc = dst_fc
        .opencl_ctx()
        .expect("hwctx")
        .mapped_frames
        .as_ref()
        .expect("mapped_frames")
        .get(i)
        .expect("mapped frame")
        .clone();

    let mut event: ClEvent = 0;
    let cle = cl.clEnqueueAcquireDX9MediaSurfacesKHR(
        acquire,
        queue,
        desc.nb_planes as u32,
        &desc.planes[..desc.nb_planes as usize],
        0,
        None,
        Some(&mut event),
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            &format!("Failed to acquire surface handle: {}.\n", cle),
        );
        return averror(EIO);
    }

    let err = 'dxva2: {
        let err = opencl_wait_events(dst_fc, &[event], 1);
        if err < 0 {
            break 'dxva2 err;
        }
        for i in 0..desc.nb_planes as usize {
            dst.data_offset[i] = desc.planes[i];
        }
        let desc_for_buffer = desc.clone();
        match ff_hwframe_map_create(dst_fc, dst, src, opencl_unmap_from_dxva2, Some(Box::new(desc_for_buffer))) {
            Ok(()) => {}
            Err(err) => return err,
        }
        dst.width = src.width;
        dst.height = src.height;
        0
    };

    if err != 0 {
        let mut event: ClEvent = 0;
        let cle = cl.clEnqueueReleaseDX9MediaSurfacesKHR(
            release,
            queue,
            desc.nb_planes as u32,
            &desc.planes[..desc.nb_planes as usize],
            0,
            None,
            Some(&mut event),
        );
        if cle == CL_SUCCESS {
            opencl_wait_events(dst_fc, &[event], 1);
        }
        dst.data_offset = [0; AV_NUM_DATA_POINTERS];
    }
    err
}

/// `opencl_frames_derive_from_dxva2()` (hwcontext_opencl.c).
pub fn opencl_frames_derive_from_dxva2(
    dst_fc: &mut AVHWFramesContext,
    src_fc: &mut AVHWFramesContext,
    flags: i32,
) -> i32 {
    let cl = dst_fc.device_ctx.cl.clone();
    let (dst_dev, create_surface) = {
        let d = dst_fc.device_ctx.opencl_ctx().expect("hwctx");
        (d.p, d.clCreateFromDX9MediaSurfaceKHR.expect("clCreateFromDX9MediaSurfaceKHR"))
    };
    let nb_planes = 2;

    if src_fc.sw_format != crate::pixfmt::AV_PIX_FMT_NV12 {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            "Only NV12 textures are supported for DXVA2 to OpenCL mapping.\n",
        );
        return averror(EINVAL);
    }
    if src_fc.initial_pool_size == 0 {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            "Only fixed-size pools are supported for DXVA2 to OpenCL mapping.\n",
        );
        return averror(EINVAL);
    }
    let cl_flags = opencl_mem_flags_for_mapping(flags);
    if cl_flags == 0 {
        return averror(EINVAL);
    }

    let adapter_type = dst_fc.device_ctx.opencl_ctx().expect("hwctx").dx9_media_adapter_type;
    let src_hwctx = src_fc
        .src_hwctx::<AVDXVA2FramesContext>()
        .expect("src_fc->hwctx (AVDXVA2FramesContext)")
        .clone();
    dst_fc.opencl_ctx_mut().expect("hwctx").nb_mapped_frames = src_hwctx.nb_surfaces;
    dst_fc.opencl_ctx_mut().expect("hwctx").mapped_frames =
        Some(vec![AVOpenCLFrameDescriptor::new(); src_hwctx.nb_surfaces as usize]);

    let err = 'derive_dxva2: {
        for i in 0..src_hwctx.nb_surfaces as usize {
            let surface = src_hwctx.surfaces[i];
            let mut desc = AVOpenCLFrameDescriptor { nb_planes: nb_planes, ..Default::default() };
            for p in 0..nb_planes as usize {
                let mut cle: ClInt = 0;
                let surface_info = ClDx9SurfaceInfoKhr { resource: surface, shared_handle: 0 };
                desc.planes[p] = cl.clCreateFromDX9MediaSurfaceKHR(
                    create_surface,
                    dst_dev.context,
                    cl_flags,
                    adapter_type,
                    &surface_info,
                    p as u32,
                    &mut cle,
                );
                if desc.planes[p] == 0 {
                    av_log(
                        Some(&dst_fc.log),
                        AV_LOG_ERROR,
                        &format!("Failed to create CL image from plane {} of DXVA2 surface {}: {}.\n", p, i, cle),
                    );
                    break 'derive_dxva2 averror(EIO);
                }
            }
            dst_fc.opencl_ctx_mut().expect("hwctx").mapped_frames.as_mut().expect("mapped_frames")[i] = desc;
        }
        0
    };

    if err != 0 {
        let mapped = dst_fc.opencl_ctx_mut().expect("hwctx").mapped_frames.take();
        if let Some(mapped) = mapped {
            for desc in &mapped {
                for p in 0..desc.nb_planes as usize {
                    if desc.planes[p] != 0 {
                        cl.clReleaseMemObject(desc.planes[p]);
                    }
                }
            }
        }
        dst_fc.opencl_ctx_mut().expect("hwctx").nb_mapped_frames = 0;
    }
    err
}

// ------------------------------------------------------------ D3D11

/// Stand-in for `AVD3D11VAFramesContext` (hwcontext_d3d11va.h, not ported).
#[derive(Clone, Debug, Default)]
pub struct AVD3D11VAFramesContext {
    /// C `ID3D11Texture2D *texture` (handle value).
    pub texture: usize,
}

/// `opencl_unmap_from_d3d11()` (hwcontext_opencl.c).
pub fn opencl_unmap_from_d3d11(dst_fc: &mut AVHWFramesContext, hwmap: &HWMapDescriptor) {
    let cl = dst_fc.device_ctx.cl.clone();
    let desc = hwmap
        .priv_
        .as_ref()
        .expect("hwmap->priv")
        .downcast_ref::<AVOpenCLFrameDescriptor>()
        .expect("AVOpenCLFrameDescriptor");
    let device_priv = dst_fc.device_ctx.opencl_ctx().expect("hwctx");
    let frames_priv = dst_fc.opencl_ctx().expect("hwctx");
    let mut event: ClEvent = 0;

    let cle = cl.clEnqueueReleaseD3D11ObjectsKHR(
        device_priv.clEnqueueReleaseD3D11ObjectsKHR.expect("clEnqueueReleaseD3D11ObjectsKHR"),
        frames_priv.command_queue,
        desc.nb_planes as u32,
        &desc.planes[..desc.nb_planes as usize],
        0,
        None,
        Some(&mut event),
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            &format!("Failed to release surface handle: {}.\n", cle),
        );
    }
    opencl_wait_events(dst_fc, &[event], 1);
}

/// `opencl_map_from_d3d11()` (hwcontext_opencl.c).
pub fn opencl_map_from_d3d11(
    dst_fc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    _flags: i32,
) -> i32 {
    let cl = dst_fc.device_ctx.cl.clone();
    let (acquire, release) = {
        let d = dst_fc.device_ctx.opencl_ctx().expect("hwctx");
        (
            d.clEnqueueAcquireD3D11ObjectsKHR.expect("clEnqueueAcquireD3D11ObjectsKHR"),
            d.clEnqueueReleaseD3D11ObjectsKHR.expect("clEnqueueReleaseD3D11ObjectsKHR"),
        )
    };
    let queue = dst_fc.opencl_ctx().expect("hwctx").command_queue;
    let nb_mapped = dst_fc.opencl_ctx().expect("hwctx").nb_mapped_frames;
    let index = src.data_offset[1] as i32; // C: (intptr_t)src->data[1]

    if index >= nb_mapped {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            &format!(
                "Texture array index out of range for mapping: {} >= {}.\n",
                index, nb_mapped
            ),
        );
        return averror(EINVAL);
    }

    av_log(
        Some(&dst_fc.log),
        AV_LOG_DEBUG,
        &format!("Map D3D11 texture {} to OpenCL.\n", index),
    );

    let desc = dst_fc
        .opencl_ctx()
        .expect("hwctx")
        .mapped_frames
        .as_ref()
        .expect("mapped_frames")
        .get(index as usize)
        .expect("mapped frame")
        .clone();

    let mut event: ClEvent = 0;
    let cle = cl.clEnqueueAcquireD3D11ObjectsKHR(
        acquire,
        queue,
        desc.nb_planes as u32,
        &desc.planes[..desc.nb_planes as usize],
        0,
        None,
        Some(&mut event),
    );
    if cle != CL_SUCCESS {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            &format!("Failed to acquire surface handle: {}.\n", cle),
        );
        return averror(EIO);
    }

    let err = 'd3d11: {
        let err = opencl_wait_events(dst_fc, &[event], 1);
        if err < 0 {
            break 'd3d11 err;
        }
        for i in 0..desc.nb_planes as usize {
            dst.data_offset[i] = desc.planes[i];
        }
        let desc_for_buffer = desc.clone();
        match ff_hwframe_map_create(dst_fc, dst, src, opencl_unmap_from_d3d11, Some(Box::new(desc_for_buffer))) {
            Ok(()) => {}
            Err(err) => return err,
        }
        dst.width = src.width;
        dst.height = src.height;
        0
    };

    if err != 0 {
        let mut event: ClEvent = 0;
        let cle = cl.clEnqueueReleaseD3D11ObjectsKHR(
            release,
            queue,
            desc.nb_planes as u32,
            &desc.planes[..desc.nb_planes as usize],
            0,
            None,
            Some(&mut event),
        );
        if cle == CL_SUCCESS {
            opencl_wait_events(dst_fc, &[event], 1);
        }
        dst.data_offset = [0; AV_NUM_DATA_POINTERS];
    }
    err
}

/// `opencl_frames_derive_from_d3d11()` (hwcontext_opencl.c).
pub fn opencl_frames_derive_from_d3d11(
    dst_fc: &mut AVHWFramesContext,
    src_fc: &mut AVHWFramesContext,
    flags: i32,
) -> i32 {
    let cl = dst_fc.device_ctx.cl.clone();
    let (dst_dev, create_texture) = {
        let d = dst_fc.device_ctx.opencl_ctx().expect("hwctx");
        (d.p, d.clCreateFromD3D11Texture2DKHR.expect("clCreateFromD3D11Texture2DKHR"))
    };
    let nb_planes = 2;

    if src_fc.sw_format != crate::pixfmt::AV_PIX_FMT_NV12 {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            "Only NV12 textures are supported for D3D11 to OpenCL mapping.\n",
        );
        return averror(EINVAL);
    }
    if src_fc.initial_pool_size == 0 {
        av_log(
            Some(&dst_fc.log),
            AV_LOG_ERROR,
            "Only fixed-size pools are supported for D3D11 to OpenCL mapping.\n",
        );
        return averror(EINVAL);
    }
    let cl_flags = opencl_mem_flags_for_mapping(flags);
    if cl_flags == 0 {
        return averror(EINVAL);
    }

    let texture = src_fc
        .src_hwctx::<AVD3D11VAFramesContext>()
        .expect("src_fc->hwctx (AVD3D11VAFramesContext)")
        .texture;
    let nb_mapped = src_fc.initial_pool_size;
    dst_fc.opencl_ctx_mut().expect("hwctx").nb_mapped_frames = nb_mapped;
    dst_fc.opencl_ctx_mut().expect("hwctx").mapped_frames =
        Some(vec![AVOpenCLFrameDescriptor::new(); nb_mapped as usize]);

    let err = 'derive_d3d11: {
        for i in 0..nb_mapped as usize {
            let mut desc = AVOpenCLFrameDescriptor { nb_planes: nb_planes, ..Default::default() };
            for p in 0..nb_planes as usize {
                let subresource = (2 * i + p) as u32;
                let mut cle: ClInt = 0;
                desc.planes[p] = cl.clCreateFromD3D11Texture2DKHR(
                    create_texture,
                    dst_dev.context,
                    cl_flags,
                    texture,
                    subresource,
                    &mut cle,
                );
                if desc.planes[p] == 0 {
                    av_log(
                        Some(&dst_fc.log),
                        AV_LOG_ERROR,
                        &format!(
                            "Failed to create CL image from plane {} of D3D texture index {} (subresource {}): {}.\n",
                            p, i, subresource, cle
                        ),
                    );
                    break 'derive_d3d11 averror(EIO);
                }
            }
            dst_fc.opencl_ctx_mut().expect("hwctx").mapped_frames.as_mut().expect("mapped_frames")[i] = desc;
        }
        0
    };

    if err != 0 {
        let mapped = dst_fc.opencl_ctx_mut().expect("hwctx").mapped_frames.take();
        if let Some(mapped) = mapped {
            for desc in &mapped {
                for p in 0..desc.nb_planes as usize {
                    if desc.planes[p] != 0 {
                        cl.clReleaseMemObject(desc.planes[p]);
                    }
                }
            }
        }
        dst_fc.opencl_ctx_mut().expect("hwctx").nb_mapped_frames = 0;
    }
    err
}

// ------------------------------------------------------------ DRM (ARM)

/// `DRMARMtoOpenCLMapping` (hwcontext_opencl.c).
#[derive(Clone, Debug, Default)]
pub struct DRMARMtoOpenCLMapping {
    pub nb_objects: i32,
    pub object_buffers: [ClMem; AV_NUM_DATA_POINTERS],
    pub nb_planes: i32,
    pub plane_images: [ClMem; AV_NUM_DATA_POINTERS],
}

/// `opencl_unmap_from_drm_arm()` (hwcontext_opencl.c).
pub fn opencl_unmap_from_drm_arm(dst_fc: &mut AVHWFramesContext, hwmap: &HWMapDescriptor) {
    let cl = dst_fc.device_ctx.cl.clone();
    let mapping = hwmap
        .priv_
        .as_ref()
        .expect("hwmap->priv")
        .downcast_ref::<DRMARMtoOpenCLMapping>()
        .expect("DRMARMtoOpenCLMapping");
    for i in 0..mapping.nb_planes as usize {
        cl.clReleaseMemObject(mapping.plane_images[i]);
    }
    for i in 0..mapping.nb_objects as usize {
        cl.clReleaseMemObject(mapping.object_buffers[i]);
    }
    // C: av_free(mapping)
}

/// `opencl_map_from_drm_arm()` (hwcontext_opencl.c).
pub fn opencl_map_from_drm_arm(
    dst_fc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    let cl = dst_fc.device_ctx.cl.clone();
    let src_fc = &interop_source(src)
        .expect("src->hw_frames_ctx->data")
        .hw_frames_ctx;
    let dst_dev = dst_fc.device_ctx.opencl_ctx().expect("hwctx").p;
    let desc = interop_source(src)
        .expect("src->data[0] (AVDRMFrameDescriptor)")
        .drm_desc
        .as_ref()
        .expect("AVDRMFrameDescriptor");
    let cl_flags = opencl_mem_flags_for_mapping(flags);
    if cl_flags == 0 {
        return averror(EINVAL);
    }

    let mut mapping = DRMARMtoOpenCLMapping::default();
    let props = [CL_IMPORT_TYPE_ARM, CL_IMPORT_TYPE_DMA_BUF_ARM, 0];
    let err = 'drm_arm: {
        mapping.nb_objects = desc.nb_objects;
        for i in 0..desc.nb_objects as usize {
            let fd = desc.objects[i].fd;
            av_log(Some(&dst_fc.log), AV_LOG_DEBUG, &format!("Map DRM PRIME fd {} to OpenCL.\n", fd));
            if desc.objects[i].format_modifier != 0 {
                av_log(
                    Some(&dst_fc.log),
                    AV_LOG_DEBUG,
                    &format!(
                        "Warning: object {} fd {} has nonzero format modifier {}, result may not be as expected.\n",
                        i, fd, desc.objects[i].format_modifier
                    ),
                );
            }
            let mut cle: ClInt = 0;
            mapping.object_buffers[i] = cl.clImportMemoryARM(
                dst_dev.context,
                cl_flags,
                &props,
                fd,
                desc.objects[i].size,
                &mut cle,
            );
            if mapping.object_buffers[i] == 0 {
                av_log(
                    Some(&dst_fc.log),
                    AV_LOG_ERROR,
                    &format!(
                        "Failed to create CL buffer from object {} (fd {}, size {}) of DRM frame: {}.\n",
                        i, fd, desc.objects[i].size, cle
                    ),
                );
                break 'drm_arm averror(EIO);
            }
        }

        mapping.nb_planes = 0;
        for i in 0..desc.nb_layers as usize {
            let layer = &desc.layers[i];
            for j in 0..layer.nb_planes as usize {
                let plane = &layer.planes[j];
                let p = mapping.nb_planes as usize;
                let (image_format, image_desc) = match opencl_get_plane_format(
                    src_fc.sw_format,
                    p as i32,
                    src_fc.width,
                    src_fc.height,
                ) {
                    Ok(v) => v,
                    Err(err) => {
                        av_log(
                            Some(&dst_fc.log),
                            AV_LOG_ERROR,
                            &format!("Invalid plane {} (DRM layer {} plane {}): {}.\n", p, i, j, err),
                        );
                        break 'drm_arm err;
                    }
                };
                let region = ClBufferRegion {
                    origin: plane.offset,
                    size: image_desc.image_row_pitch.wrapping_mul(image_desc.image_height),
                };
                let mut cle: ClInt = 0;
                let plane_buffer = cl.clCreateSubBuffer(
                    mapping.object_buffers[plane.object_index as usize],
                    cl_flags,
                    CL_BUFFER_CREATE_TYPE_REGION,
                    &region,
                    Some(&mut cle),
                );
                if plane_buffer == 0 {
                    av_log(
                        Some(&dst_fc.log),
                        AV_LOG_ERROR,
                        &format!("Failed to create sub-buffer for plane {}: {}.\n", p, cle),
                    );
                    break 'drm_arm averror(EIO);
                }
                let mut image_desc = image_desc;
                image_desc.buffer = plane_buffer;
                mapping.plane_images[p] = cl.clCreateImage(
                    dst_dev.context,
                    cl_flags,
                    &image_format,
                    &image_desc,
                    None,
                    Some(&mut cle),
                );
                // Unreference the sub-buffer immediately - we don't need it
                // directly and a reference is held by the image.
                cl.clReleaseMemObject(plane_buffer);
                if mapping.plane_images[p] == 0 {
                    av_log(
                        Some(&dst_fc.log),
                        AV_LOG_ERROR,
                        &format!("Failed to create image for plane {}: {}.\n", p, cle),
                    );
                    break 'drm_arm averror(EIO);
                }
                mapping.nb_planes += 1;
            }
        }

        for i in 0..mapping.nb_planes as usize {
            dst.data_offset[i] = mapping.plane_images[i];
        }
        let mapping_for_buffer = mapping.clone();
        match ff_hwframe_map_create(dst_fc, dst, src, opencl_unmap_from_drm_arm, Some(Box::new(mapping_for_buffer))) {
            Ok(()) => {}
            Err(err) => return err,
        }
        dst.width = src.width;
        dst.height = src.height;
        0
    };

    if err != 0 {
        for i in 0..mapping.nb_planes as usize {
            cl.clReleaseMemObject(mapping.plane_images[i]);
        }
        for i in 0..mapping.nb_objects as usize {
            if mapping.object_buffers[i] != 0 {
                cl.clReleaseMemObject(mapping.object_buffers[i]);
            }
        }
        // C: av_free(mapping); memset(dst->data, 0, sizeof(dst->data));
        dst.data_offset = [0; AV_NUM_DATA_POINTERS];
    }
    err
}

// ------------------------------------------------------------ VideoToolbox

/// `opencl_unmap_from_vt()` (hwcontext_opencl.c).
pub fn opencl_unmap_from_vt(hwfc: &mut AVHWFramesContext, hwmap: &HWMapDescriptor) {
    let desc = hwmap
        .priv_
        .as_ref()
        .expect("hwmap->priv")
        .downcast_ref::<AVOpenCLFrameDescriptor>()
        .expect("AVOpenCLFrameDescriptor");
    // C: opencl_pool_free(hwfc, desc)
    let cl = hwfc.device_ctx.cl.clone();
    for p in 0..desc.nb_planes as usize {
        let cle = cl.clReleaseMemObject(desc.planes[p]);
        if cle != CL_SUCCESS {
            av_log(
                Some(&hwfc.log),
                AV_LOG_ERROR,
                &format!("Failed to release plane {}: {}.\n", p, cle),
            );
        }
    }
}

/// `opencl_map_from_vt()` (hwcontext_opencl.c).
pub fn opencl_map_from_vt(
    dst_fc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    let cl = dst_fc.device_ctx.cl.clone();
    let pixbuf = src.data_offset[3]; // C: (CVPixelBufferRef)src->data[3]
    let io_surface_ref = match cl.cv_pixel_buffer_get_iosurface(pixbuf) {
        Some(r) => r,
        None => {
            av_log(Some(&dst_fc.log), AV_LOG_ERROR, "Failed to get IOSurfaceRef\n");
            return AVERROR_EXTERNAL;
        }
    };
    let dst_dev = dst_fc.device_ctx.opencl_ctx().expect("hwctx").p;
    let mut desc = AVOpenCLFrameDescriptor::new();

    let err = 'vt: {
        let mut p = 0usize;
        loop {
            let (image_format, image_desc) = match opencl_get_plane_format(
                dst_fc.sw_format,
                p as i32,
                src.width,
                src.height,
            ) {
                Ok(v) => v,
                Err(e) => {
                    if e == averror(ENOENT) {
                        break;
                    }
                    break 'vt e;
                }
            };
            let props = [
                CL_IOSURFACE_REF_APPLE,
                io_surface_ref as i64,
                CL_IOSURFACE_PLANE_APPLE,
                p as i64,
                0,
            ];
            let mut err: ClInt = 0;
            desc.planes[p] = cl.clCreateImageFromIOSurfaceWithPropertiesAPPLE(
                dst_dev.context,
                opencl_mem_flags_for_mapping(flags),
                &image_format,
                &image_desc,
                &props,
                &mut err,
            );
            if desc.planes[p] == 0 {
                av_log(Some(&dst_fc.log), AV_LOG_ERROR, "Failed to create image from IOSurfaceRef\n");
                break 'vt averror(EIO);
            }
            desc.nb_planes += 1;
            p += 1;
        }

        for i in 0..desc.nb_planes as usize {
            dst.data_offset[i] = desc.planes[i];
        }
        let desc_for_buffer = desc.clone();
        match ff_hwframe_map_create(dst_fc, dst, src, opencl_unmap_from_vt, Some(Box::new(desc_for_buffer))) {
            Ok(()) => {}
            Err(err) => return err,
        }
        dst.width = src.width;
        dst.height = src.height;
        0
    };

    if err != 0 {
        for i in 0..desc.nb_planes as usize {
            cl.clReleaseMemObject(desc.planes[i]);
        }
        // C: av_freep(&desc)
    }
    err
}

// ------------------------------------------------------------ map dispatch

/// `opencl_map_from()` (hwcontext_opencl.c).
pub fn opencl_map_from(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    assert_eq!(src.format, AV_PIX_FMT_OPENCL, "av_assert0(src->format == AV_PIX_FMT_OPENCL)");
    if hwfc.sw_format != dst.format {
        return averror(ENOSYS);
    }
    opencl_map_frame(hwfc, dst, src, flags)
}

/// `opencl_map_to()` (hwcontext_opencl.c).
pub fn opencl_map_to(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    assert_eq!(dst.format, AV_PIX_FMT_OPENCL, "av_assert0(dst->format == AV_PIX_FMT_OPENCL)");
    match src.format {
        AV_PIX_FMT_DRM_PRIME => {
            if hwfc.device_ctx.opencl_ctx().expect("hwctx").beignet_drm_mapping_usable != 0 {
                return opencl_map_from_drm_beignet(hwfc, dst, src, flags);
            }
        }
        AV_PIX_FMT_VAAPI => {
            let priv_ = hwfc.device_ctx.opencl_ctx().expect("hwctx");
            if priv_.beignet_drm_mapping_usable != 0 {
                return opencl_map_from_vaapi(hwfc, dst, src, flags);
            }
            if priv_.qsv_mapping_usable != 0 {
                return opencl_map_from_qsv(hwfc, dst, src, flags);
            }
        }
        AV_PIX_FMT_QSV => {
            if hwfc.device_ctx.opencl_ctx().expect("hwctx").qsv_mapping_usable != 0 {
                return opencl_map_from_qsv(hwfc, dst, src, flags);
            }
        }
        AV_PIX_FMT_DXVA2_VLD => {
            if hwfc.device_ctx.opencl_ctx().expect("hwctx").dxva2_mapping_usable != 0 {
                return opencl_map_from_dxva2(hwfc, dst, src, flags);
            }
        }
        AV_PIX_FMT_D3D11 => {
            if hwfc.device_ctx.opencl_ctx().expect("hwctx").d3d11_mapping_usable != 0 {
                return opencl_map_from_d3d11(hwfc, dst, src, flags);
            }
        }
        AV_PIX_FMT_VIDEOTOOLBOX => {
            return opencl_map_from_vt(hwfc, dst, src, flags);
        }
        _ => {}
    }
    averror(ENOSYS)
}

/// `opencl_frames_derive_to()` (hwcontext_opencl.c).
pub fn opencl_frames_derive_to(
    dst_fc: &mut AVHWFramesContext,
    src_fc: &mut AVHWFramesContext,
    flags: i32,
) -> i32 {
    match src_fc.device_ctx.device_ctx_type {
        AV_HWDEVICE_TYPE_DRM => {
            let priv_ = dst_fc.device_ctx.opencl_ctx().expect("hwctx");
            if priv_.beignet_drm_mapping_usable == 0 && priv_.drm_arm_mapping_usable == 0 {
                return averror(ENOSYS);
            }
        }
        AV_HWDEVICE_TYPE_VAAPI => {
            let priv_ = dst_fc.device_ctx.opencl_ctx().expect("hwctx");
            if priv_.beignet_drm_mapping_usable == 0 && priv_.qsv_mapping_usable == 0 {
                return averror(ENOSYS);
            }
        }
        AV_HWDEVICE_TYPE_QSV => {
            if dst_fc.device_ctx.opencl_ctx().expect("hwctx").qsv_mapping_usable == 0 {
                return averror(ENOSYS);
            }
        }
        AV_HWDEVICE_TYPE_DXVA2 => {
            if dst_fc.device_ctx.opencl_ctx().expect("hwctx").dxva2_mapping_usable == 0 {
                return averror(ENOSYS);
            }
            let err = opencl_frames_derive_from_dxva2(dst_fc, src_fc, flags);
            if err < 0 {
                return err;
            }
        }
        AV_HWDEVICE_TYPE_D3D11VA => {
            if dst_fc.device_ctx.opencl_ctx().expect("hwctx").d3d11_mapping_usable == 0 {
                return averror(ENOSYS);
            }
            let err = opencl_frames_derive_from_d3d11(dst_fc, src_fc, flags);
            if err < 0 {
                return err;
            }
        }
        AV_HWDEVICE_TYPE_VIDEOTOOLBOX => {}
        _ => return averror(ENOSYS),
    }
    opencl_frames_init_command_queue(dst_fc)
}

// ------------------------------------------------------------ vtable

/// `ff_hwcontext_type_opencl` (hwcontext_opencl.c).
pub const FF_HWCONTEXT_TYPE_OPENCL: HWContextType = HWContextType {
    type_: AV_HWDEVICE_TYPE_OPENCL,
    name: "OpenCL",
    pix_fmts: &[AV_PIX_FMT_OPENCL, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<OpenCLDeviceContext>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: core::mem::size_of::<OpenCLFramesContext>(),
    device_create: Some(opencl_device_create),
    device_derive: Some(opencl_device_derive),
    device_init: Some(opencl_device_init),
    device_uninit: Some(opencl_device_uninit),
    frames_get_constraints: Some(opencl_frames_get_constraints),
    frames_init: Some(opencl_frames_init),
    frames_uninit: Some(opencl_frames_uninit),
    frames_get_buffer: Some(opencl_get_buffer),
    transfer_get_formats: Some(opencl_transfer_get_formats),
    transfer_data_to: Some(opencl_transfer_data_to),
    transfer_data_from: Some(opencl_transfer_data_from),
    map_to: Some(opencl_map_to),
    map_from: Some(opencl_map_from),
    frames_derive_to: Some(opencl_frames_derive_to),
};

// ------------------------------------------------------------ generic-layer stand-ins

/// Buffer opaque for the map descriptor (C: the descriptor lives in
/// `dst->buf[0]->data` and the frames context is the buffer opaque; the port
/// boxes both into the buffer opaque).
struct HWMapBuffer {
    ctx: AVHWFramesContext,
    hwmap: HWMapDescriptor,
}

/// C `ff_hwframe_unmap()` (hwcontext.c, the map buffer's free callback).
fn ff_hwframe_unmap(opaque: Option<&mut (dyn Any + Send + Sync)>, _data: Vec<u8>) {
    let Some(opaque) = opaque else { return };
    let Some(buf) = opaque.downcast_mut::<HWMapBuffer>() else {
        return;
    };
    if let Some(unmap) = buf.hwmap.unmap {
        unmap(&mut buf.ctx, &buf.hwmap);
    }
    // C: av_frame_free(&hwmap->source);
    //   av_buffer_unref(&hwmap->hw_frames_ctx);
    //   av_free(hwmap);
}

/// Stand-in for `ff_hwframe_map_create()` (hwcontext.c, not ported).  C
/// extracts the frames context from `hwframe_ref->data`; the port takes it
/// directly.  The descriptor is stored in `dst.opaque` (C: `dst->buf[0]`).
/// On failure the `priv` box is dropped (C returns it to the caller; the
/// buffer allocator only fails under `av_max_alloc` pressure).
pub fn ff_hwframe_map_create(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    unmap: HWMapUnmapFn,
    priv_: Option<Box<dyn Any + Send + Sync>>,
) -> Result<(), i32> {
    let hwmap = HWMapDescriptor {
        // C: av_frame_ref(hwmap->source, src) — the port's AVFrame clone is
        // the same refcount bump.
        source: src.clone(),
        // C: av_buffer_ref(hwframe_ref) — the port has no frames-context
        // AVBufferRef to reference.
        hw_frames_ctx: None,
        unmap: Some(unmap),
        priv_: priv_,
    };
    let buf = HWMapBuffer {
        ctx: ctx.clone(),
        hwmap,
    };
    match av_buffer_create(Vec::new(), Some(ff_hwframe_unmap), Some(Box::new(buf)), 0) {
        Some(buf) => {
            dst.buf[0] = Some(crate::frame::AVBuffer::from_bytes(buf.data()));
            dst.opaque.0 = Some(Arc::new(buf));
            Ok(())
        }
        None => Err(averror(ENOMEM)),
    }
}

/// Stand-in for `ff_hwframe_map_replace()` (hwcontext.c, not ported).  C
/// reads the descriptor from `dst->buf[0]->data`; the port takes it
/// directly.
pub fn ff_hwframe_map_replace(
    _dst: &mut AVFrame,
    src: &AVFrame,
    hwmap: &mut HWMapDescriptor,
) -> i32 {
    av_frame_replace(&mut hwmap.source, src)
}

/// `av_hwframe_map()`'s unmap path (hwcontext.c, not ported): when `src` is
/// a mapped frame whose map descriptor's source is the frame being unmapped,
/// the original frame is restored.  The port exposes the descriptor lookup
/// so embedders can implement the full generic layer.
pub fn hwmap_descriptor(frame: &AVFrame) -> Option<&HWMapDescriptor> {
    let buf = frame.opaque.0.as_ref()?.downcast_ref::<AVBufferRef>()?;
    av_buffer_get_opaque(buf)
        .and_then(|o| o.downcast_ref::<HWMapBuffer>())
        .map(|b| &b.hwmap)
}

// ------------------------------------------------------------ unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::av_dict_set;
    use crate::pixfmt::{
        AV_PIX_FMT_GRAY16BE, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    // ---------------------------------------------------------- mock driver

    /// A configurable mock OpenCL platform/device.
    #[derive(Clone, Debug)]
    struct MockPlatform {
        name: &'static str,
        vendor: &'static str,
        version: &'static str,
        profile: &'static str,
        extensions: &'static str,
        devices: Vec<MockDevice>,
        functions: &'static [&'static str],
    }

    #[derive(Clone, Debug)]
    struct MockDevice {
        name: &'static str,
        vendor: &'static str,
        driver_version: &'static str,
        version: &'static str,
        profile: &'static str,
        extensions: &'static str,
        device_type: ClDeviceType,
        image2d_max_width: usize,
        image2d_max_height: usize,
    }

    #[derive(Debug, Default)]
    struct MockLog {
        lines: Mutex<Vec<String>>,
    }

    /// Mock driver: two platforms (Intel + NVIDIA, like the oracle host),
    /// image creation, and a call log.
    #[derive(Debug, Default)]
    struct MockOpencl {
        platforms: Vec<MockPlatform>,
        log: MockLog,
        next_handle: AtomicUsize,
        image_formats: Vec<ClImageFormat>,
        /// clEnqueueMapImage returns these addresses (one per call).
        map_addresses: Mutex<Vec<usize>>,
        /// Records of (kind, plane, mem, address) for verification.
        calls: Mutex<Vec<String>>,
        /// Extension function names available on every platform.
        fail_create_context: bool,
    }

    impl MockOpencl {
        fn new() -> Self {
            let intel = MockPlatform {
                name: "Intel(R) OpenCL Graphics",
                vendor: "Intel(R) Corporation",
                version: "OpenCL 3.0",
                profile: "FULL_PROFILE",
                extensions: "cl_khr_dx9_media_sharing cl_khr_d3d11_sharing cl_intel_d3d11_nv12_media_sharing",
                devices: vec![MockDevice {
                    name: "Intel(R) RaptorLake-S Mobile Graphics Controller",
                    vendor: "Intel(R) Corporation",
                    driver_version: "3.0",
                    version: "OpenCL 3.0",
                    profile: "FULL_PROFILE",
                    extensions: "cl_khr_dx9_media_sharing cl_khr_d3d11_sharing",
                    device_type: CL_DEVICE_TYPE_GPU,
                    image2d_max_width: 16384,
                    image2d_max_height: 16384,
                }],
                functions: &[
                    "clCreateFromDX9MediaSurfaceKHR",
                    "clEnqueueAcquireDX9MediaSurfacesKHR",
                    "clEnqueueReleaseDX9MediaSurfacesKHR",
                    "clCreateFromD3D11Texture2DKHR",
                    "clEnqueueAcquireD3D11ObjectsKHR",
                    "clEnqueueReleaseD3D11ObjectsKHR",
                ],
            };
            let nvidia = MockPlatform {
                name: "NVIDIA CUDA",
                vendor: "NVIDIA Corporation",
                version: "OpenCL 3.0 CUDA",
                profile: "FULL_PROFILE",
                extensions: "cl_khr_dx9_media_sharing",
                devices: vec![MockDevice {
                    name: "NVIDIA GeForce RTX 4050 Laptop GPU",
                    vendor: "NVIDIA Corporation",
                    driver_version: "3.0",
                    version: "OpenCL 3.0 CUDA",
                    profile: "FULL_PROFILE",
                    extensions: "cl_khr_dx9_media_sharing",
                    device_type: CL_DEVICE_TYPE_GPU,
                    image2d_max_width: 32768,
                    image2d_max_height: 32768,
                }],
                functions: &[
                    "clCreateFromDX9MediaSurfaceKHR",
                    "clEnqueueAcquireDX9MediaSurfacesKHR",
                    "clEnqueueReleaseDX9MediaSurfacesKHR",
                ],
            };
            let mut s = Self {
                platforms: vec![intel, nvidia],
                next_handle: AtomicUsize::new(1),
                ..Default::default()
            };
            s.image_formats = vec![
                ClImageFormat { image_channel_order: CL_R, image_channel_data_type: CL_UNORM_INT8 },
                ClImageFormat { image_channel_order: CL_RG, image_channel_data_type: CL_UNORM_INT8 },
                ClImageFormat { image_channel_order: CL_RGBA, image_channel_data_type: CL_UNORM_INT8 },
                ClImageFormat { image_channel_order: CL_R, image_channel_data_type: CL_UNORM_INT16 },
                ClImageFormat { image_channel_order: CL_RG, image_channel_data_type: CL_UNORM_INT16 },
                ClImageFormat { image_channel_order: CL_RGBA, image_channel_data_type: CL_UNORM_INT16 },
                ClImageFormat { image_channel_order: CL_R, image_channel_data_type: CL_FLOAT },
                ClImageFormat { image_channel_order: CL_RG, image_channel_data_type: CL_FLOAT },
                ClImageFormat { image_channel_order: CL_RGBA, image_channel_data_type: CL_FLOAT },
                ClImageFormat { image_channel_order: CL_ARGB, image_channel_data_type: CL_UNORM_INT8 },
                ClImageFormat { image_channel_order: CL_BGRA, image_channel_data_type: CL_UNORM_INT8 },
                ClImageFormat { image_channel_order: CL_ABGR, image_channel_data_type: CL_UNORM_INT8 },
            ];
            s
        }

        fn handle(&self) -> usize {
            self.next_handle.fetch_add(1, Ordering::Relaxed)
        }

        fn log(&self, line: String) {
            self.log.lines.lock().expect("mock log").push(line);
        }

        fn take_log(&self) -> Vec<String> {
            std::mem::take(&mut *self.log.lines.lock().expect("mock log"))
        }
    }

    impl Opencl for MockOpencl {
        fn clGetPlatformIDs(&self, num_entries: u32, platforms: &mut [ClPlatformId], num_platforms: Option<&mut u32>) -> ClInt {
            let n = self.platforms.len() as u32;
            if let Some(r) = num_platforms {
                *r = n;
            }
            if num_entries == 0 || platforms.is_empty() {
                return CL_SUCCESS;
            }
            let n = n.min(platforms.len() as u32);
            for i in 0..n as usize {
                platforms[i] = 0x1000 + i; // platform handles
            }
            CL_SUCCESS
        }

        fn clGetPlatformInfo(&self, platform: ClPlatformId, param_name: ClPlatformInfo, param_value_size: usize, param_value: Option<&mut [u8]>, param_value_size_ret: Option<&mut usize>) -> ClInt {
            let idx = platform as usize - 0x1000;
            let p = &self.platforms[idx];
            let s: String = match param_name {
                CL_PLATFORM_PROFILE => p.profile.to_string(),
                CL_PLATFORM_VERSION => p.version.to_string(),
                CL_PLATFORM_NAME => p.name.to_string(),
                CL_PLATFORM_VENDOR => p.vendor.to_string(),
                CL_PLATFORM_EXTENSIONS => p.extensions.to_string(),
                _ => return CL_INVALID_VALUE,
            };
            let bytes = s.as_bytes();
            let need = bytes.len() + 1;
            if let Some(r) = param_value_size_ret {
                *r = need;
            }
            if param_value_size == 0 || param_value.is_none() {
                return CL_SUCCESS;
            }
            let buf = param_value.unwrap();
            if buf.len() < need {
                return CL_INVALID_VALUE;
            }
            buf[..bytes.len()].copy_from_slice(bytes);
            buf[bytes.len()] = 0;
            CL_SUCCESS
        }

        fn clGetDeviceIDs(&self, platform: ClPlatformId, device_type: ClDeviceType, num_entries: u32, devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt {
            let _ = device_type;
            let idx = platform as usize - 0x1000;
            let p = &self.platforms[idx];
            let n = p.devices.len() as u32;
            if let Some(r) = num_devices {
                *r = n;
            }
            if num_entries == 0 || devices.is_empty() {
                return CL_SUCCESS;
            }
            let n = n.min(devices.len() as u32);
            for i in 0..n as usize {
                devices[i] = 0x2000 + idx * 0x10 + i; // device handles
            }
            CL_SUCCESS
        }

        fn clGetDeviceInfo(&self, device: ClDeviceId, param_name: ClDeviceInfo, param_value_size: usize, param_value: Option<&mut [u8]>, param_value_size_ret: Option<&mut usize>) -> ClInt {
            let idx = device as usize - 0x2000;
            let plat = idx / 0x10;
            let dev = idx % 0x10;
            let d = &self.platforms[plat].devices[dev];
            match param_name {
                CL_DEVICE_TYPE => {
                    if let Some(r) = param_value_size_ret {
                        *r = 8;
                    }
                    if param_value_size >= 8 {
                        let buf = param_value.unwrap();
                        buf[..8].copy_from_slice(&d.device_type.to_ne_bytes());
                    }
                    CL_SUCCESS
                }
                CL_DEVICE_PLATFORM => {
                    if let Some(r) = param_value_size_ret {
                        *r = 8;
                    }
                    if param_value_size >= 8 {
                        let buf = param_value.unwrap();
                        buf[..8].copy_from_slice(&(0x1000 + plat).to_ne_bytes());
                    }
                    CL_SUCCESS
                }
                CL_DEVICE_IMAGE2D_MAX_WIDTH => {
                    if let Some(r) = param_value_size_ret {
                        *r = 8;
                    }
                    if param_value_size >= 8 {
                        let buf = param_value.unwrap();
                        buf[..8].copy_from_slice(&d.image2d_max_width.to_ne_bytes());
                    }
                    CL_SUCCESS
                }
                CL_DEVICE_IMAGE2D_MAX_HEIGHT => {
                    if let Some(r) = param_value_size_ret {
                        *r = 8;
                    }
                    if param_value_size >= 8 {
                        let buf = param_value.unwrap();
                        buf[..8].copy_from_slice(&d.image2d_max_height.to_ne_bytes());
                    }
                    CL_SUCCESS
                }
                CL_DEVICE_NAME | CL_DEVICE_VENDOR | CL_DRIVER_VERSION | CL_DEVICE_VERSION | CL_DEVICE_PROFILE | CL_DEVICE_EXTENSIONS => {
                    let s: String = match param_name {
                        CL_DEVICE_NAME => d.name.to_string(),
                        CL_DEVICE_VENDOR => d.vendor.to_string(),
                        CL_DRIVER_VERSION => d.driver_version.to_string(),
                        CL_DEVICE_VERSION => d.version.to_string(),
                        CL_DEVICE_PROFILE => d.profile.to_string(),
                        _ => d.extensions.to_string(),
                    };
                    let bytes = s.as_bytes();
                    let need = bytes.len() + 1;
                    if let Some(r) = param_value_size_ret {
                        *r = need;
                    }
                    if param_value_size == 0 || param_value.is_none() {
                        return CL_SUCCESS;
                    }
                    let buf = param_value.unwrap();
                    if buf.len() < need {
                        return CL_INVALID_VALUE;
                    }
                    buf[..bytes.len()].copy_from_slice(bytes);
                    buf[bytes.len()] = 0;
                    CL_SUCCESS
                }
                _ => CL_INVALID_VALUE,
            }
        }

        fn clCreateContext(&self, _properties: Option<&[ClContextProperties]>, _devices: Option<&[ClDeviceId]>, _notify: Option<ClErrorCallback>, _user_data: Option<&mut AVHWDeviceContext>, errcode_ret: Option<&mut ClInt>) -> ClContext {
            if self.fail_create_context {
                if let Some(r) = errcode_ret {
                    *r = CL_INVALID_VALUE;
                }
                return 0;
            }
            if let Some(r) = errcode_ret {
                *r = CL_SUCCESS;
            }
            let h = self.handle();
            self.log(format!("clCreateContext -> {:#x}", h));
            h
        }

        fn clReleaseContext(&self, context: ClContext) -> ClInt {
            self.log(format!("clReleaseContext({:#x})", context));
            CL_SUCCESS
        }

        fn clCreateCommandQueue(&self, _context: ClContext, _device: ClDeviceId, _properties: ClCommandQueueProperties, errcode_ret: Option<&mut ClInt>) -> ClCommandQueue {
            if let Some(r) = errcode_ret {
                *r = CL_SUCCESS;
            }
            let h = self.handle();
            self.log(format!("clCreateCommandQueue -> {:#x}", h));
            h
        }

        fn clRetainCommandQueue(&self, command_queue: ClCommandQueue) -> ClInt {
            self.log(format!("clRetainCommandQueue({:#x})", command_queue));
            CL_SUCCESS
        }

        fn clReleaseCommandQueue(&self, command_queue: ClCommandQueue) -> ClInt {
            self.log(format!("clReleaseCommandQueue({:#x})", command_queue));
            CL_SUCCESS
        }

        fn clGetExtensionFunctionAddressForPlatform(&self, platform: ClPlatformId, ext_name: &str) -> Option<usize> {
            let idx = platform as usize - 0x1000;
            let p = &self.platforms[idx];
            if p.functions.contains(&ext_name) {
                Some(0x3000 + idx * 0x100)
            } else {
                None
            }
        }

        fn clGetContextInfo(&self, _context: ClContext, param_name: ClContextInfo, param_value_size: usize, param_value: Option<&mut [u8]>, param_value_size_ret: Option<&mut usize>) -> ClInt {
            if param_name != CL_CONTEXT_PROPERTIES {
                return CL_INVALID_VALUE;
            }
            // No media-sharing properties by default.
            if let Some(r) = param_value_size_ret {
                *r = 0;
            }
            let _ = (param_value_size, param_value);
            CL_SUCCESS
        }

        fn clGetSupportedImageFormats(&self, _context: ClContext, _flags: ClMemFlags, _image_type: ClMemObjectType, num_entries: u32, image_formats: Option<&mut [ClImageFormat]>, num_image_formats: Option<&mut u32>) -> ClInt {
            let n = self.image_formats.len() as u32;
            if let Some(r) = num_image_formats {
                *r = n;
            }
            if num_entries == 0 || image_formats.is_none() {
                return CL_SUCCESS;
            }
            let buf = image_formats.unwrap();
            let n = n.min(buf.len() as u32);
            buf[..n as usize].copy_from_slice(&self.image_formats[..n as usize]);
            CL_SUCCESS
        }

        fn clCreateImage(&self, _context: ClContext, _flags: ClMemFlags, image_format: &ClImageFormat, image_desc: &ClImageDesc, _host_ptr: Option<usize>, errcode_ret: Option<&mut ClInt>) -> ClMem {
            if let Some(r) = errcode_ret {
                *r = CL_SUCCESS;
            }
            let h = self.handle();
            self.log(format!(
                "clCreateImage({:#x} {:#x} {}x{} pitch={}) -> {:#x}",
                image_format.image_channel_order,
                image_format.image_channel_data_type,
                image_desc.image_width,
                image_desc.image_height,
                image_desc.image_row_pitch,
                h
            ));
            h
        }

        fn clReleaseMemObject(&self, memobj: ClMem) -> ClInt {
            self.log(format!("clReleaseMemObject({:#x})", memobj));
            CL_SUCCESS
        }

        fn clCreateSubBuffer(&self, _buffer: ClMem, _flags: ClMemFlags, _buffer_create_type: ClBufferSizeCreateType, _buffer_create_info: &ClBufferRegion, errcode_ret: Option<&mut ClInt>) -> ClMem {
            if let Some(r) = errcode_ret {
                *r = CL_SUCCESS;
            }
            let h = self.handle();
            self.log(format!("clCreateSubBuffer -> {:#x}", h));
            h
        }

        fn clEnqueueReadImage(&self, _command_queue: ClCommandQueue, image: ClMem, _blocking_read: ClBool, _origin: &[usize; 3], region: &[usize; 3], _row_pitch: usize, _slice_pitch: usize, _ptr: usize, _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
            let h = self.handle();
            self.log(format!(
                "clEnqueueReadImage({:#x} region={}x{}) -> event {:#x}",
                image, region[0], region[1], h
            ));
            if let Some(e) = event {
                *e = h;
            }
            CL_SUCCESS
        }

        fn clEnqueueWriteImage(&self, _command_queue: ClCommandQueue, image: ClMem, _blocking_write: ClBool, _origin: &[usize; 3], region: &[usize; 3], _row_pitch: usize, _slice_pitch: usize, _ptr: usize, _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
            let h = self.handle();
            self.log(format!(
                "clEnqueueWriteImage({:#x} region={}x{}) -> event {:#x}",
                image, region[0], region[1], h
            ));
            if let Some(e) = event {
                *e = h;
            }
            CL_SUCCESS
        }

        fn clEnqueueMapImage(&self, _command_queue: ClCommandQueue, image: ClMem, _blocking_map: ClBool, _map_flags: ClMapFlags, _origin: &[usize; 3], region: &[usize; 3], image_row_pitch: &mut usize, _image_slice_pitch: &mut usize, _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>, errcode_ret: &mut ClInt) -> Option<usize> {
            let h = self.handle();
            let addr = {
                let mut addrs = self.map_addresses.lock().expect("mock map addresses");
                if addrs.is_empty() {
                    0x5000 + h
                } else {
                    addrs.remove(0)
                }
            };
            *image_row_pitch = region[0] * 4;
            if let Some(e) = event {
                *e = h;
            }
            *errcode_ret = CL_SUCCESS;
            self.log(format!(
                "clEnqueueMapImage({:#x} region={}x{}) -> {:#x}",
                image, region[0], region[1], addr
            ));
            Some(addr)
        }

        fn clEnqueueUnmapMemObject(&self, _command_queue: ClCommandQueue, memobj: ClMem, mapped_ptr: usize, _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
            let h = self.handle();
            self.log(format!(
                "clEnqueueUnmapMemObject({:#x} ptr={:#x}) -> event {:#x}",
                memobj, mapped_ptr, h
            ));
            if let Some(e) = event {
                *e = h;
            }
            CL_SUCCESS
        }

        fn clWaitForEvents(&self, num_events: u32, event_list: &[ClEvent]) -> ClInt {
            self.log(format!("clWaitForEvents({}) {:?}", num_events, &event_list[..num_events as usize]));
            CL_SUCCESS
        }

        fn clReleaseEvent(&self, event: ClEvent) -> ClInt {
            self.log(format!("clReleaseEvent({:#x})", event));
            CL_SUCCESS
        }

        fn clCreateImageFromFdINTEL(&self, _handle: usize, _context: ClContext, _image_info: &ClImportImageInfoIntel, errcode_ret: &mut ClInt) -> ClMem {
            *errcode_ret = CL_SUCCESS;
            let h = self.handle();
            self.log(format!("clCreateImageFromFdINTEL -> {:#x}", h));
            h
        }

        fn clCreateFromVA_APIMediaSurfaceINTEL(&self, _handle: usize, _context: ClContext, _flags: ClMemFlags, _surface: VASurfaceID, _plane: u32, errcode_ret: &mut ClInt) -> ClMem {
            *errcode_ret = CL_SUCCESS;
            let h = self.handle();
            self.log(format!("clCreateFromVA_APIMediaSurfaceINTEL -> {:#x}", h));
            h
        }

        fn clEnqueueAcquireVA_APIMediaSurfacesINTEL(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
            let h = self.handle();
            if let Some(e) = event {
                *e = h;
            }
            CL_SUCCESS
        }

        fn clEnqueueReleaseVA_APIMediaSurfacesINTEL(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
            let h = self.handle();
            if let Some(e) = event {
                *e = h;
            }
            CL_SUCCESS
        }

        fn clCreateFromDX9MediaSurfaceKHR(&self, _handle: usize, _context: ClContext, _flags: ClMemFlags, _adapter_type: ClDx9MediaAdapterTypeKhr, _surface_info: &ClDx9SurfaceInfoKhr, _plane: u32, errcode_ret: &mut ClInt) -> ClMem {
            *errcode_ret = CL_SUCCESS;
            let h = self.handle();
            self.log(format!("clCreateFromDX9MediaSurfaceKHR -> {:#x}", h));
            h
        }

        fn clEnqueueAcquireDX9MediaSurfacesKHR(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
            let h = self.handle();
            if let Some(e) = event {
                *e = h;
            }
            CL_SUCCESS
        }

        fn clEnqueueReleaseDX9MediaSurfacesKHR(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
            let h = self.handle();
            if let Some(e) = event {
                *e = h;
            }
            CL_SUCCESS
        }

        fn clCreateFromD3D11Texture2DKHR(&self, _handle: usize, _context: ClContext, _flags: ClMemFlags, _resource: usize, _subresource: u32, errcode_ret: &mut ClInt) -> ClMem {
            *errcode_ret = CL_SUCCESS;
            let h = self.handle();
            self.log(format!("clCreateFromD3D11Texture2DKHR -> {:#x}", h));
            h
        }

        fn clEnqueueAcquireD3D11ObjectsKHR(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
            let h = self.handle();
            if let Some(e) = event {
                *e = h;
            }
            CL_SUCCESS
        }

        fn clEnqueueReleaseD3D11ObjectsKHR(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
            let h = self.handle();
            if let Some(e) = event {
                *e = h;
            }
            CL_SUCCESS
        }

        fn clGetDeviceIDsFromVA_APIMediaAdapterINTEL(&self, _handle: usize, _platform: ClPlatformId, _media_adapter_type: ClVaApiDeviceSourceIntel, _media_adapter: usize, _media_adapter_set: ClVaApiDeviceSetIntel, _num_entries: u32, _devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt {
            if let Some(r) = num_devices {
                *r = 0;
            }
            CL_DEVICE_NOT_FOUND
        }

        fn clGetDeviceIDsFromDX9MediaAdapterKHR(&self, _handle: usize, _platform: ClPlatformId, _num_media_adapters: u32, _media_adapter_type: &mut ClDx9MediaAdapterTypeKhr, _media_adapters: Option<&mut [usize]>, _media_adapter_set: ClDx9MediaAdapterSetKhr, _num_entries: u32, _devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt {
            if let Some(r) = num_devices {
                *r = 0;
            }
            CL_DEVICE_NOT_FOUND
        }

        fn clGetDeviceIDsFromD3D11KHR(&self, _handle: usize, _platform: ClPlatformId, _d3d_device_source: ClD3d11DeviceSourceKhr, _d3d_object: usize, _d3d_device_set: ClD3d11DeviceSetKhr, _num_entries: u32, _devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt {
            if let Some(r) = num_devices {
                *r = 0;
            }
            CL_DEVICE_NOT_FOUND
        }

        fn clImportMemoryARM(&self, _context: ClContext, _flags: ClMemFlags, _properties: &[ClImportPropertiesArm], _fd: i32, _size: usize, errcode_ret: &mut ClInt) -> ClMem {
            *errcode_ret = CL_SUCCESS;
            let h = self.handle();
            self.log(format!("clImportMemoryARM -> {:#x}", h));
            h
        }

        fn clCreateImageFromIOSurfaceWithPropertiesAPPLE(&self, _context: ClContext, _flags: ClMemFlags, _image_format: &ClImageFormat, _image_desc: &ClImageDesc, _properties: &[ClIosurfacePropertiesApple], errcode_ret: &mut ClInt) -> ClMem {
            *errcode_ret = CL_SUCCESS;
            let h = self.handle();
            self.log(format!("clCreateImageFromIOSurfaceWithPropertiesAPPLE -> {:#x}", h));
            h
        }

        fn va_display_is_valid(&self, _display: VADisplay) -> bool {
            true
        }

        fn cv_pixel_buffer_get_iosurface(&self, _pixbuf: CVPixelBufferRef) -> Option<IOSurfaceRef> {
            Some(0x6000)
        }

        fn ff_qsv_get_surface_base_handle(&self, _surf: usize, _base_dev_typ: i32, base_handle: &mut usize) -> i32 {
            *base_handle = 0x1234;
            0
        }

        fn d3d9_open_device_handle(&self, _devmgr: usize, device_handle: &mut usize) -> i32 {
            *device_handle = 0x7000;
            0
        }

        fn d3d9_lock_device(&self, _devmgr: usize, _device_handle: usize, device: &mut usize, locked: &mut bool) -> i32 {
            *device = 0x7001;
            *locked = false;
            0
        }

        fn d3d9_unlock_device(&self, _devmgr: usize, _device_handle: usize, _locked: bool) -> i32 {
            0
        }

        fn d3d9_close_device_handle(&self, _devmgr: usize, _device_handle: usize) -> i32 {
            0
        }
    }

    fn mock_arc() -> Arc<dyn Opencl> {
        Arc::new(MockOpencl::new())
    }

    // ---------------------------------------------------------- pure tests

    #[test]
    fn plane_format_yuv420p() {
        let (f, d) = opencl_get_plane_format(AV_PIX_FMT_YUV420P, 0, 64, 48).unwrap();
        assert_eq!(f.image_channel_order, CL_R);
        assert_eq!(f.image_channel_data_type, CL_UNORM_INT8);
        assert_eq!(d.image_type, CL_MEM_OBJECT_IMAGE2D);
        assert_eq!(d.image_width, 64);
        assert_eq!(d.image_height, 48);
        assert_eq!(d.image_row_pitch, 64);

        let (f, d) = opencl_get_plane_format(AV_PIX_FMT_YUV420P, 1, 64, 48).unwrap();
        assert_eq!(f.image_channel_order, CL_R);
        assert_eq!(d.image_width, 32);
        assert_eq!(d.image_height, 24);
        assert_eq!(d.image_row_pitch, 32);

        // odd sizes are rejected (subsampled components must be exact)
        assert_eq!(opencl_get_plane_format(AV_PIX_FMT_YUV420P, 0, 63, 47), Err(averror(EINVAL)));
        // plane >= AV_NUM_DATA_POINTERS
        assert_eq!(opencl_get_plane_format(AV_PIX_FMT_YUV420P, 8, 64, 48), Err(averror(ENOENT)));
        // no component on plane 3
        assert_eq!(opencl_get_plane_format(AV_PIX_FMT_YUV420P, 3, 64, 48), Err(averror(ENOENT)));
    }

    #[test]
    fn plane_format_nv12_and_rgb() {
        // NV12: plane 1 is interleaved UV -> RG
        let (f, d) = opencl_get_plane_format(AV_PIX_FMT_NV12, 1, 64, 48).unwrap();
        assert_eq!(f.image_channel_order, CL_RG);
        assert_eq!(d.image_row_pitch, 64);

        // RGB24: offsets 0,1,2 -> order 123 -> not representable
        assert_eq!(opencl_get_plane_format(AV_PIX_FMT_RGB24, 0, 64, 48), Err(averror(EINVAL)));

        // RGBA: order 1234
        let (f, _d) = opencl_get_plane_format(crate::pixfmt::AV_PIX_FMT_RGBA, 0, 64, 48).unwrap();
        assert_eq!(f.image_channel_order, CL_RGBA);

        // ARGB / BGRA / ABGR
        let (f, _) = opencl_get_plane_format(crate::pixfmt::AV_PIX_FMT_ARGB, 0, 64, 48).unwrap();
        assert_eq!(f.image_channel_order, CL_ARGB);
        let (f, _) = opencl_get_plane_format(crate::pixfmt::AV_PIX_FMT_BGRA, 0, 64, 48).unwrap();
        assert_eq!(f.image_channel_order, CL_BGRA);
        let (f, _) = opencl_get_plane_format(crate::pixfmt::AV_PIX_FMT_ABGR, 0, 64, 48).unwrap();
        assert_eq!(f.image_channel_order, CL_ABGR);

        // PAL8 / MONOWHITE (BITSTREAM) / HWACCEL formats are rejected
        assert_eq!(opencl_get_plane_format(crate::pixfmt::AV_PIX_FMT_PAL8, 0, 64, 48), Err(averror(EINVAL)));
        assert_eq!(opencl_get_plane_format(crate::pixfmt::AV_PIX_FMT_MONOWHITE, 0, 64, 48), Err(averror(EINVAL)));
        assert_eq!(opencl_get_plane_format(AV_PIX_FMT_OPENCL, 0, 64, 48), Err(averror(EINVAL)));
    }

    #[test]
    fn plane_format_depths() {
        // 10-bit formats are rejected: shift + depth = 10 is not 8/16/32
        // (the bits must be packed in the most-significant bits of the
        // relevant bytes).  Verified against the gcc C oracle.
        assert_eq!(opencl_get_plane_format(crate::pixfmt::AV_PIX_FMT_YUV420P10LE, 0, 64, 48), Err(averror(EINVAL)));
        assert_eq!(opencl_get_plane_format(AV_PIX_FMT_YUV420P10BE, 0, 64, 48), Err(averror(EINVAL)));
        // 16-bit LE is representable (shift + depth = 16).
        let (f, d) = opencl_get_plane_format(crate::pixfmt::AV_PIX_FMT_GRAY16LE, 0, 64, 48).unwrap();
        assert_eq!(f.image_channel_data_type, CL_UNORM_INT16);
        assert_eq!(d.image_row_pitch, 128);
        // 16-bit BE is rejected on a little-endian host (depth > 8 must
        // match the native endianness).
        assert_eq!(opencl_get_plane_format(AV_PIX_FMT_GRAY16BE, 0, 64, 48), Err(averror(EINVAL)));
        // 32-bit float
        let (f, _) = opencl_get_plane_format(AV_PIX_FMT_GRAYF32LE, 0, 64, 48).unwrap();
        assert_eq!(f.image_channel_data_type, CL_FLOAT);
    }

    #[test]
    fn sscanf_device_matches_c() {
        // (input, expected p, d, ret).  In-range cases are from the gcc C
        // oracle; the 2 overflow cases use the real ffmpeg 9.1 (Gyan UCRT)
        // saturation semantics (C leaves %d overflow undefined; gcc
        // truncates, the real ffmpeg saturates — the port matches the real
        // ffmpeg, the project's primary oracle).
        let cases: &[(&str, i32, i32, i32)] = &[
            (".", -1, -1, -1),
            ("..", -1, -1, 0),
            ("0", 0, -1, 1),
            ("5", 5, -1, 1),
            ("0.0", 0, 0, 2),
            ("0.1", 0, 1, 2),
            (".0", -1, 0, 1),
            (".5", -1, 5, 1),
            ("0.", 0, -1, 1),
            ("5.6.7", 5, 6, 2),
            ("-1.2", -1, 2, 2),
            ("-1.-2", -1, -2, 2),
            ("invalid", -1, -1, 0),
            ("abc", -1, -1, 0),
            ("0abc", 0, -1, 1),
            ("0.abc", 0, -1, 1),
            ("abc.0", -1, -1, 0),
            ("+1.+2", 1, 2, 2),
            (" 1.2", 1, 2, 2),
            ("1.2 ", 1, 2, 2),
            ("0x10.0x20", 0, -1, 1),
            ("2147483647.0", 2147483647, 0, 2),
            ("2147483648.0", 2147483647, 0, 2),
            ("-2147483648.0", -2147483648, 0, 2),
            ("007.008", 7, 8, 2),
            ("1..2", 1, -1, 1),
            (".1.2", -1, 1, 1),
            ("1.2.3", 1, 2, 2),
            ("99999999999999999999.0", 2147483647, 0, 2),
        ];
        for &(input, p, d, ret) in cases {
            assert_eq!(opencl_sscanf_device(input), (p, d, ret), "input {input:?}");
        }
    }

    #[test]
    fn mem_flags_for_mapping() {
        assert_eq!(opencl_mem_flags_for_mapping(0), 0);
        assert_eq!(opencl_mem_flags_for_mapping(AV_HWFRAME_MAP_READ), CL_MEM_READ_ONLY);
        assert_eq!(opencl_mem_flags_for_mapping(AV_HWFRAME_MAP_WRITE), CL_MEM_WRITE_ONLY);
        assert_eq!(opencl_mem_flags_for_mapping(AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE), CL_MEM_READ_WRITE);
        assert_eq!(opencl_mem_flags_for_mapping(AV_HWFRAME_MAP_OVERWRITE), 0);
        assert_eq!(opencl_mem_flags_for_mapping(AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_OVERWRITE), CL_MEM_READ_ONLY);
        assert_eq!(opencl_mem_flags_for_mapping(AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE), CL_MEM_WRITE_ONLY);
        assert_eq!(opencl_mem_flags_for_mapping(AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE), CL_MEM_READ_WRITE);
    }

    #[test]
    fn tables_match_c() {
        assert_eq!(OPENCL_PLATFORM_PARAMS.len(), 5);
        assert_eq!(OPENCL_PLATFORM_PARAMS[0].key, "platform_profile");
        assert_eq!(OPENCL_PLATFORM_PARAMS[0].name, CL_PLATFORM_PROFILE);
        assert_eq!(OPENCL_PLATFORM_PARAMS[4].key, "platform_extensions");
        assert_eq!(OPENCL_DEVICE_PARAMS.len(), 6);
        assert_eq!(OPENCL_DEVICE_PARAMS[0].key, "device_name");
        assert_eq!(OPENCL_DEVICE_PARAMS[5].key, "device_extensions");
        assert_eq!(OPENCL_DEVICE_TYPES.len(), 6);
        assert_eq!(OPENCL_DEVICE_TYPES[0].key, "cpu");
        assert_eq!(OPENCL_DEVICE_TYPES[0].type_, CL_DEVICE_TYPE_CPU);
        assert_eq!(OPENCL_DEVICE_TYPES[5].key, "all");
        assert_eq!(OPENCL_DEVICE_TYPES[5].type_, CL_DEVICE_TYPE_ALL);
    }

    // ---------------------------------------------------------- driver tests

    #[test]
    fn enumerate_and_filter() {
        let cl = mock_arc();
        let dev = AVHWDeviceContext::new_opencl(cl);
        let mut nb = 0u32;
        let mut platforms = None;
        assert_eq!(opencl_enumerate_platforms(&dev, &mut nb, &mut platforms, SelectorContext::Opts(None)), 0);
        assert_eq!(nb, 2);
        let platforms = platforms.unwrap();
        assert_eq!(platforms.len(), 2);

        // filter_platform: platform_vendor=Intel keeps only platform 0
        let mut opts: Option<AVDictionary> = None;
        assert!(av_dict_set(&mut opts, Some("platform_vendor"), Some("Intel"), 0) >= 0);
        assert_eq!(opencl_filter_platform(&dev, platforms[0], "Intel(R) OpenCL Graphics", SelectorContext::Opts(opts.clone())), 0);
        assert_eq!(opencl_filter_platform(&dev, platforms[1], "NVIDIA CUDA", SelectorContext::Opts(opts.clone())), 1);

        // filter_device: device_type=gpu keeps both; device_name=NVIDIA keeps only NVIDIA
        let mut opts2: Option<AVDictionary> = None;
        assert!(av_dict_set(&mut opts2, Some("device_type"), Some("gpu"), 0) >= 0);
        assert_eq!(opencl_filter_device(&dev, 0x2000, "Intel", SelectorContext::Opts(opts2.clone())), 0);
        let mut opts3: Option<AVDictionary> = None;
        assert!(av_dict_set(&mut opts3, Some("device_name"), Some("NVIDIA"), 0) >= 0);
        assert_eq!(opencl_filter_device(&dev, 0x2000, "Intel", SelectorContext::Opts(opts3.clone())), 1);
        assert_eq!(opencl_filter_device(&dev, 0x2010, "NVIDIA", SelectorContext::Opts(opts3.clone())), 0);
        // unknown device type
        let mut opts4: Option<AVDictionary> = None;
        assert!(av_dict_set(&mut opts4, Some("device_type"), Some("bogus"), 0) >= 0);
        assert_eq!(opencl_filter_device(&dev, 0x2000, "Intel", SelectorContext::Opts(opts4)), averror(EINVAL));
    }

    #[test]
    fn device_create_selects() {
        let cl = mock_arc();
        // "0.0" selects the Intel device
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, Some("0.0"), None, 0), 0);
        let ctx = dev.opencl_ctx().unwrap();
        assert_eq!(ctx.p.device_id, 0x2000);
        assert_ne!(ctx.p.context, 0);
        assert!(dev.free.is_some());

        // "1.0" selects the NVIDIA device
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, Some("1.0"), None, 0), 0);
        assert_eq!(dev.opencl_ctx().unwrap().p.device_id, 0x2010);

        // "0.1" / "5" / "" -> ENODEV
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, Some("0.1"), None, 0), averror(ENODEV));
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, Some("5"), None, 0), averror(ENODEV));
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, Some(""), None, 0), averror(ENODEV));
        // "invalid" -> EINVAL
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, Some("invalid"), None, 0), averror(EINVAL));
        // NULL device -> more than one matching device
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, None, None, 0), averror(ENODEV));
    }

    #[test]
    fn device_init_extensions() {
        let cl = mock_arc();
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, Some("0.0"), None, 0), 0);
        assert_eq!(opencl_device_init(&mut dev), 0);
        let ctx = dev.opencl_ctx().unwrap();
        assert_ne!(ctx.command_queue, 0);
        assert_eq!(ctx.platform_id, 0x1000);
        // Intel: DXVA2 + D3D11 usable, QSV not (no cl_intel_va_api_media_sharing)
        assert_eq!(ctx.dxva2_mapping_usable, 1);
        assert_eq!(ctx.d3d11_mapping_usable, 1);
        assert_eq!(ctx.qsv_mapping_usable, 0);
        assert_eq!(ctx.beignet_drm_mapping_usable, 0);
        assert_eq!(ctx.drm_arm_mapping_usable, 0);
        assert_eq!(ctx.dx9_media_adapter_type, CL_ADAPTER_D3D9EX_KHR);
        // NVIDIA: D3D11 not usable
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, Some("1.0"), None, 0), 0);
        assert_eq!(opencl_device_init(&mut dev), 0);
        let ctx = dev.opencl_ctx().unwrap();
        assert_eq!(ctx.dxva2_mapping_usable, 1);
        assert_eq!(ctx.d3d11_mapping_usable, 0);

        opencl_device_uninit(&mut dev);
        assert_eq!(dev.opencl_ctx().unwrap().command_queue, 0);
    }

    #[test]
    fn frames_constraints_and_pool() {
        let cl = mock_arc();
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, Some("0.0"), None, 0), 0);
        assert_eq!(opencl_device_init(&mut dev), 0);

        let mut fc = AVHWFramesContext::new(dev);
        fc.sw_format = AV_PIX_FMT_YUV420P;
        fc.width = 64;
        fc.height = 48;

        let mut constraints = AVHWFramesConstraints {
            max_width: i32::MAX,
            max_height: i32::MAX,
            ..Default::default()
        };
        assert_eq!(opencl_frames_get_constraints(&fc.device_ctx, &mut constraints), 0);
        assert_eq!(constraints.max_width, 16384);
        assert_eq!(constraints.max_height, 16384);
        let hw = constraints.valid_hw_formats.unwrap();
        assert_eq!(hw, vec![AV_PIX_FMT_OPENCL, AV_PIX_FMT_NONE]);
        let sw = constraints.valid_sw_formats.unwrap();
        assert!(sw.contains(&AV_PIX_FMT_YUV420P));
        assert_eq!(sw.last(), Some(&AV_PIX_FMT_NONE));

        assert_eq!(opencl_frames_init(&mut fc), 0);
        assert!(fc.pool_internal.is_some());
        // C: av_hwframe_ctx_init() does this after frames_init().
        fc.pool = fc.pool_internal.take();

        let mut frame = AVFrame::new();
        assert_eq!(opencl_get_buffer(&mut fc, &mut frame), 0);
        assert_eq!(frame.format, AV_PIX_FMT_OPENCL);
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 48);
        assert_eq!(frame.data_offset[0], frame.data_offset[0]); // planes are handles
        assert_ne!(frame.data_offset[0], 0);
        assert!(frame.buf[0].is_some());
        assert!(frame.opaque.0.is_some());

        // transfer_get_formats
        let mut formats = None;
        assert_eq!(opencl_transfer_get_formats(&mut fc, AV_HWFRAME_TRANSFER_DIRECTION_FROM, &mut formats), 0);
        assert_eq!(formats, Some(vec![AV_PIX_FMT_YUV420P, AV_PIX_FMT_NONE]));

        opencl_frames_uninit(&mut fc);
    }

    #[test]
    fn transfer_and_map() {
        let cl = mock_arc();
        let mut dev = AVHWDeviceContext::new_opencl(cl.clone());
        assert_eq!(opencl_device_create(&mut dev, Some("0.0"), None, 0), 0);
        assert_eq!(opencl_device_init(&mut dev), 0);
        let mut fc = AVHWFramesContext::new(dev);
        fc.sw_format = AV_PIX_FMT_YUV420P;
        fc.width = 64;
        fc.height = 48;
        assert_eq!(opencl_frames_init(&mut fc), 0);
        fc.pool = fc.pool_internal.take();

        let mut hwframe = AVFrame::new();
        assert_eq!(opencl_get_buffer(&mut fc, &mut hwframe), 0);

        // software frame for transfer
        let mut swframe = AVFrame::new();
        swframe.format = AV_PIX_FMT_YUV420P;
        swframe.width = 64;
        swframe.height = 48;
        swframe.data_offset = [0x100, 0x200, 0x300, 0, 0, 0, 0, 0];
        swframe.linesize = [64, 32, 32, 0, 0, 0, 0, 0];

        // data_to: sw -> hw
        assert_eq!(opencl_transfer_data_to(&mut fc, &mut hwframe, &swframe), 0);
        // data_from: hw -> sw
        assert_eq!(opencl_transfer_data_from(&mut fc, &mut swframe, &hwframe), 0);
        // format mismatch
        let mut bad = AVFrame::new();
        bad.format = AV_PIX_FMT_NV12;
        assert_eq!(opencl_transfer_data_from(&mut fc, &mut bad, &hwframe), averror(EINVAL));

        // map_frame: hw -> sw (map)
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_YUV420P;
        let err = opencl_map_frame(&mut fc, &mut dst, &hwframe, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE);
        assert_eq!(err, 0);
        assert_ne!(dst.data_offset[0], 0);
        assert_eq!(dst.linesize[0], 64 * 4); // mock row pitch = width * 4
        assert_eq!(dst.width, 64);
        assert_eq!(dst.height, 48);
        // the map descriptor is in dst.opaque
        let hwmap = hwmap_descriptor(&dst).expect("map descriptor");
        assert_eq!(hwmap.source.data_offset[0], hwframe.data_offset[0]);
        assert!(hwmap.unmap.is_some());
        // unmap
        let unmap = hwmap.unmap.unwrap();
        unmap(&mut fc, hwmap);

        // map_from: sw_format must equal dst.format
        let mut dst2 = AVFrame::new();
        dst2.format = AV_PIX_FMT_YUV420P;
        assert_eq!(opencl_map_from(&mut fc, &mut dst2, &hwframe, AV_HWFRAME_MAP_READ), 0);
        let mut dst3 = AVFrame::new();
        dst3.format = AV_PIX_FMT_NV12;
        assert_eq!(opencl_map_from(&mut fc, &mut dst3, &hwframe, AV_HWFRAME_MAP_READ), averror(ENOSYS));

        opencl_frames_uninit(&mut fc);
    }

    #[test]
    fn derive_default_enosys() {
        let cl = mock_arc();
        let mut dst = AVHWDeviceContext::new_opencl(cl.clone());
        let src = AVHWDeviceContext::new_with_type(AV_HWDEVICE_TYPE_CUDA, cl);
        assert_eq!(opencl_device_derive(&mut dst, &src, None, 0), averror(ENOSYS));
    }

    #[test]
    fn vtable_shape() {
        assert_eq!(FF_HWCONTEXT_TYPE_OPENCL.type_, AV_HWDEVICE_TYPE_OPENCL);
        assert_eq!(FF_HWCONTEXT_TYPE_OPENCL.name, "OpenCL");
        assert_eq!(FF_HWCONTEXT_TYPE_OPENCL.pix_fmts, &[AV_PIX_FMT_OPENCL, AV_PIX_FMT_NONE]);
        assert_eq!(FF_HWCONTEXT_TYPE_OPENCL.device_hwctx_size, core::mem::size_of::<OpenCLDeviceContext>());
        assert_eq!(FF_HWCONTEXT_TYPE_OPENCL.frames_hwctx_size, core::mem::size_of::<OpenCLFramesContext>());
        assert!(FF_HWCONTEXT_TYPE_OPENCL.device_create.is_some());
        assert!(FF_HWCONTEXT_TYPE_OPENCL.frames_get_buffer.is_some());
    }
}




