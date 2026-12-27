//! `libavutil/hwcontext_drm.c` + `hwcontext_drm.h` (FFmpeg release/9.1) port:
//! the DRM (Direct Rendering Manager) hardware-acceleration backend.
//!
//! # What is ported
//!
//! Every function of `hwcontext_drm.c` is ported literally, in the same
//! order, with the same control flow, error codes (`AVERROR(errno)`) and log
//! messages:
//!
//! | C | Rust |
//! |---|------|
//! | `drm_device_free()` | [`drm_device_free`] |
//! | `drm_device_create()` | [`drm_device_create`] |
//! | `drm_get_buffer()` | [`drm_get_buffer`] |
//! | `drm_unmap_frame()` | [`drm_unmap_frame`] |
//! | `drm_map_frame()` | [`drm_map_frame`] |
//! | `drm_transfer_get_formats()` | [`drm_transfer_get_formats`] |
//! | `drm_transfer_data_from()` | [`drm_transfer_data_from`] |
//! | `drm_transfer_data_to()` | [`drm_transfer_data_to`] |
//! | `drm_map_from()` | [`drm_map_from`] |
//! | `ff_hwcontext_type_drm` | [`ff_hwcontext_type_drm`] |
//!
//! The public ABI types of `hwcontext_drm.h` (`AVDRMObjectDescriptor`,
//! `AVDRMPlaneDescriptor`, `AVDRMLayerDescriptor`, `AVDRMFrameDescriptor`,
//! `AVDRMDeviceContext`, `AV_DRM_MAX_PLANES`) are `#[repr(C)]` structs with
//! the exact upstream field order and types; their sizes/offsets are pinned
//! by the unit tests against a gcc-compiled oracle of the real header.
//!
//! # Types from hwcontext.h / hwcontext_internal.h
//!
//! This module was written against an empty `hwcontext.rs` (the
//! `libavutil/hwcontext.c` port landed concurrently, with a different
//! internal model: byte-buffer `hwctx`, id-based device handles,
//! `OptObject`-based classes). The shared hardware-context types this file
//! needs are therefore defined **locally** with the upstream field order:
//! [`AVHWDeviceContext`], [`AVHWFramesContext`], [`AVHWFramesConstraints`],
//! [`HWContextType`], [`HWMapDescriptor`] and the `AV_HWDEVICE_TYPE_*` /
//! `AV_HWFRAME_MAP_*` / `AV_HWFRAME_TRANSFER_*` constants. They are
//! intentionally self-contained (no dependency on `crate::hwcontext`) so
//! this module compiles and is testable on its own; reconciling the two
//! type sets is a follow-up for the orchestrator. The functions below keep
//! their C signatures.
//!
//! # OS boundary model (safe Rust, `#![forbid(unsafe_code)]`)
//!
//! The C file talks to the kernel through `open`/`close`, `mmap`/`munmap`,
//! `ioctl` and libdrm's `drmGetVersion`. Safe Rust cannot make those calls,
//! so each is modelled with a documented, deterministic substitute:
//!
//! * `open(device, O_RDWR)` / `close(fd)` — real [`std::fs`] calls. The
//!   device handle is kept in a process-wide registry that hands out
//!   synthetic file descriptors (base [`DRM_FD_BASE`]); `close` removes and
//!   drops the handle. Error paths are the real OS ones, mapped to POSIX
//!   errno values by [`crate::file_open::from_io_error`].
//! * `drmGetVersion(fd)` / `drmFreeVersion()` — libdrm is an external
//!   library; the port exposes a process-wide probe
//!   ([`drm_set_version_probe`], default `None`). With no probe installed
//!   `drm_device_create` takes the upstream "probably not a DRM device"
//!   path (`AVERROR(EINVAL)`), exactly like a libdrm-less build or a
//!   non-DRM path. Tests install a probe to exercise the success path.
//! * `mmap(NULL, size, prot, MAP_SHARED, fd, 0)` — the DRM object store
//!   ([`drm_object_register`] / [`drm_object_unregister`]) maps synthetic
//!   PRIME fds to shared byte buffers (`Arc<Vec<u8>>`). "Mapping" an object
//!   clones the `Arc` (zero-copy, `MAP_SHARED` read semantics) and keeps the
//!   object alive for the lifetime of the mapping, like the kernel does.
//!   An unregistered fd fails the mapping with `AVERROR(EBADF)`, the errno
//!   `mmap` returns for a bad fd.
//! * `munmap(addr, len)` — releasing the region `Arc` (the mapping handle).
//! * `ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync)` — a no-op, exactly like the
//!   upstream comment says ("the kernel may not support the ioctl, in which
//!   case its okay to carry on"). The `dma_buf_sync` flags are still
//!   computed bit-exactly (`DMA_BUF_SYNC_START/END | READ/WRITE`) and stored
//!   in [`DRMMapping::sync_flags`].
//!
//! # Mapping model (documented limits)
//!
//! The C code maps each DRM object in place and points the frame planes at
//! the mapped pages. Safe Rust cannot create aliasing mutable views, so the
//! port materialises the mapping as **one concatenated image** (regions laid
//! out in object order, `region_start[i] = sum(length[0..i])`) owned by
//! `dst.buf[0]`; plane `p` is `data_offset[p] = region_start[object_index] +
//! plane.offset`, `linesize[p] = plane.pitch`. This is the crate's standard
//! single-allocation video-frame model, so every existing `AVFrame` helper
//! (`av_frame_copy`, `av_frame_ref`, plane accessors) works on mapped frames
//! unchanged. Limits vs upstream:
//!
//! * The image is a **copy** of the object bytes (upstream `mmap` is
//!   zero-copy). Reads observe the object contents at map time.
//! * Writes through the mapped frame are plain in-place writes into the
//!   image. Upstream `MAP_SHARED` makes them visible to the device
//!   immediately; the port makes them visible when
//!   [`drm_mapping_write_back`] copies the image regions back into the
//!   object store. [`drm_transfer_data_to`] calls it automatically before
//!   releasing the mapping (the C code relies on `munmap`); raw
//!   [`drm_map_frame`] users must call it themselves before dropping the
//!   frame.
//! * The C `HWMapDescriptor` is the *data* of `dst->buf[0]` (its free
//!   callback runs the unmap). The port keeps the pixel image in
//!   `dst.buf[0]` and stores the [`HWMapDescriptor`] in `dst.opaque`
//!   ([`AVOpaque`]), so the unmap runs when the last reference to the mapped
//!   frame is dropped — the same lifetime, different field.
//! * `av_assert0()` invariants (`nb_objects <= AV_DRM_MAX_PLANES`,
//!   `plane <= AV_DRM_MAX_PLANES`) abort upstream; the port returns
//!   `AVERROR(EINVAL)` instead of aborting, and bounds-checks every
//!   descriptor index (upstream reads out of bounds on malformed
//!   descriptors).
//!
//! # Other documented limits
//!
//! * `AVHWFramesContext.pool` is the crate's [`AVBufferPool`]. Upstream
//!   `frame->buf[0] = av_buffer_pool_get(pool)` shares the pool buffer; the
//!   port's `AVFrame.buf` holds the frame crate's `AVBuffer` (`Arc<Vec<u8>>`),
//!   so the pool buffer's bytes are copied into it. Pool recycling of the
//!   mapped buffer is therefore not modelled.
//! * `av_log()` is called with a `None` context: the `AVHWDeviceContext` /
//!   `AVHWFramesContext` AVClasses are not wired into the log system yet
//!   (they live in the unported `hwcontext.c`). The message text, level and
//!   trailing newline are bit-exact.
//! * The C `drmVersion` `date`/`desc` fields are dropped (upstream only
//!   logs `name` and the three version numbers).
//! * `DRMMapping` keeps the upstream fields (`nb_regions`, `sync_flags`,
//!   `object[]`, `address[]`, `length[]`) plus two port-specific fields
//!   (`region_start[]`, `writable`) marked in the struct.

use std::any::Any;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::sync::{Arc, Mutex, OnceLock};

use crate::buffer::{av_buffer_pool_get, AVBufferPool, AVBufferRef};
use crate::error::averror;
use crate::file_open::from_io_error;
use crate::frame::{
    av_frame_alloc, av_frame_copy, av_frame_copy_props, av_frame_free, av_frame_ref, AVBuffer,
    AVFrame, AVOpaque, AV_NUM_DATA_POINTERS,
};
use crate::log::{av_log, AV_LOG_ERROR, AV_LOG_VERBOSE};
use crate::mem::{av_malloc_array, av_mallocz};
use crate::opt::{AVClass, AVDictionary};
use crate::pixfmt::AV_PIX_FMT_NONE;

// ---------------------------------------------------------------- errors

/// POSIX `EBADF` — the errno `mmap` returns for an unregistered DRM object
/// fd (the port's "bad fd" mapping failure).
const EBADF: i32 = 9;
/// POSIX `EINVAL`.
const EINVAL: i32 = 22;
/// POSIX `ENOMEM`.
const ENOMEM: i32 = 12;
/// POSIX `ENOSYS`.
const ENOSYS: i32 = 38;

// --------------------------------------------------------------- constants

/// `AV_DRM_MAX_PLANES` (hwcontext_drm.h): the maximum number of
/// layers/planes in a DRM frame.
pub const AV_DRM_MAX_PLANES: usize = 4;

/// `AV_PIX_FMT_DRM_PRIME` (pixfmt.h): the hardware pixel format identifying
/// a DRM PRIME frame. The value is pinned by the oracle tests against
/// FFmpeg 9.1's `av_pix_fmt_descriptors[]`.
pub const AV_PIX_FMT_DRM_PRIME: i32 = 178;

/// `AV_HWDEVICE_TYPE_DRM` (hwcontext.h enum AVHWDeviceType).
pub const AV_HWDEVICE_TYPE_DRM: i32 = 8;
/// `AV_HWDEVICE_TYPE_NONE`.
pub const AV_HWDEVICE_TYPE_NONE: i32 = 0;

/// `AV_HWFRAME_MAP_READ` (hwcontext.h).
pub const AV_HWFRAME_MAP_READ: i32 = 1 << 0;
/// `AV_HWFRAME_MAP_WRITE`.
pub const AV_HWFRAME_MAP_WRITE: i32 = 1 << 1;
/// `AV_HWFRAME_MAP_OVERWRITE`.
pub const AV_HWFRAME_MAP_OVERWRITE: i32 = 1 << 2;
/// `AV_HWFRAME_MAP_DIRECT`.
pub const AV_HWFRAME_MAP_DIRECT: i32 = 1 << 3;

/// `AV_HWFRAME_TRANSFER_DIRECTION_FROM` (hwcontext.h).
pub const AV_HWFRAME_TRANSFER_DIRECTION_FROM: i32 = 0;
/// `AV_HWFRAME_TRANSFER_DIRECTION_TO`.
pub const AV_HWFRAME_TRANSFER_DIRECTION_TO: i32 = 1;

/// `PROT_READ` (sys/mman.h).
const PROT_READ: i32 = 0x1;
/// `PROT_WRITE`.
const PROT_WRITE: i32 = 0x2;

/// `DMA_BUF_SYNC_READ` (linux/dma-buf.h).
const DMA_BUF_SYNC_READ: i32 = 0x1;
/// `DMA_BUF_SYNC_WRITE`.
const DMA_BUF_SYNC_WRITE: i32 = 0x2;
/// `DMA_BUF_SYNC_END`.
const DMA_BUF_SYNC_END: i32 = 0x4;
/// `DMA_BUF_SYNC_START`.
const DMA_BUF_SYNC_START: i32 = 0x8;

/// Base of the synthetic file-descriptor range handed out by the device
/// and object stores (real fds are small integers; the base keeps the two
/// worlds distinguishable).
const DRM_FD_BASE: i32 = 100;

// ---------------------------------------------------- hwcontext_drm.h ABI

/// DRM object descriptor (hwcontext_drm.h): a single DRM object addressed
/// as a PRIME file descriptor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AVDRMObjectDescriptor {
    /// DRM PRIME fd for the object.
    pub fd: i32,
    /// Total size of the object (includes parts that do not contain image
    /// data).
    pub size: usize,
    /// Format modifier applied to the object (`DRM_FORMAT_MOD_*`);
    /// `DRM_FORMAT_MOD_INVALID` when unknown.
    pub format_modifier: u64,
}

/// DRM plane descriptor (hwcontext_drm.h): one plane of a layer, contained
/// within a single object.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AVDRMPlaneDescriptor {
    /// Index of the object containing this plane in the objects array of the
    /// enclosing frame descriptor.
    pub object_index: i32,
    /// Offset within that object of this plane (`ptrdiff_t`).
    pub offset: isize,
    /// Pitch (linesize) of this plane (`ptrdiff_t`).
    pub pitch: isize,
}

/// DRM layer descriptor (hwcontext_drm.h): a single layer within a frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AVDRMLayerDescriptor {
    /// Format of the layer (`DRM_FORMAT_*`).
    pub format: u32,
    /// Number of planes in the layer (must match the format).
    pub nb_planes: i32,
    /// Array of planes in this layer.
    pub planes: [AVDRMPlaneDescriptor; AV_DRM_MAX_PLANES],
}

/// DRM frame descriptor (hwcontext_drm.h): used as the data pointer for
/// `AV_PIX_FMT_DRM_PRIME` frames and by user-allocated frame pools.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AVDRMFrameDescriptor {
    /// Number of DRM objects making up this frame.
    pub nb_objects: i32,
    /// Array of objects making up the frame.
    pub objects: [AVDRMObjectDescriptor; AV_DRM_MAX_PLANES],
    /// Number of layers in the frame.
    pub nb_layers: i32,
    /// Array of layers in the frame.
    pub layers: [AVDRMLayerDescriptor; AV_DRM_MAX_PLANES],
}

impl AVDRMFrameDescriptor {
    /// Serialize the descriptor in its `#[repr(C)]` memory layout,
    /// little-endian (the x86-64 oracle's native order), including the C
    /// struct's alignment padding (`objects[]`/`layers[]` are 8-aligned, so
    /// 4 pad bytes follow `nb_objects`/`nb_layers`). Port helper for the
    /// oracle tests and the future FFI layer.
    #[must_use]
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(core::mem::size_of::<Self>());
        v.extend_from_slice(&self.nb_objects.to_le_bytes());
        v.extend_from_slice(&[0u8; 4]); // padding: objects[] is 8-aligned
        for o in &self.objects {
            v.extend_from_slice(&o.fd.to_le_bytes());
            v.extend_from_slice(&[0u8; 4]); // padding: size is 8-aligned
            v.extend_from_slice(&o.size.to_le_bytes());
            v.extend_from_slice(&o.format_modifier.to_le_bytes());
        }
        v.extend_from_slice(&self.nb_layers.to_le_bytes());
        v.extend_from_slice(&[0u8; 4]); // padding: layers[] is 8-aligned
        for l in &self.layers {
            v.extend_from_slice(&l.format.to_le_bytes());
            v.extend_from_slice(&l.nb_planes.to_le_bytes());
            for p in &l.planes {
                v.extend_from_slice(&p.object_index.to_le_bytes());
                v.extend_from_slice(&[0u8; 4]); // padding: offset is 8-aligned
                v.extend_from_slice(&p.offset.to_le_bytes());
                v.extend_from_slice(&p.pitch.to_le_bytes());
            }
        }
        debug_assert_eq!(v.len(), core::mem::size_of::<Self>());
        v
    }

    /// Inverse of [`AVDRMFrameDescriptor::to_le_bytes`]. Returns `None` when
    /// `bytes` is not exactly one descriptor long.
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != core::mem::size_of::<Self>() {
            return None;
        }
        let mut d = Self::default();
        let mut off = 0usize;
        let rd_i32 = |off: &mut usize| {
            let v = i32::from_le_bytes(bytes[*off..*off + 4].try_into().ok()?);
            *off += 4;
            Some(v)
        };
        let rd_u32 = |off: &mut usize| {
            let v = u32::from_le_bytes(bytes[*off..*off + 4].try_into().ok()?);
            *off += 4;
            Some(v)
        };
        let rd_usize = |off: &mut usize| {
            let v = usize::from_le_bytes(bytes[*off..*off + 8].try_into().ok()?);
            *off += 8;
            Some(v)
        };
        let rd_u64 = |off: &mut usize| {
            let v = u64::from_le_bytes(bytes[*off..*off + 8].try_into().ok()?);
            *off += 8;
            Some(v)
        };
        let rd_isize = |off: &mut usize| {
            let v = isize::from_le_bytes(bytes[*off..*off + 8].try_into().ok()?);
            *off += 8;
            Some(v)
        };
        d.nb_objects = rd_i32(&mut off)?;
        off += 4; // padding
        for o in &mut d.objects {
            o.fd = rd_i32(&mut off)?;
            off += 4; // padding
            o.size = rd_usize(&mut off)?;
            o.format_modifier = rd_u64(&mut off)?;
        }
        d.nb_layers = rd_i32(&mut off)?;
        off += 4; // padding
        for l in &mut d.layers {
            l.format = rd_u32(&mut off)?;
            l.nb_planes = rd_i32(&mut off)?;
            for p in &mut l.planes {
                p.object_index = rd_i32(&mut off)?;
                off += 4; // padding
                p.offset = rd_isize(&mut off)?;
                p.pitch = rd_isize(&mut off)?;
            }
        }
        debug_assert_eq!(off, bytes.len());
        Some(d)
    }
}

/// DRM device context (hwcontext_drm.h): allocated as
/// `AVHWDeviceContext.hwctx`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AVDRMDeviceContext {
    /// File descriptor of the DRM device (-1 when no device is required).
    pub fd: i32,
}

// ------------------------------------------------------ hwcontext.h types

/// `enum AVHWDeviceType` (hwcontext.h), sequential values.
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

/// `AVHWDeviceContext` (hwcontext.h): aggregates the hardware-specific
/// state. The C `void *hwctx` is modelled as the embedded
/// [`AVDRMDeviceContext`] (the only backend this file implements).
#[derive(Debug)]
pub struct AVHWDeviceContext {
    /// A class for logging (set by `av_hwdevice_ctx_alloc` upstream).
    pub av_class: Option<Arc<AVClass>>,
    /// The underlying API (`AV_HWDEVICE_TYPE_*`).
    pub type_: i32,
    /// Format-specific data (C: `void *hwctx`).
    pub hwctx: AVDRMDeviceContext,
    /// C `void (*free)(AVHWDeviceContext *ctx)`.
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// C `void *user_opaque`.
    pub user_opaque: Option<crate::buffer::AVBufferOpaque>,
}

impl Default for AVHWDeviceContext {
    fn default() -> Self {
        Self {
            av_class: None,
            type_: hwdevice_type::NONE,
            hwctx: AVDRMDeviceContext { fd: -1 },
            free: None,
            user_opaque: None,
        }
    }
}

/// `AVHWFramesContext` (hwcontext.h): describes a pool of hardware frames.
#[derive(Debug)]
pub struct AVHWFramesContext {
    /// A class for logging.
    pub av_class: Option<Arc<AVClass>>,
    /// Reference to the parent device context.
    pub device_ref: Option<AVBufferRef>,
    /// The parent device context (C pointer; modelled as a shared ref).
    pub device_ctx: Option<Arc<AVHWDeviceContext>>,
    /// Format-specific data (C: `void *hwctx`; DRM has no frames context).
    pub hwctx: Option<crate::buffer::AVBufferOpaque>,
    /// C `void (*free)(AVHWFramesContext *ctx)`.
    pub free: Option<fn(&mut AVHWFramesContext)>,
    /// C `void *user_opaque`.
    pub user_opaque: Option<crate::buffer::AVBufferOpaque>,
    /// Pool the frames are allocated from (`av_buffer_pool_get`).
    pub pool: Option<AVBufferPool>,
    /// Initial size of the frame pool.
    pub initial_pool_size: i32,
    /// The hardware pixel format identifying the surface type.
    pub format: i32,
    /// The software pixel format identifying the data layout.
    pub sw_format: i32,
    /// Allocated frame width.
    pub width: i32,
    /// Allocated frame height.
    pub height: i32,
}

impl Default for AVHWFramesContext {
    fn default() -> Self {
        Self {
            av_class: None,
            device_ref: None,
            device_ctx: None,
            hwctx: None,
            free: None,
            user_opaque: None,
            pool: None,
            initial_pool_size: 0,
            format: AV_PIX_FMT_NONE,
            sw_format: AV_PIX_FMT_NONE,
            width: 0,
            height: 0,
        }
    }
}

/// `AVHWFramesConstraints` (hwcontext.h): constraints on hardware frames.
/// Not used by the DRM backend; kept for `HWContextType` fidelity.
#[derive(Debug, Default)]
pub struct AVHWFramesConstraints {
    /// Possible `format` values, terminated by `AV_PIX_FMT_NONE`.
    pub valid_hw_formats: Option<Vec<i32>>,
    /// Possible `sw_format` values, terminated by `AV_PIX_FMT_NONE`.
    pub valid_sw_formats: Option<Vec<i32>>,
    pub min_width: i32,
    pub min_height: i32,
    pub max_width: i32,
    pub max_height: i32,
}

// --------------------------------------------- hwcontext_internal.h types

/// C `void (*unmap)(AVHWFramesContext *ctx, HWMapDescriptor *hwmap)`.
pub type UnmapFn = fn(&mut AVHWFramesContext, &mut HWMapDescriptor);

/// `HWContextType` (hwcontext_internal.h): the hardware-backend vtable.
#[derive(Debug)]
pub struct HWContextType {
    pub type_: i32,
    pub name: &'static str,
    /// Supported hardware pixel formats, terminated by `AV_PIX_FMT_NONE`.
    pub pix_fmts: &'static [i32],
    /// Size of the public device context (`AVHWDeviceContext.hwctx`).
    pub device_hwctx_size: usize,
    /// Size of the hardware-specific device configuration.
    pub device_hwconfig_size: usize,
    /// Size of the public frames context (`AVHWFramesContext.hwctx`).
    pub frames_hwctx_size: usize,
    pub device_create: Option<
        fn(&mut AVHWDeviceContext, &str, Option<&AVDictionary>, i32) -> i32,
    >,
    pub device_derive: Option<
        fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32,
    >,
    pub device_init: Option<fn(&mut AVHWDeviceContext) -> i32>,
    pub device_uninit: Option<fn(&mut AVHWDeviceContext)>,
    pub frames_get_constraints: Option<
        fn(&mut AVHWDeviceContext, Option<&dyn Any>, &mut AVHWFramesConstraints) -> i32,
    >,
    pub frames_init: Option<fn(&mut AVHWFramesContext) -> i32>,
    pub frames_uninit: Option<fn(&mut AVHWFramesContext)>,
    pub frames_get_buffer: Option<fn(&mut AVHWFramesContext, &mut AVFrame) -> i32>,
    pub transfer_buffer_alloc: Option<fn(Option<&AVBufferRef>, usize) -> Option<AVBufferRef>>,
    pub transfer_get_formats: Option<fn(&AVHWFramesContext, i32, &mut Option<Vec<i32>>) -> i32>,
    pub transfer_data_to: Option<fn(&AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32>,
    pub transfer_data_from: Option<fn(&AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32>,
    pub map_to: Option<fn(&AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32>,
    pub map_from: Option<fn(&AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32>,
    pub frames_derive_to: Option<fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32>,
    pub frames_derive_from: Option<fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32>,
}

/// `HWMapDescriptor` (hwcontext_internal.h): describes one frame mapping.
///
/// The C struct is the *data* of `dst->buf[0]` and its free callback
/// (`ff_hwframe_unmap`) runs the unmap. The port stores it in
/// `AVFrame.opaque` instead (the pixel image occupies `buf[0]`); the
/// [`Drop`] impl below is the port's `ff_hwframe_unmap`: it invokes the
/// unmap callback first, then releases the source frame and the
/// `hw_frames_ctx` reference, exactly like upstream.
#[derive(Debug)]
pub struct HWMapDescriptor {
    /// A reference to the original source of the mapping.
    pub source: Option<AVFrame>,
    /// A reference to the hardware frames context the mapping was made in.
    pub hw_frames_ctx: Option<AVBuffer>,
    /// Unmap function (C: `void (*unmap)(AVHWFramesContext *, HWMapDescriptor *)`).
    pub unmap: Option<UnmapFn>,
    /// Hardware-specific private data (the DRM backend: a `DRMMapping`).
    pub priv_: Option<Box<dyn Any + Send + Sync>>,
}

impl Drop for HWMapDescriptor {
    /// `ff_hwframe_unmap()` (hwcontext.c): `unmap(ctx, hwmap)` first, then
    /// `av_frame_free(&hwmap->source)`, `av_buffer_unref(&hwmap->hw_frames_ctx)`
    /// and `av_free(hwmap)` (the field drops).
    ///
    /// The C `ff_hwframe_unmap` receives the frames context that created the
    /// mapping as the buffer's opaque. The port's `HWMapDescriptor` does not
    /// carry it (it would need a lifetime or an `Arc` the C API does not
    /// have), so a default-constructed context is passed; `drm_unmap_frame`
    /// ignores the parameter.
    fn drop(&mut self) {
        if let Some(unmap) = self.unmap.take() {
            let mut ctx = AVHWFramesContext::default();
            unmap(&mut ctx, self);
        }
        // source / hw_frames_ctx / priv_ drop here.
    }
}

// ---------------------------------------------------------- DRMMapping

/// `DRMMapping` (hwcontext_drm.c): address and length of each mmap()ed
/// region, plus the port-specific mapping-image bookkeeping (see the module
/// docs).
///
/// Upstream this is a file-private struct; the port exposes it (fields are
/// public) so the oracle tests can inspect the mapping the same way the C
/// harness inspects `hwmap->priv`.
#[derive(Debug)]
pub struct DRMMapping {
    // --- upstream fields ---
    /// Number of mmap()ed regions.
    pub nb_regions: i32,
    /// `DMA_BUF_SYNC_*` flags for the mapping (0 without linux/dma-buf.h).
    pub sync_flags: i32,
    /// DRM object fd of each region.
    pub object: [i32; AV_DRM_MAX_PLANES],
    /// Mapped address of each region (C: `void *`; the port: the shared
    /// object handle, keeping the object alive like the kernel does).
    pub address: [Option<Arc<Vec<u8>>>; AV_DRM_MAX_PLANES],
    /// Length of each region.
    pub length: [usize; AV_DRM_MAX_PLANES],
    // --- port-specific fields (module docs) ---
    /// Start of each region in the concatenated mapping image.
    pub region_start: [usize; AV_DRM_MAX_PLANES],
    /// Whether the mapping was created with `AV_HWFRAME_MAP_WRITE` (enables
    /// the explicit write-back, see [`drm_mapping_write_back`]).
    pub writable: bool,
}

impl DRMMapping {
    /// `av_mallocz(sizeof(*map))` (zero-initialised).
    fn zeroed() -> Self {
        Self {
            nb_regions: 0,
            sync_flags: 0,
            object: [0; AV_DRM_MAX_PLANES],
            address: core::array::from_fn(|_| None),
            length: [0; AV_DRM_MAX_PLANES],
            region_start: [0; AV_DRM_MAX_PLANES],
            writable: false,
        }
    }
}

// ------------------------------------------------------------- registries

/// Process-wide DRM device store: synthetic fd -> open handle.
struct DrmDeviceStore {
    files: HashMap<i32, File>,
    next_fd: i32,
}

fn drm_device_store() -> &'static Mutex<DrmDeviceStore> {
    static STORE: OnceLock<Mutex<DrmDeviceStore>> = OnceLock::new();
    STORE.get_or_init(|| {
        Mutex::new(DrmDeviceStore {
            files: HashMap::new(),
            next_fd: DRM_FD_BASE,
        })
    })
}

/// `open()` + fd allocation: keep the handle, return the synthetic fd.
fn drm_device_open(file: File) -> i32 {
    let mut store = drm_device_store()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fd = store.next_fd;
    store.next_fd = store.next_fd.wrapping_add(1);
    store.files.insert(fd, file);
    fd
}

/// `close(fd)`: drop the handle (the OS closes it).
fn drm_device_close(fd: i32) {
    let mut store = drm_device_store()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    store.files.remove(&fd);
}

/// Process-wide DRM object store: synthetic PRIME fd -> object bytes.
struct DrmObjectStore {
    objects: HashMap<i32, Arc<Vec<u8>>>,
    next_fd: i32,
}

fn drm_object_store() -> &'static Mutex<DrmObjectStore> {
    static STORE: OnceLock<Mutex<DrmObjectStore>> = OnceLock::new();
    STORE.get_or_init(|| {
        Mutex::new(DrmObjectStore {
            objects: HashMap::new(),
            next_fd: DRM_FD_BASE,
        })
    })
}

/// Register a DRM object (its PRIME bytes) and return a synthetic fd usable
/// in an [`AVDRMFrameDescriptor`]. Port extension: upstream obtains PRIME
/// fds from the kernel (`drmPrimeHandleToFD` or a decoder); safe Rust cannot
/// create them, so tests and users register the object bytes directly.
///
/// The returned fd is never a real OS fd; it is only meaningful to this
/// module's mapping functions.
pub fn drm_object_register(data: Vec<u8>) -> i32 {
    let mut store = drm_object_store()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fd = store.next_fd;
    store.next_fd = store.next_fd.wrapping_add(1);
    store.objects.insert(fd, Arc::new(data));
    fd
}

/// Release a registered DRM object (the fd becomes invalid for mapping).
pub fn drm_object_unregister(fd: i32) {
    let mut store = drm_object_store()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    store.objects.remove(&fd);
}

/// Look up a DRM object (`mmap`'s fd argument).
fn drm_object_get(fd: i32) -> Option<Arc<Vec<u8>>> {
    let store = drm_object_store()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    store.objects.get(&fd).cloned()
}

/// `drmVersion` (drm.h): the fields upstream logs. `date`/`desc` are
/// dropped (see the module docs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrmVersion {
    /// Driver name.
    pub name: String,
    pub version_major: i32,
    pub version_minor: i32,
    pub version_patchlevel: i32,
}

/// libdrm `drmGetVersion()` probe (see the module docs). Installed by tests;
/// the default (`None`) models a libdrm-less build / non-DRM device.
fn drm_version_probe() -> &'static Mutex<Option<fn(i32) -> Option<DrmVersion>>> {
    static PROBE: OnceLock<Mutex<Option<fn(i32) -> Option<DrmVersion>>>> = OnceLock::new();
    PROBE.get_or_init(|| Mutex::new(None))
}

/// Install the process-wide `drmGetVersion()` probe (`None` restores the
/// default "not a DRM device" behaviour). Test hook; see the module docs.
pub fn drm_set_version_probe(probe: Option<fn(i32) -> Option<DrmVersion>>) {
    *drm_version_probe()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = probe;
}

/// `drmGetVersion(fd)`.
fn drm_get_version(fd: i32) -> Option<DrmVersion> {
    let probe = drm_version_probe()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    probe.and_then(|p| p(fd))
}

// ----------------------------------------------------------- C functions

/// `static void drm_device_free(AVHWDeviceContext *hwdev)`.
pub fn drm_device_free(hwdev: &mut AVHWDeviceContext) {
    let hwctx = &hwdev.hwctx;
    // C: close(hwctx->fd);
    drm_device_close(hwctx.fd);
}

/// `static int drm_device_create(AVHWDeviceContext *hwdev, const char *device,
/// AVDictionary *opts, int flags)`.
pub fn drm_device_create(
    hwdev: &mut AVHWDeviceContext,
    device: &str,
    _opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    let hwctx = &mut hwdev.hwctx;

    // C: hwctx->fd = open(device, O_RDWR);
    hwctx.fd = -1;
    let file = match OpenOptions::new().read(true).write(true).open(device) {
        Ok(file) => file,
        Err(e) => return averror(from_io_error(&e)),
    };
    hwctx.fd = drm_device_open(file);

    // C: version = drmGetVersion(hwctx->fd);
    let Some(version) = drm_get_version(hwctx.fd) else {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to get version information from {}: probably not a DRM device?\n",
                device
            ),
        );
        // C: close(hwctx->fd); return AVERROR(EINVAL);
        drm_device_close(hwctx.fd);
        return averror(EINVAL);
    };

    // C: av_log(hwdev, AV_LOG_VERBOSE, "Opened DRM device %s: driver %s "
    //    "version %d.%d.%d.\n", ...);
    av_log(
        None,
        AV_LOG_VERBOSE,
        &format!(
            "Opened DRM device {}: driver {} version {}.{}.{}.\n",
            device, version.name, version.version_major, version.version_minor, version.version_patchlevel
        ),
    );

    // C: drmFreeVersion(version); — the probe owns the version; dropping it
    // models the free.
    drop(version);

    // C: hwdev->free = &drm_device_free;
    hwdev.free = Some(drm_device_free);

    0
}

/// `static int drm_get_buffer(AVHWFramesContext *hwfc, AVFrame *frame)`.
pub fn drm_get_buffer(hwfc: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    // C: frame->buf[0] = av_buffer_pool_get(hwfc->pool);
    // The port's AVFrame.buf holds the frame crate's AVBuffer, so the pool
    // buffer's bytes are copied into it (see the module docs). Upstream
    // av_hwframe_get_buffer() guarantees pool != NULL before calling
    // frames_get_buffer; a missing pool is modelled as ENOMEM.
    let Some(pool) = hwfc.pool.as_ref() else {
        return averror(ENOMEM);
    };
    let Some(buf) = av_buffer_pool_get(pool) else {
        return averror(ENOMEM);
    };
    frame.buf[0] = Some(AVBuffer::from_bytes(buf.data()));
    // C: frame->data[0] = (uint8_t*)frame->buf[0]->data;
    frame.data_offset[0] = 0;
    frame.format = AV_PIX_FMT_DRM_PRIME;
    frame.width = hwfc.width;
    frame.height = hwfc.height;
    0
}

/// `static void drm_unmap_frame(AVHWFramesContext *hwfc, HWMapDescriptor *hwmap)`.
pub fn drm_unmap_frame(_hwfc: &mut AVHWFramesContext, hwmap: &mut HWMapDescriptor) {
    // C: DRMMapping *map = hwmap->priv;
    // C: for (i = 0; i < map->nb_regions; i++) {
    // C:     struct dma_buf_sync sync = { .flags = DMA_BUF_SYNC_END | map->sync_flags };
    // C:     ioctl(map->object[i], DMA_BUF_IOCTL_SYNC, &sync);
    // C:     munmap(map->address[i], map->length[i]);
    // C: }
    // C: av_free(map);
    //
    // The port models the ioctl as a no-op and munmap as releasing the
    // region handle; dropping the DRMMapping releases every region Arc.
    let mut priv_ = hwmap.priv_.take();
    if let Some(p) = priv_.as_mut() {
        if let Some(map) = p.downcast_mut::<DRMMapping>() {
            for i in 0..map.nb_regions.clamp(0, AV_DRM_MAX_PLANES as i32) as usize {
                // C: struct dma_buf_sync sync = { .flags = DMA_BUF_SYNC_END |
                // C: map->sync_flags }; ioctl(map->object[i],
                // C: DMA_BUF_IOCTL_SYNC, &sync);  — no-op in the port.
                let _ = DMA_BUF_SYNC_END | map.sync_flags;
                // munmap(map->address[i], map->length[i]);
                map.address[i] = None;
            }
        }
    }
    // priv_ (the DRMMapping) drops here: av_free(map).
}

/// `static int drm_map_frame(AVHWFramesContext *hwfc, AVFrame *dst,
/// const AVFrame *src, int flags)`.
pub fn drm_map_frame(
    _hwfc: &AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    // C: const AVDRMFrameDescriptor *desc = (AVDRMFrameDescriptor*)src->data[0];
    //
    // The C API passes the descriptor as the frame's raw data[0] pointer.
    // The port's AVFrame has no raw data pointers, so the descriptor is
    // carried either in src.opaque (AVOpaque, the explicit form) or, like
    // upstream's user-allocated frame pools, as the bytes of src.buf[0]
    // ("allocating in AVHWFramesContext.pool must return AVBufferRefs which
    // contain an object of this type").
    let desc = if let Some(d) = src.opaque.get::<AVDRMFrameDescriptor>() {
        *d
    } else if let Some(buf) = src.buf[0].as_ref() {
        let bytes = buf.as_slice();
        if bytes.len() < core::mem::size_of::<AVDRMFrameDescriptor>() {
            return averror(EINVAL);
        }
        match AVDRMFrameDescriptor::from_le_bytes(
            &bytes[..core::mem::size_of::<AVDRMFrameDescriptor>()],
        ) {
            Some(d) => d,
            None => return averror(EINVAL),
        }
    } else {
        return averror(EINVAL);
    };

    // C: DRMMapping *map; int err, i, p, plane; int mmap_prot; void *addr;
    // C: map = av_mallocz(sizeof(*map));
    let Some(_map_alloc) = av_mallocz(core::mem::size_of::<DRMMapping>()) else {
        return averror(ENOMEM);
    };
    let mut map = DRMMapping::zeroed();

    // C: mmap_prot = 0;
    // C: if (flags & AV_HWFRAME_MAP_READ) mmap_prot |= PROT_READ;
    // C: if (flags & AV_HWFRAME_MAP_WRITE) mmap_prot |= PROT_WRITE;
    let mut mmap_prot = 0i32;
    if flags & AV_HWFRAME_MAP_READ != 0 {
        mmap_prot |= PROT_READ;
    }
    if flags & AV_HWFRAME_MAP_WRITE != 0 {
        mmap_prot |= PROT_WRITE;
    }
    // The port's object store does not model mmap() permissions (there is no
    // real mapping); the flag math is kept bit-exact for the oracle.
    let _ = mmap_prot;

    // C (HAVE_LINUX_DMA_BUF_H):
    // C: if (flags & AV_HWFRAME_MAP_READ) map->sync_flags |= DMA_BUF_SYNC_READ;
    // C: if (flags & AV_HWFRAME_MAP_WRITE) map->sync_flags |= DMA_BUF_SYNC_WRITE;
    // C: sync_start.flags = DMA_BUF_SYNC_START | map->sync_flags;
    if flags & AV_HWFRAME_MAP_READ != 0 {
        map.sync_flags |= DMA_BUF_SYNC_READ;
    }
    if flags & AV_HWFRAME_MAP_WRITE != 0 {
        map.sync_flags |= DMA_BUF_SYNC_WRITE;
    }
    let sync_start_flags = DMA_BUF_SYNC_START | map.sync_flags;

    // C: av_assert0(desc->nb_objects <= AV_DRM_MAX_PLANES);
    if desc.nb_objects > AV_DRM_MAX_PLANES as i32 {
        return averror(EINVAL);
    }

    // C: for (i = 0; i < desc->nb_objects; i++) { addr = mmap(...); ... }
    let mut total_length: usize = 0;
    let mut err = 0i32;
    let mut failed = false;
    for i in 0..desc.nb_objects.max(0) as usize {
        let object = desc.objects[i];
        // C: addr = mmap(NULL, desc->objects[i].size, mmap_prot, MAP_SHARED,
        // C:            desc->objects[i].fd, 0);
        let Some(object_data) = drm_object_get(object.fd) else {
            // C: err = AVERROR(errno); av_log(hwfc, AV_LOG_ERROR, "Failed to
            // C: map DRM object %d to memory: %d.\n", desc->objects[i].fd, errno);
            err = averror(EBADF);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Failed to map DRM object {} to memory: {}.\n",
                    object.fd, EBADF
                ),
            );
            failed = true;
            break;
        };
        // C: map->address[i] = addr; map->length[i] = desc->objects[i].size;
        // C: map->object[i] = desc->objects[i].fd;
        map.address[i] = Some(Arc::clone(&object_data));
        map.length[i] = object.size;
        map.object[i] = object.fd;
        map.region_start[i] = total_length;
        total_length = total_length.saturating_add(object.size);

        // C (HAVE_LINUX_DMA_BUF_H): ioctl(desc->objects[i].fd,
        // C: DMA_BUF_IOCTL_SYNC, &sync_start); — no-op in the port.
        let _ = sync_start_flags;
    }
    if failed {
        // C: goto fail; — munmap the regions mapped so far, av_free(map).
        for i in 0..desc.nb_objects.max(0) as usize {
            if map.address[i].is_some() {
                // C: munmap(map->address[i], map->length[i]);
                map.address[i] = None;
            }
        }
        return err;
    }
    // C: map->nb_regions = i;
    map.nb_regions = desc.nb_objects.max(0);

    // C: plane = 0;
    // C: for (i = 0; i < desc->nb_layers; i++) { ... for (p = 0; p < layer->nb_planes; p++) { ... } }
    // C: av_assert0(plane <= AV_DRM_MAX_PLANES);
    //
    // The port builds the concatenated mapping image (module docs) and
    // points the planes into it. Bounds-check every descriptor index: the C
    // code reads/writes out of bounds on malformed descriptors.
    // C: mmap would fail with ENOMEM for an oversized object; the port
    // models the allocation failure instead of aborting.
    let mut image = Vec::new();
    if image.try_reserve_exact(total_length).is_err() {
        for i in 0..map.nb_regions.max(0) as usize {
            map.address[i] = None;
        }
        return averror(ENOMEM);
    }
    image.resize(total_length, 0);
    for i in 0..map.nb_regions.max(0) as usize {
        let start = map.region_start[i];
        let len = map.length[i];
        if let Some(object_data) = map.address[i].as_ref() {
            let n = object_data.len().min(len);
            image[start..start + n].copy_from_slice(&object_data[..n]);
        }
    }

    let mut plane = 0i32;
    let mut plane_err = 0i32;
    'layers: for i in 0..desc.nb_layers.max(0) as usize {
        if i >= AV_DRM_MAX_PLANES {
            // C reads desc->layers[i] out of bounds.
            plane_err = averror(EINVAL);
            break;
        }
        let layer = desc.layers[i];
        if layer.nb_planes > AV_DRM_MAX_PLANES as i32 {
            // C reads layer->planes[p] out of bounds.
            plane_err = averror(EINVAL);
            break;
        }
        for p in 0..layer.nb_planes.max(0) as usize {
            let pd = layer.planes[p];
            let object_index = pd.object_index;
            if object_index < 0 || object_index as usize >= map.nb_regions.max(0) as usize {
                // C reads map->address[object_index] out of bounds.
                plane_err = averror(EINVAL);
                break 'layers;
            }
            if plane < 0 || plane as usize >= AV_NUM_DATA_POINTERS {
                // C writes dst->data[plane] out of bounds.
                plane_err = averror(EINVAL);
                break 'layers;
            }
            // C: dst->data[plane] = (uint8_t*)map->address[layer->planes[p].object_index]
            // C:                  + layer->planes[p].offset;
            let start = map.region_start[object_index as usize];
            let offset = pd.offset;
            let data_offset = if offset >= 0 {
                start.saturating_add(offset.unsigned_abs())
            } else {
                start.saturating_sub(offset.unsigned_abs())
            };
            dst.data_offset[plane as usize] = data_offset;
            // C: dst->linesize[plane] = layer->planes[p].pitch;
            dst.linesize[plane as usize] = pd.pitch as i32;
            plane += 1;
        }
    }
    if plane_err != 0 {
        // Release the mapping image and the region handles.
        for i in 0..map.nb_regions.max(0) as usize {
            map.address[i] = None;
        }
        return plane_err;
    }
    // C: av_assert0(plane <= AV_DRM_MAX_PLANES);
    if plane > AV_DRM_MAX_PLANES as i32 {
        for i in 0..map.nb_regions.max(0) as usize {
            map.address[i] = None;
        }
        return averror(EINVAL);
    }

    // C: dst->width  = src->width; dst->height = src->height;
    dst.width = src.width;
    dst.height = src.height;

    // C: err = ff_hwframe_map_create(src->hw_frames_ctx, dst, src,
    // C:                            &drm_unmap_frame, map);
    // The port: the HWMapDescriptor (carrying the DRMMapping) lives in
    // dst.opaque; the mapping image is installed as dst.buf[0] only on
    // success (upstream sets dst->buf[0] inside ff_hwframe_map_create, so a
    // failure leaves it unset).
    map.writable = flags & AV_HWFRAME_MAP_WRITE != 0;
    let err = ff_hwframe_map_create(
        src.hw_frames_ctx.as_ref(),
        dst,
        src,
        Some(drm_unmap_frame),
        Some(Box::new(map)),
    );
    if err < 0 {
        // C: goto fail; — munmap the regions, av_free(map). The Box argument
        // was already consumed by ff_hwframe_map_create, whose early return
        // drops it (releasing the region handles).
        return err;
    }
    dst.buf[0] = Some(AVBuffer::from_arc(Arc::new(image)));
    0
}

/// `static int drm_transfer_get_formats(AVHWFramesContext *ctx,
/// enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub fn drm_transfer_get_formats(
    ctx: &AVHWFramesContext,
    _dir: i32,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    // C: pix_fmts = av_malloc_array(2, sizeof(*pix_fmts));
    let Some(_alloc) = av_malloc_array(2, core::mem::size_of::<i32>()) else {
        return averror(ENOMEM);
    };
    // C: pix_fmts[0] = ctx->sw_format; pix_fmts[1] = AV_PIX_FMT_NONE;
    let mut pix_fmts = Vec::with_capacity(2);
    pix_fmts.push(ctx.sw_format);
    pix_fmts.push(AV_PIX_FMT_NONE);
    // C: *formats = pix_fmts; return 0;
    *formats = Some(pix_fmts);
    0
}

/// `static int drm_transfer_data_from(AVHWFramesContext *hwfc, AVFrame *dst,
/// const AVFrame *src)`.
pub fn drm_transfer_data_from(
    hwfc: &AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    // C: if (dst->width > hwfc->width || dst->height > hwfc->height)
    // C:     return AVERROR(EINVAL);
    if dst.width > hwfc.width || dst.height > hwfc.height {
        return averror(EINVAL);
    }

    // C: map = av_frame_alloc(); if (!map) return AVERROR(ENOMEM);
    let mut map = av_frame_alloc();
    // C: map->format = dst->format;
    map.format = dst.format;

    // C: err = drm_map_frame(hwfc, map, src, AV_HWFRAME_MAP_READ);
    let mut err = drm_map_frame(hwfc, &mut map, src, AV_HWFRAME_MAP_READ);
    if err == 0 {
        // C: map->width = dst->width; map->height = dst->height;
        map.width = dst.width;
        map.height = dst.height;
        // C: err = av_frame_copy(dst, map);
        err = av_frame_copy(dst, &map);
    }
    // C: err = 0;  fail: av_frame_free(&map); return err;
    let mut map_opt = Some(map);
    av_frame_free(&mut map_opt);
    err
}

/// `static int drm_transfer_data_to(AVHWFramesContext *hwfc, AVFrame *dst,
/// const AVFrame *src)`.
pub fn drm_transfer_data_to(
    hwfc: &AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    // C: if (src->width > hwfc->width || src->height > hwfc->height)
    // C:     return AVERROR(EINVAL);
    if src.width > hwfc.width || src.height > hwfc.height {
        return averror(EINVAL);
    }

    // C: map = av_frame_alloc(); if (!map) return AVERROR(ENOMEM);
    let mut map = av_frame_alloc();
    // C: map->format = src->format;
    map.format = src.format;

    // C: err = drm_map_frame(hwfc, map, dst, AV_HWFRAME_MAP_WRITE |
    // C:                                    AV_HWFRAME_MAP_OVERWRITE);
    let mut err = drm_map_frame(
        hwfc,
        &mut map,
        dst,
        AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE,
    );
    if err == 0 {
        // C: map->width = src->width; map->height = src->height;
        map.width = src.width;
        map.height = src.height;
        // C: err = av_frame_copy(map, src);
        err = av_frame_copy(&mut map, src);
        if err == 0 {
            // Port (see module docs): upstream MAP_SHARED makes the writes
            // visible at munmap; the port materialises them here, before
            // the mapping is released.
            err = drm_mapping_write_back(&map);
        }
    }
    // C: err = 0;  fail: av_frame_free(&map); return err;
    let mut map_opt = Some(map);
    av_frame_free(&mut map_opt);
    err
}

/// `static int drm_map_from(AVHWFramesContext *hwfc, AVFrame *dst,
/// const AVFrame *src, int flags)`.
pub fn drm_map_from(
    hwfc: &AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    // C: if (dst->format == AV_PIX_FMT_NONE) dst->format = hwfc->sw_format;
    // C: else if (hwfc->sw_format != dst->format) return AVERROR(ENOSYS);
    if dst.format == AV_PIX_FMT_NONE {
        dst.format = hwfc.sw_format;
    } else if hwfc.sw_format != dst.format {
        return averror(ENOSYS);
    }

    // C: err = drm_map_frame(hwfc, dst, src, flags);
    let err = drm_map_frame(hwfc, dst, src, flags);
    if err != 0 {
        return err;
    }

    // C: err = av_frame_copy_props(dst, src);
    //
    // The port keeps the HWMapDescriptor in dst->opaque (C: the data of
    // dst->buf[0]); av_frame_copy_props copies src->opaque onto dst->opaque
    // and would clobber it. Save/restore the descriptor around the property
    // copy (documented divergence: in C dst->opaque ends up as src->opaque,
    // in the port it is the mapping descriptor).
    let hwmap = dst.opaque.clone();
    let err = av_frame_copy_props(dst, src);
    if err != 0 {
        return err;
    }
    dst.opaque = hwmap;
    0
}

/// Port of `ff_hwframe_map_create()` (hwcontext.c), the helper
/// `drm_map_frame` calls. The C version allocates the `HWMapDescriptor`,
/// refs the source frame and the frames context, and installs the descriptor
/// as `dst->buf[0]` with `ff_hwframe_unmap` as its free callback. The port
/// stores the descriptor in `dst.opaque` (the pixel image is `dst.buf[0]`,
/// see the module docs) and models the reference counting with `Arc`/`clone`.
fn ff_hwframe_map_create(
    hwframe_ref: Option<&AVBuffer>,
    dst: &mut AVFrame,
    src: &AVFrame,
    unmap: Option<UnmapFn>,
    priv_: Option<Box<dyn Any + Send + Sync>>,
) -> i32 {
    // C: hwmap = av_mallocz(sizeof(*hwmap));
    let Some(_hwmap_alloc) = av_mallocz(core::mem::size_of::<HWMapDescriptor>()) else {
        return averror(ENOMEM);
    };
    let mut hwmap = HWMapDescriptor {
        source: None,
        hw_frames_ctx: None,
        unmap,
        priv_,
    };

    // C: hwmap->source = av_frame_alloc(); ret = av_frame_ref(hwmap->source, src);
    let mut source = av_frame_alloc();
    let ret = av_frame_ref(&mut source, src);
    if ret < 0 {
        // C: goto fail; (frees hwmap)
        return ret;
    }
    hwmap.source = Some(source);

    // C: hwmap->hw_frames_ctx = av_buffer_ref(hwframe_ref);
    hwmap.hw_frames_ctx = hwframe_ref.cloned();

    // C: dst->buf[0] = av_buffer_create((uint8_t*)hwmap, sizeof(*hwmap),
    // C:                               &ff_hwframe_unmap, ctx, 0);
    // Port: the descriptor's Drop impl is ff_hwframe_unmap; it lives in
    // dst.opaque.
    dst.opaque = AVOpaque::new(hwmap);
    0
}

// ------------------------------------------------------- port extensions

/// Copy a writable mapping's image regions back into the DRM object store.
///
/// This is the port's substitute for `MAP_SHARED` write visibility (see the
/// module docs): [`drm_transfer_data_to`] calls it automatically before
/// releasing the mapping; raw [`drm_map_frame`] users must call it before
/// dropping the mapped frame. Returns 0 on success, `AVERROR(EINVAL)` when
/// `frame` is not a DRM mapping (or the image is inconsistent).
pub fn drm_mapping_write_back(frame: &AVFrame) -> i32 {
    let Some(hwmap) = frame.opaque.get::<HWMapDescriptor>() else {
        return averror(EINVAL);
    };
    let Some(map) = hwmap
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<DRMMapping>())
    else {
        return averror(EINVAL);
    };
    if !map.writable {
        return 0;
    }
    let Some(image) = frame.buf[0].as_ref() else {
        return averror(EINVAL);
    };
    let bytes = image.as_slice();
    let mut store = drm_object_store()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for i in 0..map.nb_regions.clamp(0, AV_DRM_MAX_PLANES as i32) as usize {
        let start = map.region_start[i];
        let len = map.length[i];
        if start.saturating_add(len) > bytes.len() {
            return averror(EINVAL);
        }
        let Some(object) = store.objects.get_mut(&map.object[i]) else {
            return averror(EINVAL);
        };
        let v = Arc::make_mut(object);
        v[start..start + len].copy_from_slice(&bytes[start..start + len]);
    }
    0
}

// ------------------------------------------------------------- vtable

/// `const HWContextType ff_hwcontext_type_drm` (hwcontext_drm.c).
#[allow(non_upper_case_globals)] // the C symbol name is part of the API
pub const ff_hwcontext_type_drm: HWContextType = HWContextType {
    type_: AV_HWDEVICE_TYPE_DRM,
    name: "DRM",
    pix_fmts: &[AV_PIX_FMT_DRM_PRIME, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<AVDRMDeviceContext>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: 0,
    device_create: Some(drm_device_create),
    device_derive: None,
    device_init: None,
    device_uninit: None,
    frames_get_constraints: None,
    frames_init: None,
    frames_uninit: None,
    frames_get_buffer: Some(drm_get_buffer),
    transfer_buffer_alloc: None,
    transfer_get_formats: Some(drm_transfer_get_formats),
    transfer_data_to: Some(drm_transfer_data_to),
    transfer_data_from: Some(drm_transfer_data_from),
    map_to: None,
    map_from: Some(drm_map_from),
    frames_derive_to: None,
    frames_derive_from: None,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::{av_buffer_pool_init, av_buffer_pool_uninit};
    use crate::mem::{av_max_alloc, av_max_alloc_get};
    use std::sync::Mutex;

    /// The global stores/probe are process-wide; serialize the tests that
    /// touch them (like mem.rs does for av_max_alloc).
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn with_probe<T>(probe: fn(i32) -> Option<DrmVersion>, f: impl FnOnce() -> T) -> T {
        drm_set_version_probe(Some(probe));
        let r = f();
        drm_set_version_probe(None);
        r
    }

    fn fake_version(_fd: i32) -> Option<DrmVersion> {
        Some(DrmVersion {
            name: "i915".to_string(),
            version_major: 4,
            version_minor: 6,
            version_patchlevel: 0,
        })
    }

    #[test]
    fn layout_matches_c_oracle() {
        // gcc x86-64 oracle of the real hwcontext_drm.h (see the oracle
        // test): sizes/offsets in hex.
        assert_eq!(core::mem::size_of::<AVDRMObjectDescriptor>(), 0x18);
        assert_eq!(core::mem::align_of::<AVDRMObjectDescriptor>(), 8);
        assert_eq!(core::mem::offset_of!(AVDRMObjectDescriptor, fd), 0);
        assert_eq!(core::mem::offset_of!(AVDRMObjectDescriptor, size), 8);
        assert_eq!(core::mem::offset_of!(AVDRMObjectDescriptor, format_modifier), 0x10);
        assert_eq!(core::mem::size_of::<AVDRMPlaneDescriptor>(), 0x18);
        assert_eq!(core::mem::offset_of!(AVDRMPlaneDescriptor, object_index), 0);
        assert_eq!(core::mem::offset_of!(AVDRMPlaneDescriptor, offset), 8);
        assert_eq!(core::mem::offset_of!(AVDRMPlaneDescriptor, pitch), 0x10);
        assert_eq!(core::mem::size_of::<AVDRMLayerDescriptor>(), 0x68);
        assert_eq!(core::mem::offset_of!(AVDRMLayerDescriptor, format), 0);
        assert_eq!(core::mem::offset_of!(AVDRMLayerDescriptor, nb_planes), 4);
        assert_eq!(core::mem::offset_of!(AVDRMLayerDescriptor, planes), 8);
        assert_eq!(core::mem::size_of::<AVDRMFrameDescriptor>(), 0x210);
        assert_eq!(core::mem::offset_of!(AVDRMFrameDescriptor, nb_objects), 0);
        assert_eq!(core::mem::offset_of!(AVDRMFrameDescriptor, objects), 8);
        assert_eq!(core::mem::offset_of!(AVDRMFrameDescriptor, nb_layers), 0x68);
        assert_eq!(core::mem::offset_of!(AVDRMFrameDescriptor, layers), 0x70);
        assert_eq!(core::mem::size_of::<AVDRMDeviceContext>(), 4);
        assert_eq!(core::mem::offset_of!(AVDRMDeviceContext, fd), 0);
        assert_eq!(AV_DRM_MAX_PLANES, 4);
    }

    #[test]
    fn descriptor_serialization_round_trip() {
        let mut d = AVDRMFrameDescriptor::default();
        d.nb_objects = 2;
        d.objects[0] = AVDRMObjectDescriptor { fd: 10, size: 0x2000, format_modifier: 0 };
        d.objects[1] = AVDRMObjectDescriptor { fd: 11, size: 0x1000, format_modifier: u64::MAX };
        d.nb_layers = 1;
        d.layers[0].format = 0x34325955;
        d.layers[0].nb_planes = 3;
        d.layers[0].planes[0] = AVDRMPlaneDescriptor { object_index: 0, offset: 0, pitch: 0x100 };
        d.layers[0].planes[1] = AVDRMPlaneDescriptor { object_index: 0, offset: 0x1000, pitch: 0x80 };
        d.layers[0].planes[2] = AVDRMPlaneDescriptor { object_index: 1, offset: 0, pitch: 0x80 };
        let bytes = d.to_le_bytes();
        assert_eq!(bytes.len(), 0x210);
        assert_eq!(AVDRMFrameDescriptor::from_le_bytes(&bytes), Some(d));
        assert_eq!(AVDRMFrameDescriptor::from_le_bytes(&bytes[..0x20f]), None);
        let mut too_long = bytes.clone();
        too_long.push(0);
        assert_eq!(AVDRMFrameDescriptor::from_le_bytes(&too_long), None);
    }

    #[test]
    fn vtable_matches_c_oracle() {
        let t = &ff_hwcontext_type_drm;
        assert_eq!(t.type_, AV_HWDEVICE_TYPE_DRM);
        assert_eq!(t.name, "DRM");
        assert_eq!(t.device_hwctx_size, 4);
        assert_eq!(t.device_hwconfig_size, 0);
        assert_eq!(t.frames_hwctx_size, 0);
        assert!(t.device_create.is_some());
        assert!(t.device_derive.is_none());
        assert!(t.device_init.is_none());
        assert!(t.device_uninit.is_none());
        assert!(t.frames_get_constraints.is_none());
        assert!(t.frames_init.is_none());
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
        assert_eq!(t.pix_fmts, &[AV_PIX_FMT_DRM_PRIME, AV_PIX_FMT_NONE]);
    }

    #[test]
    fn device_create_open_failure() {
        let _g = lock();
        let mut hwdev = AVHWDeviceContext::default();
        let ret = drm_device_create(&mut hwdev, "C:\\nonexistent-drm-device", None, 0);
        // AVERROR(ENOENT) = -2
        assert_eq!(ret, averror(2));
        assert_eq!(hwdev.hwctx.fd, -1);
        assert!(hwdev.free.is_none());
    }

    #[test]
    fn device_create_without_probe_is_einval() {
        let _g = lock();
        drm_set_version_probe(None);
        let dir = std::env::temp_dir();
        let path = dir.join("rustmpeg_drm_not_a_device.txt");
        std::fs::write(&path, b"x").unwrap();
        let mut hwdev = AVHWDeviceContext::default();
        let ret = drm_device_create(&mut hwdev, path.to_str().unwrap(), None, 0);
        assert_eq!(ret, averror(EINVAL));
        // The fd was assigned (then closed); the C code leaves hwctx->fd set.
        assert!(hwdev.hwctx.fd >= DRM_FD_BASE);
        assert!(hwdev.free.is_none());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn device_create_success_and_free() {
        let _g = lock();
        let dir = std::env::temp_dir();
        let path = dir.join("rustmpeg_drm_device.txt");
        std::fs::write(&path, b"x").unwrap();
        let ret = with_probe(fake_version, || {
            let mut hwdev = AVHWDeviceContext::default();
            let r = drm_device_create(&mut hwdev, path.to_str().unwrap(), None, 0);
            assert_eq!(r, 0);
            assert!(hwdev.hwctx.fd >= DRM_FD_BASE);
            assert_eq!(
                hwdev.free,
                Some(drm_device_free as fn(&mut AVHWDeviceContext))
            );
            let fd = hwdev.hwctx.fd;
            drm_device_free(&mut hwdev);
            fd
        });
        // After close the fd is no longer registered: opening the same path
        // again must hand out a fresh fd (the registry no longer holds it).
        let mut hwdev2 = AVHWDeviceContext::default();
        let _ = with_probe(fake_version, || {
            assert_eq!(drm_device_create(&mut hwdev2, path.to_str().unwrap(), None, 0), 0);
            0
        });
        assert_ne!(hwdev2.hwctx.fd, ret);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn get_buffer_from_pool() {
        let _g = lock();
        let mut hwfc = AVHWFramesContext::default();
        hwfc.pool = av_buffer_pool_init(0x100, None);
        hwfc.width = 64;
        hwfc.height = 32;
        let mut frame = AVFrame::new();
        let ret = drm_get_buffer(&mut hwfc, &mut frame);
        assert_eq!(ret, 0);
        let buf = frame.buf[0].as_ref().expect("buf[0]");
        assert_eq!(buf.len(), 0x100);
        assert!(buf.as_slice().iter().all(|&b| b == 0));
        assert_eq!(frame.data_offset[0], 0);
        assert_eq!(frame.format, AV_PIX_FMT_DRM_PRIME);
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 32);
        let mut pool = hwfc.pool.take();
        av_buffer_pool_uninit(&mut pool);
    }

    #[test]
    fn get_buffer_without_pool_is_enomem() {
        let mut hwfc = AVHWFramesContext::default();
        let mut frame = AVFrame::new();
        assert_eq!(drm_get_buffer(&mut hwfc, &mut frame), averror(ENOMEM));
        assert!(frame.buf[0].is_none());
    }

    #[test]
    fn transfer_get_formats_list() {
        let mut hwfc = AVHWFramesContext::default();
        hwfc.sw_format = 0; // AV_PIX_FMT_YUV420P
        let mut formats: Option<Vec<i32>> = None;
        let ret = drm_transfer_get_formats(&hwfc, AV_HWFRAME_TRANSFER_DIRECTION_FROM, &mut formats);
        assert_eq!(ret, 0);
        assert_eq!(formats, Some(vec![0, AV_PIX_FMT_NONE]));
        // ENOMEM path
        let old = av_max_alloc_get();
        av_max_alloc(4);
        let mut formats2: Option<Vec<i32>> = None;
        assert_eq!(
            drm_transfer_get_formats(&hwfc, AV_HWFRAME_TRANSFER_DIRECTION_TO, &mut formats2),
            averror(ENOMEM)
        );
        av_max_alloc(old);
    }

    /// Build a two-object descriptor and register the objects.
    fn setup_objects() -> (AVDRMFrameDescriptor, i32, i32, Vec<u8>, Vec<u8>) {
        let mut d = AVDRMFrameDescriptor::default();
        d.nb_objects = 2;
        d.objects[0] = AVDRMObjectDescriptor { fd: 0, size: 0x2000, format_modifier: 0 };
        d.objects[1] = AVDRMObjectDescriptor { fd: 0, size: 0x1000, format_modifier: u64::MAX };
        d.nb_layers = 1;
        d.layers[0].format = 0x34325955;
        d.layers[0].nb_planes = 3;
        d.layers[0].planes[0] = AVDRMPlaneDescriptor { object_index: 0, offset: 0, pitch: 0x100 };
        d.layers[0].planes[1] = AVDRMPlaneDescriptor { object_index: 0, offset: 0x1000, pitch: 0x80 };
        d.layers[0].planes[2] = AVDRMPlaneDescriptor { object_index: 1, offset: 0, pitch: 0x80 };
        let obj0: Vec<u8> = (0..0x2000).map(|i| (i & 0xff) as u8).collect();
        let obj1: Vec<u8> = (0..0x1000).map(|i| 0xa0 | (i & 0xf) as u8).collect();
        d.objects[0].fd = drm_object_register(obj0.clone());
        d.objects[1].fd = drm_object_register(obj1.clone());
        (d, d.objects[0].fd, d.objects[1].fd, obj0, obj1)
    }

    fn src_frame_with_desc(d: &AVDRMFrameDescriptor) -> AVFrame {
        let mut src = AVFrame::new();
        src.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 8]));
        src.opaque = AVOpaque::new(*d);
        src.width = 64;
        src.height = 32;
        src
    }

    #[test]
    fn map_frame_success_math() {
        let _g = lock();
        let (d, fd0, fd1, obj0, obj1) = setup_objects();
        let src = src_frame_with_desc(&d);
        let hwfc = AVHWFramesContext::default();
        let mut dst = AVFrame::new();
        let ret = drm_map_frame(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE);
        assert_eq!(ret, 0);
        // Concatenated image: region 0 at 0 (0x2000), region 1 at 0x2000.
        assert_eq!(dst.data_offset[0], 0);
        assert_eq!(dst.data_offset[1], 0x1000);
        assert_eq!(dst.data_offset[2], 0x2000);
        assert_eq!(dst.linesize[0], 0x100);
        assert_eq!(dst.linesize[1], 0x80);
        assert_eq!(dst.linesize[2], 0x80);
        assert_eq!(dst.width, 64);
        assert_eq!(dst.height, 32);
        let image = dst.buf[0].as_ref().unwrap();
        assert_eq!(image.len(), 0x3000);
        assert_eq!(&image.as_slice()[..0x2000], &obj0[..]);
        assert_eq!(&image.as_slice()[0x2000..], &obj1[..]);
        // The mapping descriptor lives in dst.opaque.
        let hwmap = dst.opaque.get::<HWMapDescriptor>().expect("hwmap");
        assert!(hwmap.unmap == Some(drm_unmap_frame));
        assert!(hwmap.source.is_some());
        assert!(hwmap.hw_frames_ctx.is_none()); // src.hw_frames_ctx was None
        let map = hwmap.priv_.as_ref().unwrap().downcast_ref::<DRMMapping>().unwrap();
        assert_eq!(map.nb_regions, 2);
        assert_eq!(map.sync_flags, DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE);
        assert_eq!(map.object, [fd0, fd1, 0, 0]);
        assert_eq!(map.length, [0x2000, 0x1000, 0, 0]);
        assert_eq!(map.region_start, [0, 0x2000, 0, 0]);
        assert!(map.writable);
        assert!(map.address[0].is_some() && map.address[1].is_some());
        // Cleanup the registry.
        drm_object_unregister(fd0);
        drm_object_unregister(fd1);
    }

    #[test]
    fn map_frame_unregistered_fd_fails() {
        let _g = lock();
        let (mut d, fd0, _fd1, _obj0, _obj1) = setup_objects();
        drm_object_unregister(fd0); // make object 0 invalid
        d.objects[0].fd = fd0;
        let src = src_frame_with_desc(&d);
        let hwfc = AVHWFramesContext::default();
        let mut dst = AVFrame::new();
        let ret = drm_map_frame(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ);
        assert_eq!(ret, averror(EBADF));
        assert!(dst.buf[0].is_none());
        assert!(dst.opaque.0.is_none());
        // object 1 is still registered
        drm_object_unregister(_fd1);
    }

    #[test]
    fn map_frame_flags_math() {
        let _g = lock();
        let (d, fd0, fd1, _o0, _o1) = setup_objects();
        let src = src_frame_with_desc(&d);
        let hwfc = AVHWFramesContext::default();
        let cases: &[(i32, i32)] = &[
            (0, 0),
            (AV_HWFRAME_MAP_READ, DMA_BUF_SYNC_READ),
            (AV_HWFRAME_MAP_WRITE, DMA_BUF_SYNC_WRITE),
            (AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE, DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE),
            (AV_HWFRAME_MAP_OVERWRITE, 0),
            (AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_OVERWRITE, DMA_BUF_SYNC_READ),
            (
                AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE | AV_HWFRAME_MAP_DIRECT,
                DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE,
            ),
        ];
        for &(flags, sync) in cases {
            let mut dst = AVFrame::new();
            assert_eq!(drm_map_frame(&hwfc, &mut dst, &src, flags), 0, "flags {flags}");
            let hwmap = dst.opaque.get::<HWMapDescriptor>().unwrap();
            let map = hwmap.priv_.as_ref().unwrap().downcast_ref::<DRMMapping>().unwrap();
            assert_eq!(map.sync_flags, sync, "flags {flags}");
            assert_eq!(map.writable, flags & AV_HWFRAME_MAP_WRITE != 0, "flags {flags}");
        }
        drm_object_unregister(fd0);
        drm_object_unregister(fd1);
    }

    #[test]
    fn map_frame_empty_descriptor() {
        let _g = lock();
        let d = AVDRMFrameDescriptor::default();
        let src = src_frame_with_desc(&d);
        let hwfc = AVHWFramesContext::default();
        let mut dst = AVFrame::new();
        assert_eq!(drm_map_frame(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
        assert_eq!(dst.width, 64);
        assert_eq!(dst.height, 32);
        assert!(dst.buf[0].as_ref().unwrap().is_empty());
        let hwmap = dst.opaque.get::<HWMapDescriptor>().unwrap();
        let map = hwmap.priv_.as_ref().unwrap().downcast_ref::<DRMMapping>().unwrap();
        assert_eq!(map.nb_regions, 0);
    }

    #[test]
    fn map_frame_too_many_objects_is_einval() {
        let _g = lock();
        let mut d = AVDRMFrameDescriptor::default();
        d.nb_objects = AV_DRM_MAX_PLANES as i32 + 1;
        let src = src_frame_with_desc(&d);
        let hwfc = AVHWFramesContext::default();
        let mut dst = AVFrame::new();
        assert_eq!(drm_map_frame(&hwfc, &mut dst, &src, 0), averror(EINVAL));
    }

    #[test]
    fn map_frame_reads_descriptor_from_pool_buffer() {
        // hwcontext_drm.h: "allocating in AVHWFramesContext.pool must return
        // AVBufferRefs which contain an object of this type". The port reads
        // the descriptor from src.buf[0]'s bytes when src.opaque has none
        // (the C code reads it from the raw src->data[0] pointer).
        let _g = lock();
        let (d, fd0, fd1, _o0, _o1) = setup_objects();
        let mut src = AVFrame::new();
        src.buf[0] = Some(AVBuffer::from_bytes(&d.to_le_bytes()));
        src.width = 64;
        src.height = 32;
        let hwfc = AVHWFramesContext::default();
        let mut dst = AVFrame::new();
        assert_eq!(drm_map_frame(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
        assert_eq!(dst.data_offset[0], 0);
        assert_eq!(dst.data_offset[2], 0x2000);
        let hwmap = dst.opaque.get::<HWMapDescriptor>().expect("hwmap");
        let map = hwmap
            .priv_
            .as_ref()
            .expect("priv")
            .downcast_ref::<DRMMapping>()
            .expect("DRMMapping");
        assert_eq!(map.object[0], fd0);
        assert_eq!(map.object[1], fd1);
        drm_object_unregister(fd0);
        drm_object_unregister(fd1);
    }

    #[test]
    fn get_buffer_then_map_pool_flow() {
        // The full documented flow: a pool whose buffers contain the
        // descriptor -> drm_get_buffer -> drm_map_frame.
        let _g = lock();
        let (d, fd0, fd1, _o0, _o1) = setup_objects();
        let bytes = d.to_le_bytes();
        let mut hwfc = AVHWFramesContext::default();
        hwfc.pool = crate::buffer::av_buffer_pool_init2(
            bytes.len(),
            Some(Box::new(bytes.clone())),
            pool_alloc_descriptor,
            None,
        );
        hwfc.width = 64;
        hwfc.height = 32;
        let mut frame = AVFrame::new();
        assert_eq!(drm_get_buffer(&mut hwfc, &mut frame), 0);
        assert_eq!(frame.format, AV_PIX_FMT_DRM_PRIME);
        assert_eq!(frame.buf[0].as_ref().unwrap().as_slice(), &bytes[..]);
        // The pool buffer contains the descriptor; map the frame.
        let mut dst = AVFrame::new();
        assert_eq!(drm_map_frame(&hwfc, &mut dst, &frame, AV_HWFRAME_MAP_READ), 0);
        assert_eq!(dst.width, 64);
        assert_eq!(dst.height, 32);
        let mut pool = hwfc.pool.take();
        av_buffer_pool_uninit(&mut pool);
        drm_object_unregister(fd0);
        drm_object_unregister(fd1);
    }

    /// `av_buffer_pool_init2` allocator that returns a buffer containing the
    /// descriptor bytes carried in the pool opaque (models the
    /// user-allocated pool of hwcontext_drm.h).
    fn pool_alloc_descriptor(
        opaque: Option<&mut (dyn Any + Send + Sync)>,
        _size: usize,
    ) -> Option<crate::buffer::AVBufferRef> {
        let bytes = opaque?.downcast_mut::<Vec<u8>>()?;
        crate::buffer::av_buffer_create(
            bytes.clone(),
            Some(crate::buffer::av_buffer_default_free),
            None,
            0,
        )
    }

    #[test]
    fn transfer_round_trip() {
        let _g = lock();
        // A single object holding a contiguous YUV420P 64x32 image: plane 0
        // at 0 (64*32 bytes), plane 1 at 0x800, plane 2 at 0xa00, pitches
        // equal to the software linesizes so the mapping image is exactly the
        // software frame's bytes.
        let mut d = AVDRMFrameDescriptor::default();
        d.nb_objects = 1;
        d.nb_layers = 1;
        d.layers[0].format = 0x34325955;
        d.layers[0].nb_planes = 3;
        d.layers[0].planes[0] = AVDRMPlaneDescriptor { object_index: 0, offset: 0, pitch: 64 };
        d.layers[0].planes[1] = AVDRMPlaneDescriptor { object_index: 0, offset: 0x800, pitch: 32 };
        d.layers[0].planes[2] = AVDRMPlaneDescriptor { object_index: 0, offset: 0xa00, pitch: 32 };
        let obj: Vec<u8> = (0..0xc00).map(|i| (i & 0xff) as u8).collect();
        d.objects[0] = AVDRMObjectDescriptor { fd: 0, size: 0xc00, format_modifier: 0 };
        d.objects[0].fd = drm_object_register(obj);
        let fd = d.objects[0].fd;

        let mut src = src_frame_with_desc(&d);
        src.format = AV_PIX_FMT_DRM_PRIME;
        let mut hwfc = AVHWFramesContext::default();
        hwfc.width = 64;
        hwfc.height = 32;
        hwfc.sw_format = 0; // YUV420P

        // software -> device
        let mut sw = AVFrame::new();
        sw.format = 0;
        sw.width = 64;
        sw.height = 32;
        assert_eq!(crate::frame::av_frame_get_buffer(&mut sw, 0), 0);
        // Fill only the plane rows (the allocator's alignment padding stays
        // zero, matching the destination frame's zeroed padding).
        for p in 0..3usize {
            let ls = sw.linesize[p].max(0) as usize;
            let (bw, h) = if p == 0 { (64usize, 32usize) } else { (32usize, 16usize) };
            for y in 0..h {
                let off = sw.data_offset[p] + y * ls;
                let buf = sw.buf[0].as_mut().unwrap();
                buf.make_mut()[off..off + bw].fill(0x5a);
            }
        }
        let mut dst_hw = src.clone_ref();
        let ret = drm_transfer_data_to(&hwfc, &mut dst_hw, &sw);
        assert_eq!(ret, 0);
        // The write-back must have landed in the object store.
        let store = drm_object_store().lock().unwrap();
        let obj = store.objects.get(&fd).unwrap();
        assert_eq!(&obj[..], &[0x5a; 0xc00]);
        drop(store);

        // device -> software
        let mut out = AVFrame::new();
        out.format = 0;
        out.width = 64;
        out.height = 32;
        assert_eq!(crate::frame::av_frame_get_buffer(&mut out, 0), 0);
        let ret = drm_transfer_data_from(&hwfc, &mut out, &src);
        assert_eq!(ret, 0);
        assert_eq!(out.buf[0].as_ref().unwrap().as_slice(), sw.buf[0].as_ref().unwrap().as_slice());

        drm_object_unregister(fd);
    }

    #[test]
    fn transfer_dimension_checks() {
        let _g = lock();
        let (d, fd0, fd1, _o0, _o1) = setup_objects();
        let src = src_frame_with_desc(&d);
        let mut hwfc = AVHWFramesContext::default();
        hwfc.width = 64;
        hwfc.height = 32;
        let mut dst = AVFrame::new();
        dst.width = 128;
        dst.height = 32;
        assert_eq!(drm_transfer_data_from(&hwfc, &mut dst, &src), averror(EINVAL));
        let mut dst2 = AVFrame::new();
        dst2.width = 64;
        dst2.height = 32;
        let mut src2 = AVFrame::new();
        src2.width = 128;
        src2.height = 32;
        assert_eq!(drm_transfer_data_to(&hwfc, &mut dst2, &src2), averror(EINVAL));
        drm_object_unregister(fd0);
        drm_object_unregister(fd1);
    }

    #[test]
    fn map_from_format_checks() {
        let _g = lock();
        let (d, fd0, fd1, _o0, _o1) = setup_objects();
        let mut src = src_frame_with_desc(&d);
        src.format = AV_PIX_FMT_DRM_PRIME;
        let mut hwfc = AVHWFramesContext::default();
        hwfc.width = 64;
        hwfc.height = 32;
        hwfc.sw_format = 0;

        // dst->format == NONE -> hwfc->sw_format
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_NONE;
        let ret = drm_map_from(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ);
        assert_eq!(ret, 0);
        assert_eq!(dst.format, 0);
        assert!(dst.opaque.get::<HWMapDescriptor>().is_some());

        // matching format
        let mut dst = AVFrame::new();
        dst.format = 0;
        assert_eq!(drm_map_from(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);

        // mismatch -> ENOSYS
        let mut dst = AVFrame::new();
        dst.format = 1;
        assert_eq!(
            drm_map_from(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ),
            averror(ENOSYS)
        );
        drm_object_unregister(fd0);
        drm_object_unregister(fd1);
    }

    #[test]
    fn write_back_requires_mapping() {
        let frame = AVFrame::new();
        assert_eq!(drm_mapping_write_back(&frame), averror(EINVAL));
    }

    // --- exact log-message capture (the C format strings include the
    // trailing newline, which the line-based oracle fixture strips) ---

    static LOG_CAPTURE: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());

    fn log_capture_callback(_avcl: Option<&crate::opt::OptObject>, level: i32, msg: &str) {
        LOG_CAPTURE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((level, msg.to_string()));
    }

    #[test]
    fn log_messages_are_bit_exact() {
        let _g = lock();
        use crate::log::{av_log_default_callback, av_log_set_callback};
        av_log_set_callback(Some(log_capture_callback));
        let dir = std::env::temp_dir();
        let path = dir.join("rustmpeg_drm_log_device.txt");
        let path2 = dir.join("rustmpeg_drm_log_not_device.txt");
        std::fs::write(&path, b"x").unwrap();
        std::fs::write(&path2, b"x").unwrap();

        LOG_CAPTURE.lock().unwrap().clear();
        let mut hwdev = AVHWDeviceContext::default();
        let r = with_probe(fake_version, || {
            drm_device_create(&mut hwdev, path.to_str().unwrap(), None, 0)
        });
        assert_eq!(r, 0);
        let success = LOG_CAPTURE.lock().unwrap().clone();

        LOG_CAPTURE.lock().unwrap().clear();
        drm_set_version_probe(None);
        let mut hwdev2 = AVHWDeviceContext::default();
        let r2 = drm_device_create(&mut hwdev2, path2.to_str().unwrap(), None, 0);
        assert_eq!(r2, averror(EINVAL));
        let fail = LOG_CAPTURE.lock().unwrap().clone();

        av_log_set_callback(Some(av_log_default_callback));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&path2);

        assert_eq!(success.len(), 1, "one verbose log on success");
        assert_eq!(success[0].0, AV_LOG_VERBOSE);
        assert_eq!(
            success[0].1,
            format!(
                "Opened DRM device {}: driver i915 version 4.6.0.\n",
                path.display()
            )
        );
        assert_eq!(fail.len(), 1, "one error log on version failure");
        assert_eq!(fail[0].0, AV_LOG_ERROR);
        assert_eq!(
            fail[0].1,
            format!(
                "Failed to get version information from {}: probably not a DRM device?\n",
                path2.display()
            )
        );
    }

    #[test]
    fn unmap_releases_regions() {
        let _g = lock();
        let (d, fd0, fd1, _o0, _o1) = setup_objects();
        let src = src_frame_with_desc(&d);
        let hwfc = AVHWFramesContext::default();
        let mut dst = AVFrame::new();
        assert_eq!(drm_map_frame(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
        // The mapping holds a reference to each object.
        {
            let store = drm_object_store().lock().unwrap();
            assert_eq!(Arc::strong_count(store.objects.get(&fd0).unwrap()), 2);
            assert_eq!(Arc::strong_count(store.objects.get(&fd1).unwrap()), 2);
        }
        // Dropping the frame runs ff_hwframe_unmap -> drm_unmap_frame.
        drop(dst);
        {
            let store = drm_object_store().lock().unwrap();
            assert_eq!(Arc::strong_count(store.objects.get(&fd0).unwrap()), 1);
            assert_eq!(Arc::strong_count(store.objects.get(&fd1).unwrap()), 1);
        }
        drm_object_unregister(fd0);
        drm_object_unregister(fd1);
    }

    #[test]
    fn mapped_frame_clone_shares_mapping() {
        let _g = lock();
        let (d, fd0, fd1, _o0, _o1) = setup_objects();
        let src = src_frame_with_desc(&d);
        let hwfc = AVHWFramesContext::default();
        let mut dst = AVFrame::new();
        assert_eq!(drm_map_frame(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
        // The region Arc is held by the object store and by the DRMMapping
        // (inside the HWMapDescriptor in dst.opaque). Frame clones share the
        // HWMapDescriptor Arc, so they do NOT add region references.
        let clone = dst.clone_ref();
        assert!(clone.opaque.get::<HWMapDescriptor>().is_some());
        {
            let store = drm_object_store().lock().unwrap();
            assert_eq!(Arc::strong_count(store.objects.get(&fd0).unwrap()), 2);
        }
        drop(dst);
        {
            let store = drm_object_store().lock().unwrap();
            assert_eq!(Arc::strong_count(store.objects.get(&fd0).unwrap()), 2);
        }
        drop(clone);
        {
            let store = drm_object_store().lock().unwrap();
            // The last frame reference released the HWMapDescriptor, whose
            // Drop ran drm_unmap_frame: the region handle is gone.
            assert_eq!(Arc::strong_count(store.objects.get(&fd0).unwrap()), 1);
        }
        drm_object_unregister(fd0);
        drm_object_unregister(fd1);
    }

}
