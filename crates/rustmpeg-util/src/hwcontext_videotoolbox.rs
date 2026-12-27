//! `libavutil/hwcontext_videotoolbox.c` (FFmpeg release/9.1) — VideoToolbox
//! hardware context: the `AVVTFramesContext` public context, the
//! CoreVideo-pixel-format <-> `AVPixelFormat` translation tables, the
//! `CVPixelBufferPool` frame pool, the software <-> hardware transfer
//! callbacks and the `CVPixelBuffer` attachment (color metadata) helpers.
//!
//! # Source fidelity
//!
//! Every function is a literal port of the corresponding function in
//! `libavutil/hwcontext_videotoolbox.c` (release/9.1, commit
//! `6f15ff604593a812df10eb506960fe870557fc76`), including the exact
//! `AVERROR`/`CVReturn` return values, the `av_reduce(..., 0xFFFFFFFF)`
//! PAR reduction, the gamma 2.2/2.8 attachment logic and the
//! `kCVAttachmentMode_ShouldPropagate` attachment discipline.  The public
//! `AVVTFramesContext` comes from `libavutil/hwcontext_videotoolbox.h`; the
//! `AVHWDeviceContext` / `AVHWFramesContext` / `AVHWFramesConstraints` /
//! `HWContextType` / `HWMapDescriptor` shells come from
//! `libavutil/hwcontext.h` + `hwcontext_internal.h` (provisional, exactly as
//! in the sibling `hwcontext_vdpau` port — `hwcontext.c` itself is PENDING
//! upstream).
//!
//! All `#ifdef` / `#if HAVE_*` guards in the C file are compiled **in**: the
//! port models a modern Apple SDK (`kCFCoreFoundationVersionNumber10_7`
//! defined, every `HAVE_KCVPIXELFORMATTYPE_*` /
//! `HAVE_KCVIMAGEBUFFER*` check true) and a modern runtime (every
//! `__builtin_available(macOS ...)` check true).  This is the only
//! configuration in which the full upstream tables exist.
//!
//! | C                                                        | Rust |
//! |----------------------------------------------------------|------|
//! | `uint32_t` / `OSType` CoreVideo pixel format types       | `u32` (fourcc values, see below) |
//! | `CVReturn`                                               | `i32` (upstream values) |
//! | `CVPixelBufferRef`, `CVPixelBufferPoolRef`               | `Arc<CVPixelBuffer>` / `Arc<CVPixelBufferPool>` (pure-Rust model, see below) |
//! | `CFStringRef` returned by the `av_map_videotoolbox_*`     | `Option<String>` (owned; C returns a borrowed constant that must not be released) |
//! | `CFDictionaryRef` / `CFNumberRef` / `CGColorSpaceRef`    | [`CvDictionary`] / [`CvAttachmentValue`] / [`CgColorSpace`] |
//! | `enum AVPixelFormat`, `enum AVColorRange`, ...           | `i32` (crate convention) |
//! | `AVHWDeviceContext *` / `AVHWFramesContext *`            | plain structs + `Arc` sharing (see `hwcontext_vdpau`) |
//! | `ffhwframesctx(ctx)->pool_internal`                      | [`AVHWFramesContext::pool_internal`] |
//! | `frame->data[3]` = the `CVPixelBufferRef`                | `frame.data_offset[3]` = model pixel-buffer id + the owning `AVBufferRef` in `frame.opaque` |
//!
//! # The CoreVideo model
//!
//! The crate is `#![forbid(unsafe_code)]` and must build on every platform,
//! so the Apple CoreVideo / CoreFoundation frameworks are modelled with pure
//! Rust types.  The model is functional (not a stub): pixel buffers are
//! created from pool attributes, plane storage is laid out contiguously,
//! attachments are a per-propagation-mode dictionary, and the base-address
//! lock state is tracked.  Everything the C file does with CoreVideo
//! (pool create/create-pixel-buffer/release, lock/unlock, plane geometry,
//! attachment set/remove/copy, colorspace synthesis) is therefore
//! exercisable and testable.
//!
//! The model is *not* a bit-exact replica of CoreVideo: row padding,
//! IOSurface allocation, the internal codepoint cache and the exact
//! `CV*GetStringForIntegerCodePoint` mapping are Apple internals.  The
//! documented choices are:
//!
//! * Plane storage is the natural (unpadded) layout: plane `i` starts at the
//!   sum of the previous planes' `bytes_per_row * rows` sizes.  CoreVideo may
//!   pad rows; the C file only ever reads back what the model wrote.
//! * `CV*GetStringForIntegerCodePoint` (the `default:` branch of the three
//!   color mappers) is modelled as the named-constant table plus the
//!   synthesized `YCbCrMatrix#n` / `ColorPrimaries#n` / `TransferFunction#n`
//!   form for *defined* H.273 codepoints without a named constant.
//!   Evidence: Apple's `CVImageBuffer.h` documentation ("Returns NULL if the
//!   code point is not recognized, or if it is 2"), Chromium's
//!   `media/base/mac/color_space_util_mac.mm` (observes the literal string
//!   `YCbCrMatrix#5` on macOS) and FFmpeg commit `a1976e96` ("silence
//!   warning for RGB: Hardware frames with RGB colorspace will not have a
//!   YCbCrMatrixKey"), which proves codepoint 0 (RGB) yields NULL.
//!   Reserved slots (matrix 3; primaries/trc 0 and 3), undefined H.273
//!   slots (primaries 13..=21), codepoint 2 (unknown), negative values and
//!   out-of-range codepoints return `NULL`.  The synthesized prefixes for
//!   primaries/transfer are inferred by analogy with the proven matrix
//!   form.
//! * `CVImageBufferCreateColorSpaceFromAttachments` returns a
//!   [`CgColorSpace`] when the attachment dictionary carries either an ICC
//!   profile or the primaries + transfer + matrix triple (optionally gamma),
//!   per Apple's documented contract; the ICC payload itself is not modelled.
//! * Allocation failure (`CFNumberCreate`, `CFDictionaryCreateMutable`,
//!   `CVPixelBufferPoolCreate`) is not modelled: the helpers return `Some`
//!   / `Ok` unconditionally (Rust allocation failure aborts, it is not a
//!   recoverable `NULL`).  The C `!ptr -> AVERROR(ENOMEM)` branches are
//!   still ported.
//!
//! # Safe-Rust adaptations (documented deviations)
//!
//! 1. **Pixel-buffer handle.**  C stores the `CVPixelBufferRef` *as the
//!    buffer data pointer* (`av_buffer_create((uint8_t*)pixbuf, size, ...)`)
//!    and reads it back as `(CVPixelBufferRef)frame->data[3]`.  Safe Rust
//!    cannot manufacture a `Vec<u8>` whose data pointer is an arbitrary
//!    object, so the handle is carried three ways, all written by
//!    [`vt_get_buffer`]: the model pixel-buffer id (a process-unique
//!    `u64`) is mirrored into `frame.data_offset[3]`, a snapshot of the
//!    plane storage is placed in `frame.buf[0]` (the crate's `AVBuffer` is
//!    copy-on-write, so the storage cannot be shared zero-copy — see
//!    [`CVPixelBuffer`]), and the owning pool `AVBufferRef` rides in
//!    `frame.opaque` (`AVOpaque::new`) so the pixel buffer is returned to
//!    the pool when the last frame reference drops.  [`vt_frame_pixbuf`]
//!    recovers the model object from a frame.  **Limit:** VideoToolbox
//!    frames must not have their `opaque` field overwritten by user code
//!    (in C, `opaque` is a free user field).
//! 2. **Pool opaque snapshot.**  C passes the `AVHWFramesContext *` itself as
//!    the `av_buffer_pool_init2` opaque and re-derives `fctx->pool` from it
//!    in the alloc callback.  Rust cannot store a non-owning reference to
//!    the context inside the pool (self-referential cycle), so
//!    [`vt_frames_init`] snapshots a shared `Arc<Mutex<Option<Arc<CVPixelBufferPool>>>>`
//!    handle into [`VtPoolOpaque`] and [`vt_pool_alloc`] publishes the
//!    created pool through it.  The C contract forbids mutating the frames
//!    context after init, so the snapshot is behaviourally identical.
//! 3. **Map descriptor / mapped storage.**  C's `ff_hwframe_map_create`
//!    stores the `HWMapDescriptor` *as* `dst->buf[0]` (data pointer =
//!    descriptor, free callback = `ff_hwframe_unmap`).  The crate's
//!    `AVFrame.buf[0]` is the simplified `frame::AVBuffer` (no free
//!    callback), so the descriptor is wrapped in an `AVBufferRef`
//!    (`av_buffer_create` with the [`ff_hwframe_unmap`] free callback) and
//!    moved into `dst->opaque`.  The mapped plane storage is a *snapshot*
//!    of the pixel buffer's storage (the crate's `AVBuffer` copy-on-write
//!    would detach a shared storage `Arc` from the pixel buffer on the
//!    first `plane_mut` write).  [`vt_transfer_data_to`] writes the
//!    snapshot back into the pixel buffer after `av_frame_copy` (the C
//!    copy writes straight into the pixel buffer's base address).
//!    **Limit:** a frame mapped with [`vt_map_from`] is a snapshot — reads
//!    see the pixel buffer's data at map time, but writes through
//!    `AV_HWFRAME_MAP_WRITE` are not propagated back to the pixel buffer
//!    (the crate's `AVFrame` drop order frees `buf[0]` before `opaque`, so
//!    no write-back hook can observe them).  **Limit:**
//!    `av_frame_copy_props` copies the C `opaque` user field, so
//!    [`vt_map_from`] saves and restores `dst->opaque` around it to keep the
//!    map alive; the mapped frame's `opaque` is therefore the map owner,
//!    not `src->opaque`.
//! 4. **`vt_unmap` context.**  C's `vt_unmap(AVHWFramesContext *ctx,
//!    HWMapDescriptor *hwmap)` ignores `ctx`; the port drops the parameter.
//! 5. **`CVPixelBufferPoolRelease`.**  [`vt_frames_uninit`] drops the
//!    context's `Arc<CVPixelBufferPool>`; the pool survives while pixel
//!    buffers (which hold their own `Arc`) are alive, exactly like C's
//!    refcounting.
//! 6. **Log context.**  `av_log(ctx, ...)` is emitted as `av_log(None, ...)`
//!    except where the C function takes an explicit `void *log_ctx`
//!    (`vt_pixbuf_set_*`, `av_vt_pixbuf_set_attachments`), which is passed
//!    through as `Option<&OptObject>`.  The `AVClass`-based item name /
//!    log-level offset of the hwdevice/hwframe contexts (defined in
//!    `hwcontext.c`, not ported) is not modelled.  Message text, level and
//!    order are preserved.
//! 7. **Core lifecycle.**  `libavutil/hwcontext.c` (PENDING upstream) is not
//!    part of this file.  The backend callbacks are exposed with their C
//!    names and take the context explicitly; [`vt_frames_ctx_adopt_pool`] is
//!    the one line of `av_hwframe_ctx_init` tail needed to adopt
//!    `pool_internal` as the public `pool`.
//!
//! # Limits
//!
//! * No real VideoToolbox / CoreVideo is linked: the model above is the
//!   oracle.  The real ffmpeg 9.1 binary on the host cannot exercise
//!   VideoToolbox (it is Apple-only), so the oracle tests embed the mapping
//!   tables as hex fixtures and use `ffmpeg -pix_fmts` only for the
//!   `AVPixelFormat` ids/names.
//! * `sizeof(VTFramesContext)` in the descriptor is the Rust struct size, not
//!   the C ABI size.
//! * `av_frame_is_writable` on a VideoToolbox frame reports the `buf[0]` Arc
//!   count; the C `AV_BUFFER_FLAG_READONLY` flag lives on the hidden
//!   `AVBufferRef` in `opaque`, so the C `false` result is not reproduced
//!   (same as the VDPAU port).
//! * `CVPixelBufferGetBytesPerRow*` values are the natural row sizes; the
//!   `usize -> i32` linesize truncation is the C one (wrapping `as` cast).
//! * A user-supplied custom `AVHWFramesContext.pool` (the C API allows one
//!   whose `AVBufferRef`s carry a `CVPixelBufferRef` as the data pointer)
//!   is not representable in the model: [`vt_frame_pixbuf`] reads the
//!   pixel buffer from the pool buffer's opaque, so frames from a custom
//!   pool fail mapping with `AVERROR_UNKNOWN` (C would read the data
//!   pointer).  The backend-created pool is the only supported one.

// The CoreVideo constants keep their upstream C spelling (`kCV*`); the C
// names are part of the port's fidelity (they are the public header names).
#![allow(non_upper_case_globals)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::buffer::{
    av_buffer_create, av_buffer_pool_buffer_get_opaque, av_buffer_pool_get, av_buffer_pool_init2,
    AVBufferPool, AVBufferRef,
};
use crate::csp::{
    AVCOL_PRI_BT2020, AVCOL_PRI_BT470BG, AVCOL_PRI_BT709, AVCOL_PRI_SMPTE170M,
    AVCOL_PRI_UNSPECIFIED, AVCOL_SPC_BT2020_CL, AVCOL_SPC_BT2020_NCL, AVCOL_SPC_BT470BG,
    AVCOL_SPC_BT709, AVCOL_SPC_RGB, AVCOL_SPC_SMPTE170M, AVCOL_SPC_SMPTE240M,
    AVCOL_SPC_UNSPECIFIED, AVCOL_TRC_ARIB_STD_B67, AVCOL_TRC_BT2020_10, AVCOL_TRC_BT2020_12,
    AVCOL_TRC_BT709, AVCOL_TRC_GAMMA22, AVCOL_TRC_GAMMA28, AVCOL_TRC_SMPTE2084,
    AVCOL_TRC_SMPTE240M, AVCOL_TRC_SMPTE428, AVCOL_TRC_UNSPECIFIED,
};
use crate::error::{averror, AVERROR_EXTERNAL, AVERROR_UNKNOWN};
use crate::frame::{av_frame_copy, av_frame_copy_props, AVBuffer, AVFrame, AVOpaque};
use crate::log::{av_log, AV_LOG_ERROR, AV_LOG_WARNING};
use crate::mem::{av_max_alloc_get, av_size_mult};
use crate::opt::{AVClass, AVDictionary, OptObject};
use crate::pixfmt::{
    av_pix_fmt_name, AV_PIX_FMT_BGRA, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_UYVY422,
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUYV422,
};
use crate::rational::av_reduce;
use crate::utils::av_fourcc_make_string;

// POSIX errno via AVERROR(e) = -(e) (errno.h).  Kept local: error.rs only
// carries the FFERRTAG family.
/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOSYS)`.
pub const AVERROR_ENOSYS: i32 = averror(38);

// ======================================================================
// libavutil/hwcontext.h — core type shells (provisional; hwcontext.c is
// PENDING upstream and not part of this port, as in hwcontext_vdpau)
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

/// `AV_HWFRAME_MAP_READ` (hwcontext.h anonymous enum).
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
/// `Arc<AVHWDeviceContext>`.  `av_class` is set by `av_hwdevice_ctx_alloc`
/// in C (the `hwdevice_ctx_class` of hwcontext.c); it is `None` here
/// (deviation 6).  VideoToolbox never uses `hwctx` (the C header notes
/// "Currently AVHWDeviceContext.hwctx are always NULL").
pub struct AVHWDeviceContext {
    /// `const AVClass *av_class`.
    pub av_class: Option<Arc<AVClass>>,
    /// `enum AVHWDeviceType type`.
    pub type_: AVHWDeviceType,
    /// `void *hwctx` — always `None` for VideoToolbox.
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
    /// type.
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
    /// `void *hwctx` — the format-specific context ([`VTFramesContext`]).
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

/// `HWContextType` (hwcontext_internal.h) — the backend descriptor.
// The C function-pointer fields are inherently verbose; the VDPAU port
// carries the same shape.
#[allow(clippy::type_complexity)]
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
    /// `int (*device_derive)(AVHWDeviceContext *, AVHWDeviceContext *, AVDictionary *, int)`.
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
    pub transfer_buffer_alloc:
        Option<fn(Option<&mut (dyn Any + Send + Sync)>, usize) -> Option<AVBufferRef>>,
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

/// `HWMapDescriptor` (hwcontext_internal.h).
///
/// The C struct is allocated by `ff_hwframe_map_create` and stored as the
/// mapped frame's `buf[0]` data; this port wraps it in an `AVBufferRef`
/// (see deviation 3) whose free callback runs [`vt_unmap`].
pub struct HWMapDescriptor {
    /// `AVFrame *source` — a reference to the original source of the mapping.
    pub source: AVFrame,
    /// `AVBufferRef *hw_frames_ctx` — the frames context the mapping was
    /// made in.  **Model limit:** always `None` (the port does not
    /// refcount the frames context; the caller must keep it alive until all
    /// mapped frames are dropped, matching the C contract that the frames
    /// context outlives its frames).
    pub hw_frames_ctx: Option<Arc<AVHWFramesContext>>,
    /// `void (*unmap)(AVHWFramesContext *ctx, HWMapDescriptor *hwmap)`.
    /// The C `ctx` parameter is unused by `vt_unmap` and dropped (deviation 4).
    pub unmap: Option<fn(&mut HWMapDescriptor)>,
    /// `void *priv` — the `AV_HWFRAME_MAP_*` flags (C: `(void *)(uintptr_t)map_flags`).
    pub priv_: u64,
}

impl std::fmt::Debug for HWMapDescriptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HWMapDescriptor")
            .field("source_format", &self.source.format)
            .field("priv", &self.priv_)
            .finish_non_exhaustive()
    }
}

// ======================================================================
// libavutil/hwcontext_videotoolbox.h — public frames context
// ======================================================================

/// `AVVTFramesContext` (hwcontext_videotoolbox.h): the public, user-filled
/// frames context.  `AVHWFramesContext.hwctx` points at a
/// [`VTFramesContext`] whose first member is this struct.
#[derive(Debug, Clone, Copy, Default)]
pub struct AVVTFramesContext {
    /// `enum AVColorRange color_range`.
    pub color_range: i32,
}

// ======================================================================
// CoreVideo / CoreFoundation constants (Apple CVPixelBuffer.h,
// CVImageBuffer.h, CVBuffer.h, CVReturn.h)
// ======================================================================

/// `typedef int32_t CVReturn`.
pub type CVReturn = i32;
/// `kCVReturnSuccess` (0).
pub const kCVReturnSuccess: CVReturn = 0;
/// `kCVReturnFirst` / `kCVReturnError` (-6660).
pub const kCVReturnError: CVReturn = -6660;
/// `kCVReturnInvalidArgument` (-6661).
pub const kCVReturnInvalidArgument: CVReturn = -6661;
/// `kCVReturnAllocationFailed` (-6662).
pub const kCVReturnAllocationFailed: CVReturn = -6662;
/// `kCVReturnUnsupported` (-6663).
pub const kCVReturnUnsupported: CVReturn = -6663;
/// `kCVReturnInvalidPixelFormat` (-6680).
pub const kCVReturnInvalidPixelFormat: CVReturn = -6680;
/// `kCVReturnInvalidSize` (-6681).
pub const kCVReturnInvalidSize: CVReturn = -6681;
/// `kCVReturnInvalidPixelBufferAttributes` (-6682).
pub const kCVReturnInvalidPixelBufferAttributes: CVReturn = -6682;

/// `kCVPixelBufferLock_ReadOnly` (0x00000001).
pub const kCVPixelBufferLock_ReadOnly: u64 = 0x00000001;

/// `kCVAttachmentMode_ShouldNotPropagate` (0).
pub const kCVAttachmentMode_ShouldNotPropagate: u32 = 0;
/// `kCVAttachmentMode_ShouldPropagate` (1).
pub const kCVAttachmentMode_ShouldPropagate: u32 = 1;

// --- CoreVideo pixel format types (OSType fourcc values) ---------------

/// `kCVPixelFormatType_420YpCbCr8Planar` (`'y420'`).
pub const kCVPixelFormatType_420YpCbCr8Planar: u32 = 0x7934_3230;
/// `kCVPixelFormatType_420YpCbCr8PlanarFullRange` (`'f420'`).
pub const kCVPixelFormatType_420YpCbCr8PlanarFullRange: u32 = 0x6634_3230;
/// `kCVPixelFormatType_422YpCbCr8` (`'2vuy'`).
pub const kCVPixelFormatType_422YpCbCr8: u32 = 0x3276_7579;
/// `kCVPixelFormatType_32BGRA` (`'BGRA'`).
pub const kCVPixelFormatType_32BGRA: u32 = 0x4247_5241;
/// `kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange` (`'420v'`).
pub const kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange: u32 = 0x3432_3076;
/// `kCVPixelFormatType_420YpCbCr8BiPlanarFullRange` (`'420f'`).
pub const kCVPixelFormatType_420YpCbCr8BiPlanarFullRange: u32 = 0x3432_3066;
/// `kCVPixelFormatType_4444AYpCbCr8` (`'y408'`).
pub const kCVPixelFormatType_4444AYpCbCr8: u32 = 0x7934_3038;
/// `kCVPixelFormatType_4444AYpCbCr16` (`'y416'`).
pub const kCVPixelFormatType_4444AYpCbCr16: u32 = 0x7934_3136;
/// `kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange` (`'x420'`).
pub const kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange: u32 = 0x7834_3230;
/// `kCVPixelFormatType_420YpCbCr10BiPlanarFullRange` (`'xf20'`).
pub const kCVPixelFormatType_420YpCbCr10BiPlanarFullRange: u32 = 0x7866_3230;
/// `kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange` (`'422v'`).
pub const kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange: u32 = 0x3432_3276;
/// `kCVPixelFormatType_422YpCbCr8BiPlanarFullRange` (`'422f'`).
pub const kCVPixelFormatType_422YpCbCr8BiPlanarFullRange: u32 = 0x3432_3266;
/// `kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange` (`'x422'`).
pub const kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange: u32 = 0x7834_3232;
/// `kCVPixelFormatType_422YpCbCr10BiPlanarFullRange` (`'xf22'`).
pub const kCVPixelFormatType_422YpCbCr10BiPlanarFullRange: u32 = 0x7866_3232;
/// `kCVPixelFormatType_422YpCbCr16BiPlanarVideoRange` (`'sv22'`).
pub const kCVPixelFormatType_422YpCbCr16BiPlanarVideoRange: u32 = 0x7376_3232;
/// `kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange` (`'444v'`).
pub const kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange: u32 = 0x3434_3476;
/// `kCVPixelFormatType_444YpCbCr8BiPlanarFullRange` (`'444f'`).
pub const kCVPixelFormatType_444YpCbCr8BiPlanarFullRange: u32 = 0x3434_3466;
/// `kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange` (`'x444'`).
pub const kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange: u32 = 0x7834_3434;
/// `kCVPixelFormatType_444YpCbCr10BiPlanarFullRange` (`'xf44'`).
pub const kCVPixelFormatType_444YpCbCr10BiPlanarFullRange: u32 = 0x7866_3434;
/// `kCVPixelFormatType_444YpCbCr16BiPlanarVideoRange` (`'sv44'`).
pub const kCVPixelFormatType_444YpCbCr16BiPlanarVideoRange: u32 = 0x7376_3434;
/// `kCVPixelFormatType_422YpCbCr8_yuvs` (`'yuvs'`).
pub const kCVPixelFormatType_422YpCbCr8_yuvs: u32 = 0x7975_7673;
/// `kCVPixelFormatType_16VersatileBayer` (`'bp16'`).
pub const kCVPixelFormatType_16VersatileBayer: u32 = 0x6270_3136;

// --- CoreVideo attachment keys (model keys: the CFString contents are not
//     observable in the port; the dictionary is keyed by these strings) ---

/// `kCVPixelBufferPixelFormatTypeKey`.
pub const K_CVPIXELBUFFER_PIXEL_FORMAT_TYPE_KEY: &str = "PixelFormatType";
/// `kCVPixelBufferIOSurfacePropertiesKey`.
pub const K_CVPIXELBUFFER_IOSURFACE_PROPERTIES_KEY: &str = "IOSurfaceProperties";
/// `kCVPixelBufferWidthKey`.
pub const K_CVPIXELBUFFER_WIDTH_KEY: &str = "Width";
/// `kCVPixelBufferHeightKey`.
pub const K_CVPIXELBUFFER_HEIGHT_KEY: &str = "Height";
/// `kCVImageBufferPixelAspectRatioKey`.
pub const K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_KEY: &str = "PixelAspectRatio";
/// `kCVImageBufferPixelAspectRatioHorizontalSpacingKey`.
pub const K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_HORIZONTAL_SPACING_KEY: &str = "HorizontalSpacing";
/// `kCVImageBufferPixelAspectRatioVerticalSpacingKey`.
pub const K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_VERTICAL_SPACING_KEY: &str = "VerticalSpacing";
/// `kCVImageBufferChromaLocationTopFieldKey`.
pub const K_CVIMAGEBUFFER_CHROMA_LOCATION_TOP_FIELD_KEY: &str = "ChromaLocationTopField";
/// `kCVImageBufferYCbCrMatrixKey`.
pub const K_CVIMAGEBUFFER_YCBCR_MATRIX_KEY: &str = "YCbCrMatrix";
/// `kCVImageBufferColorPrimariesKey`.
pub const K_CVIMAGEBUFFER_COLOR_PRIMARIES_KEY: &str = "ColorPrimaries";
/// `kCVImageBufferTransferFunctionKey`.
pub const K_CVIMAGEBUFFER_TRANSFER_FUNCTION_KEY: &str = "TransferFunction";
/// `kCVImageBufferGammaLevelKey`.
pub const K_CVIMAGEBUFFER_GAMMA_LEVEL_KEY: &str = "GammaLevel";
/// `kCVImageBufferCGColorSpaceKey`.
pub const K_CVIMAGEBUFFER_CG_COLOR_SPACE_KEY: &str = "CGColorSpace";
/// `kCVImageBufferICCProfileKey`.
pub const K_CVIMAGEBUFFER_ICC_PROFILE_KEY: &str = "ICCProfile";

// --- CoreVideo attachment string constants (CFSTR contents) ------------

/// `kCVImageBufferChromaLocation_Left` (`"Left"`).
pub const K_CVIMAGEBUFFER_CHROMA_LOCATION_LEFT: &str = "Left";
/// `kCVImageBufferChromaLocation_Center` (`"Center"`).
pub const K_CVIMAGEBUFFER_CHROMA_LOCATION_CENTER: &str = "Center";
/// `kCVImageBufferChromaLocation_Top` (`"Top"`).
pub const K_CVIMAGEBUFFER_CHROMA_LOCATION_TOP: &str = "Top";
/// `kCVImageBufferChromaLocation_Bottom` (`"Bottom"`).
pub const K_CVIMAGEBUFFER_CHROMA_LOCATION_BOTTOM: &str = "Bottom";
/// `kCVImageBufferChromaLocation_TopLeft` (`"TopLeft"`).
pub const K_CVIMAGEBUFFER_CHROMA_LOCATION_TOPLEFT: &str = "TopLeft";
/// `kCVImageBufferChromaLocation_BottomLeft` (`"BottomLeft"`).
pub const K_CVIMAGEBUFFER_CHROMA_LOCATION_BOTTOMLEFT: &str = "BottomLeft";

/// `kCVImageBufferYCbCrMatrix_ITU_R_601_4` (`"ITU_R_601_4"`).
pub const K_CVIMAGEBUFFER_YCBCR_MATRIX_ITU_R_601_4: &str = "ITU_R_601_4";
/// `kCVImageBufferYCbCrMatrix_ITU_R_709_2` (`"ITU_R_709_2"`).
pub const K_CVIMAGEBUFFER_YCBCR_MATRIX_ITU_R_709_2: &str = "ITU_R_709_2";
/// `kCVImageBufferYCbCrMatrix_SMPTE_240M_1995` (`"SMPTE_240M_1995"`).
pub const K_CVIMAGEBUFFER_YCBCR_MATRIX_SMPTE_240M_1995: &str = "SMPTE_240M_1995";
/// `kCVImageBufferYCbCrMatrix_ITU_R_2020` (`"ITU_R_2020"`).
pub const K_CVIMAGEBUFFER_YCBCR_MATRIX_ITU_R_2020: &str = "ITU_R_2020";

/// `kCVImageBufferColorPrimaries_ITU_R_709_2` (`"ITU_R_709_2"`).
pub const K_CVIMAGEBUFFER_COLOR_PRIMARIES_ITU_R_709_2: &str = "ITU_R_709_2";
/// `kCVImageBufferColorPrimaries_EBU_3213` (`"EBU_3213"`).
pub const K_CVIMAGEBUFFER_COLOR_PRIMARIES_EBU_3213: &str = "EBU_3213";
/// `kCVImageBufferColorPrimaries_SMPTE_C` (`"SMPTE_C"`).
pub const K_CVIMAGEBUFFER_COLOR_PRIMARIES_SMPTE_C: &str = "SMPTE_C";
/// `kCVImageBufferColorPrimaries_ITU_R_2020` (`"ITU_R_2020"`).
pub const K_CVIMAGEBUFFER_COLOR_PRIMARIES_ITU_R_2020: &str = "ITU_R_2020";

/// `kCVImageBufferTransferFunction_ITU_R_709_2` (`"ITU_R_709_2"`).
pub const K_CVIMAGEBUFFER_TRANSFER_FUNCTION_ITU_R_709_2: &str = "ITU_R_709_2";
/// `kCVImageBufferTransferFunction_SMPTE_240M_1995` (`"SMPTE_240M_1995"`).
pub const K_CVIMAGEBUFFER_TRANSFER_FUNCTION_SMPTE_240M_1995: &str = "SMPTE_240M_1995";
/// `kCVImageBufferTransferFunction_UseGamma` (`"UseGamma"`).
pub const K_CVIMAGEBUFFER_TRANSFER_FUNCTION_USE_GAMMA: &str = "UseGamma";
/// `kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ` (`"SMPTE_ST_2084_PQ"`).
pub const K_CVIMAGEBUFFER_TRANSFER_FUNCTION_SMPTE_ST_2084_PQ: &str = "SMPTE_ST_2084_PQ";
/// `kCVImageBufferTransferFunction_ITU_R_2020` (`"ITU_R_2020"`).
pub const K_CVIMAGEBUFFER_TRANSFER_FUNCTION_ITU_R_2020: &str = "ITU_R_2020";
/// `kCVImageBufferTransferFunction_SMPTE_ST_428_1` (`"SMPTE_ST_428_1"`).
pub const K_CVIMAGEBUFFER_TRANSFER_FUNCTION_SMPTE_ST_428_1: &str = "SMPTE_ST_428_1";
/// `kCVImageBufferTransferFunction_ITU_R_2100_HLG` (`"ITU_R_2100_HLG"`).
pub const K_CVIMAGEBUFFER_TRANSFER_FUNCTION_ITU_R_2100_HLG: &str = "ITU_R_2100_HLG";

// ======================================================================
// enum AVColorRange / enum AVChromaLocation (pixfmt.h) — not exported by
// the crate's pixfmt/csp modules; exact upstream values.
// ======================================================================

/// `AVCOL_RANGE_UNSPECIFIED` (0).
pub const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
/// `AVCOL_RANGE_MPEG` (1).
pub const AVCOL_RANGE_MPEG: i32 = 1;
/// `AVCOL_RANGE_JPEG` (2).
pub const AVCOL_RANGE_JPEG: i32 = 2;
/// `AVCOL_RANGE_NB` (3).
pub const AVCOL_RANGE_NB: i32 = 3;

/// `AVCHROMA_LOC_UNSPECIFIED` (0).
pub const AVCHROMA_LOC_UNSPECIFIED: i32 = 0;
/// `AVCHROMA_LOC_LEFT` (1).
pub const AVCHROMA_LOC_LEFT: i32 = 1;
/// `AVCHROMA_LOC_CENTER` (2).
pub const AVCHROMA_LOC_CENTER: i32 = 2;
/// `AVCHROMA_LOC_TOPLEFT` (3).
pub const AVCHROMA_LOC_TOPLEFT: i32 = 3;
/// `AVCHROMA_LOC_TOP` (4).
pub const AVCHROMA_LOC_TOP: i32 = 4;
/// `AVCHROMA_LOC_BOTTOMLEFT` (5).
pub const AVCHROMA_LOC_BOTTOMLEFT: i32 = 5;
/// `AVCHROMA_LOC_BOTTOM` (6).
pub const AVCHROMA_LOC_BOTTOM: i32 = 6;
/// `AVCHROMA_LOC_NB` (7).
pub const AVCHROMA_LOC_NB: i32 = 7;

// ======================================================================
// Native-endian AVPixelFormat aliases (pixfmt.h AV_PIX_FMT_NE) resolved on
// this little-endian host.  The crate's pixfmt module exports the ...LE
// constants for the common formats; the native aliases used by the C source
// are defined here with their exact upstream values (cross-checked against
// `av_pix_fmt_name` / the real ffmpeg 9.1 `-pix_fmts` oracle by the oracle
// test):
//
// | constant | value | upstream alias |
// |----------|-------|----------------|
// | `AV_PIX_FMT_NV16` | 101 | — |
// | `AV_PIX_FMT_BAYER_RGGB16` | 145 | `AV_PIX_FMT_BAYER_RGGB16LE` |
// | `AV_PIX_FMT_AYUV64` | 155 | `AV_PIX_FMT_AYUV64LE` |
// | `AV_PIX_FMT_VIDEOTOOLBOX` | 157 | — |
// | `AV_PIX_FMT_P010` | 158 | `AV_PIX_FMT_P010LE` |
// | `AV_PIX_FMT_P210` | 198 | `AV_PIX_FMT_P210LE` |
// | `AV_PIX_FMT_P410` | 200 | `AV_PIX_FMT_P410LE` |
// | `AV_PIX_FMT_P216` | 202 | `AV_PIX_FMT_P216LE` |
// | `AV_PIX_FMT_P416` | 204 | `AV_PIX_FMT_P416LE` |
// | `AV_PIX_FMT_NV24` | 188 | — |
// | `AV_PIX_FMT_AYUV` | 228 | — |
// ======================================================================

/// `AV_PIX_FMT_NV16` (101).
pub const AV_PIX_FMT_NV16: i32 = 101;
/// `AV_PIX_FMT_BAYER_RGGB16` = `AV_PIX_FMT_BAYER_RGGB16LE` (145).
pub const AV_PIX_FMT_BAYER_RGGB16: i32 = 145;
/// `AV_PIX_FMT_AYUV64` = `AV_PIX_FMT_AYUV64LE` (155).
pub const AV_PIX_FMT_AYUV64: i32 = 155;
/// `AV_PIX_FMT_VIDEOTOOLBOX` (157).
pub const AV_PIX_FMT_VIDEOTOOLBOX: i32 = 157;
/// `AV_PIX_FMT_P010` = `AV_PIX_FMT_P010LE` (158).
pub const AV_PIX_FMT_P010: i32 = 158;
/// `AV_PIX_FMT_NV24` (188).
pub const AV_PIX_FMT_NV24: i32 = 188;
/// `AV_PIX_FMT_P210` = `AV_PIX_FMT_P210LE` (198).
pub const AV_PIX_FMT_P210: i32 = 198;
/// `AV_PIX_FMT_P410` = `AV_PIX_FMT_P410LE` (200).
pub const AV_PIX_FMT_P410: i32 = 200;
/// `AV_PIX_FMT_P216` = `AV_PIX_FMT_P216LE` (202).
pub const AV_PIX_FMT_P216: i32 = 202;
/// `AV_PIX_FMT_P416` = `AV_PIX_FMT_P416LE` (204).
pub const AV_PIX_FMT_P416: i32 = 204;
/// `AV_PIX_FMT_AYUV` (228).
pub const AV_PIX_FMT_AYUV: i32 = 228;

// ======================================================================
// libavutil/hwcontext_videotoolbox.c — private types (exposed for the
// oracle tests)
// ======================================================================

/// The anonymous `struct { uint32_t cv_fmt; bool full_range; enum AVPixelFormat pix_fmt; }`
/// element type of `cv_pix_fmts[]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CvPixFmtMap {
    /// `uint32_t cv_fmt`.
    pub cv_fmt: u32,
    /// `bool full_range`.
    pub full_range: bool,
    /// `enum AVPixelFormat pix_fmt`.
    pub pix_fmt: i32,
}

/// `static const struct { ... } cv_pix_fmts[]`.
///
/// Every `#ifdef kCFCoreFoundationVersionNumber10_7` /
/// `#if HAVE_KCVPIXELFORMATTYPE_*` entry is compiled in (modern SDK, see the
/// module docs).  `FF_ARRAY_ELEMS(cv_pix_fmts) == 22`.
pub const CV_PIX_FMTS: &[CvPixFmtMap] = &[
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_420YpCbCr8Planar,
        full_range: false,
        pix_fmt: AV_PIX_FMT_YUV420P,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_420YpCbCr8PlanarFullRange,
        full_range: true,
        pix_fmt: AV_PIX_FMT_YUV420P,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_422YpCbCr8,
        full_range: false,
        pix_fmt: AV_PIX_FMT_UYVY422,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_32BGRA,
        full_range: true,
        pix_fmt: AV_PIX_FMT_BGRA,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        full_range: false,
        pix_fmt: AV_PIX_FMT_NV12,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        full_range: true,
        pix_fmt: AV_PIX_FMT_NV12,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_4444AYpCbCr8,
        full_range: false,
        pix_fmt: AV_PIX_FMT_AYUV,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_4444AYpCbCr16,
        full_range: false,
        pix_fmt: AV_PIX_FMT_AYUV64,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
        full_range: false,
        pix_fmt: AV_PIX_FMT_P010,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
        full_range: true,
        pix_fmt: AV_PIX_FMT_P010,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange,
        full_range: false,
        pix_fmt: AV_PIX_FMT_NV16,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_422YpCbCr8BiPlanarFullRange,
        full_range: true,
        pix_fmt: AV_PIX_FMT_NV16,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
        full_range: false,
        pix_fmt: AV_PIX_FMT_P210,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_422YpCbCr10BiPlanarFullRange,
        full_range: true,
        pix_fmt: AV_PIX_FMT_P210,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_422YpCbCr16BiPlanarVideoRange,
        full_range: false,
        pix_fmt: AV_PIX_FMT_P216,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange,
        full_range: false,
        pix_fmt: AV_PIX_FMT_NV24,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_444YpCbCr8BiPlanarFullRange,
        full_range: true,
        pix_fmt: AV_PIX_FMT_NV24,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange,
        full_range: false,
        pix_fmt: AV_PIX_FMT_P410,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_444YpCbCr10BiPlanarFullRange,
        full_range: true,
        pix_fmt: AV_PIX_FMT_P410,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_444YpCbCr16BiPlanarVideoRange,
        full_range: false,
        pix_fmt: AV_PIX_FMT_P416,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_422YpCbCr8_yuvs,
        full_range: false,
        pix_fmt: AV_PIX_FMT_YUYV422,
    },
    CvPixFmtMap {
        cv_fmt: kCVPixelFormatType_16VersatileBayer,
        full_range: false,
        pix_fmt: AV_PIX_FMT_BAYER_RGGB16,
    },
];

/// `FF_ARRAY_ELEMS(cv_pix_fmts)` (22 with all guards compiled in).
pub const CV_PIX_FMTS_LEN: usize = CV_PIX_FMTS.len();

/// `static const enum AVPixelFormat supported_formats[]`.
///
/// Every `#ifdef` / `#if HAVE_*` entry is compiled in (modern SDK).
/// `FF_ARRAY_ELEMS(supported_formats) == 15`.
pub const SUPPORTED_FORMATS: &[i32] = &[
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_AYUV,
    AV_PIX_FMT_AYUV64,
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_UYVY422,
    AV_PIX_FMT_P010,
    AV_PIX_FMT_NV16,
    AV_PIX_FMT_P210,
    AV_PIX_FMT_P216,
    AV_PIX_FMT_NV24,
    AV_PIX_FMT_P410,
    AV_PIX_FMT_P416,
    AV_PIX_FMT_YUYV422,
    AV_PIX_FMT_BGRA,
    AV_PIX_FMT_BAYER_RGGB16,
];

/// `FF_ARRAY_ELEMS(supported_formats)` (15 with all guards compiled in).
pub const SUPPORTED_FORMATS_LEN: usize = SUPPORTED_FORMATS.len();

/// `typedef struct VTFramesContext { AVVTFramesContext p; CVPixelBufferPoolRef pool; }`.
///
/// The extra [`VTFramesContext::pool_handle`] field is the model's shared
/// handle to `pool` (deviation 2): it is what the `av_buffer_pool_init2`
/// allocator reads in place of C's `AVHWFramesContext *` opaque.
#[derive(Default)]
pub struct VTFramesContext {
    /// `AVVTFramesContext p` (public part, first member in C).
    pub p: AVVTFramesContext,
    /// `CVPixelBufferPoolRef pool`.
    pub pool: Option<Arc<CVPixelBufferPool>>,
    /// Model-only shared handle to `pool` (see deviation 2).
    pub pool_handle: Option<Arc<Mutex<Option<Arc<CVPixelBufferPool>>>>>,
}

impl std::fmt::Debug for VTFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VTFramesContext")
            .field("color_range", &self.p.color_range)
            .field("pool", &self.pool.is_some())
            .finish_non_exhaustive()
    }
}

// ======================================================================
// CoreVideo model — CF types
// ======================================================================

/// Model of a `CFDictionaryRef` value: the subset of CoreFoundation types
/// the C file creates (CFString, CFNumber SInt32/Int/Float32, CFDictionary,
/// CGColorSpace).
#[derive(Debug, Clone, PartialEq)]
pub enum CvAttachmentValue {
    /// `CFStringRef`.
    Str(String),
    /// `CFNumberRef` (`kCFNumberSInt32Type` / `kCFNumberIntType`).
    I32(i32),
    /// `CFNumberRef` (`kCFNumberFloat32Type`).
    F32(f32),
    /// `CFDictionaryRef`.
    Dict(CvDictionary),
    /// `CGColorSpaceRef`.
    ColorSpace(CgColorSpace),
}

impl CvAttachmentValue {
    /// The string contents (`CFStringGetCStringPtr` analogue), or `None`.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    /// The `Float32` contents, or `None`.
    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            _ => None,
        }
    }
}

/// Model of a `CFMutableDictionaryRef` (string-keyed; the C file only ever
/// uses string keys, via `kCFTypeDictionaryKeyCallBacks` /
/// `kCFCopyStringDictionaryKeyCallBacks`).
pub type CvDictionary = BTreeMap<String, CvAttachmentValue>;

/// `CFNumberCreate(allocator, kCFNumberSInt32Type, &v)` — model: never
/// fails (see module docs, allocation failure).
#[must_use]
pub fn cfnumber_create_i32(v: i32) -> Option<CvAttachmentValue> {
    Some(CvAttachmentValue::I32(v))
}

/// `CFNumberCreate(allocator, kCFNumberFloat32Type, &v)` — model: never
/// fails.
#[must_use]
pub fn cfnumber_create_f32(v: f32) -> Option<CvAttachmentValue> {
    Some(CvAttachmentValue::F32(v))
}

/// `CFDictionaryCreateMutable(allocator, n, ...)` — model: never fails
/// (returns `Some`), but keeps the C `NULL`-on-OOM shape so the callers'
/// `!ptr -> AVERROR(ENOMEM)` branches port literally.
#[must_use]
pub fn cfdictionary_create_mutable() -> Option<CvDictionary> {
    Some(CvDictionary::new())
}

/// `CGColorSpaceRef` model: the color space synthesized by
/// `CVImageBufferCreateColorSpaceFromAttachments` from an image buffer's
/// attachments.
#[derive(Debug, Clone, PartialEq)]
pub struct CgColorSpace {
    /// `kCVImageBufferColorPrimariesKey` value, when synthesizable.
    pub color_primaries: Option<String>,
    /// `kCVImageBufferTransferFunctionKey` value, when synthesizable.
    pub transfer_function: Option<String>,
    /// `kCVImageBufferYCbCrMatrixKey` value, when synthesizable.
    pub ycbcr_matrix: Option<String>,
    /// `kCVImageBufferGammaLevelKey` value, when present.
    pub gamma_level: Option<f32>,
    /// An ICC profile was present (the payload itself is not modelled).
    pub icc_profile: bool,
}

/// `CVImageBufferCreateColorSpaceFromAttachments(attachments)` (CVImageBuffer.h,
/// macOS 10.8+): synthesizes a color space from either an ICC profile or the
/// primaries + transfer + matrix triple (optionally gamma), per Apple's
/// documented contract.  Returns `None` when neither is present.
#[must_use]
pub fn cv_image_buffer_create_color_space_from_attachments(
    attachments: &CvDictionary,
) -> Option<CgColorSpace> {
    if attachments.contains_key(K_CVIMAGEBUFFER_ICC_PROFILE_KEY) {
        return Some(CgColorSpace {
            color_primaries: None,
            transfer_function: None,
            ycbcr_matrix: None,
            gamma_level: None,
            icc_profile: true,
        });
    }
    let pri = attachments
        .get(K_CVIMAGEBUFFER_COLOR_PRIMARIES_KEY)
        .and_then(CvAttachmentValue::as_str)?
        .to_string();
    let trc = attachments
        .get(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_KEY)
        .and_then(CvAttachmentValue::as_str)?
        .to_string();
    let mat = attachments
        .get(K_CVIMAGEBUFFER_YCBCR_MATRIX_KEY)
        .and_then(CvAttachmentValue::as_str)?
        .to_string();
    let gamma = attachments
        .get(K_CVIMAGEBUFFER_GAMMA_LEVEL_KEY)
        .and_then(CvAttachmentValue::as_f32);
    Some(CgColorSpace {
        color_primaries: Some(pri),
        transfer_function: Some(trc),
        ycbcr_matrix: Some(mat),
        gamma_level: gamma,
        icc_profile: false,
    })
}

// ======================================================================
// CoreVideo model — CVPixelBuffer / CVPixelBufferPool
// ======================================================================

/// One plane of a [`CVPixelBuffer`]: the model's answer to
/// `CVPixelBufferGetBaseAddressOfPlane` / `CVPixelBufferGetBytesPerRowOfPlane`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CvPlane {
    /// Offset of the plane inside the buffer's contiguous storage (the
    /// model's "base address").
    pub offset: usize,
    /// `CVPixelBufferGetBytesPerRowOfPlane`.
    pub bytes_per_row: usize,
    /// Height of the plane in rows.
    pub rows: usize,
}

/// Process-unique id assigned to every model pixel buffer (the model's
/// `CVPixelBufferRef` identity, mirrored into `frame.data_offset[3]`).
static NEXT_PIXEL_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

/// `CVPixelBufferRef` model: a refcounted CoreVideo pixel buffer with
/// plane storage, per-mode attachments and base-address lock state.
pub struct CVPixelBuffer {
    pixel_format: u32,
    width: usize,
    height: usize,
    planes: Vec<CvPlane>,
    /// Contiguous backing storage of all planes.  Interior mutability
    /// (`Mutex`) models CoreVideo's mutable base address: the crate's
    /// `AVFrame.buf[0]` is copy-on-write, so a mapped frame cannot share
    /// the storage `Arc` zero-copy (writing through `plane_mut` would COW
    /// it away from the pixel buffer).  The port therefore maps a snapshot
    /// and writes it back explicitly (see deviation 1 and
    /// [`vt_transfer_data_to`]).
    storage: Mutex<Vec<u8>>,
    /// Attachments per propagation mode: index 0 =
    /// `kCVAttachmentMode_ShouldNotPropagate`, 1 =
    /// `kCVAttachmentMode_ShouldPropagate`.
    attachments: [Mutex<CvDictionary>; 2],
    /// `CVPixelBufferLockBaseAddress` flags (0 = unlocked).
    lock_flags: AtomicU64,
    /// Model id (see [`NEXT_PIXEL_BUFFER_ID`]).
    id: u64,
}

impl std::fmt::Debug for CVPixelBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CVPixelBuffer")
            .field("id", &self.id)
            .field("pixel_format", &av_fourcc_make_string(self.pixel_format))
            .field("width", &self.width)
            .field("height", &self.height)
            .field("planes", &self.planes)
            .finish_non_exhaustive()
    }
}

impl CVPixelBuffer {
    /// The model pixel-buffer id (`frame.data_offset[3]` mirror).
    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// A snapshot of the plane storage (the model's
    /// `CVPixelBufferGetBaseAddress` view).  Mapped frames are built from
    /// this snapshot (see the struct docs).
    #[must_use]
    pub fn storage_snapshot(&self) -> Vec<u8> {
        self.storage.lock().expect("pixel buffer storage").clone()
    }

    /// The storage length (the plane layout's total size).
    #[must_use]
    pub fn storage_len(&self) -> usize {
        self.storage.lock().expect("pixel buffer storage").len()
    }

    /// Write `data` back into the storage (the model's write-through of a
    /// writable mapping; `data.len()` must equal [`CVPixelBuffer::storage_len`]).
    pub fn write_storage(&self, data: &[u8]) {
        let mut storage = self.storage.lock().expect("pixel buffer storage");
        assert_eq!(data.len(), storage.len(), "write-back size mismatch");
        storage.copy_from_slice(data);
    }

    /// The plane layout.
    #[must_use]
    pub fn planes(&self) -> &[CvPlane] {
        &self.planes
    }
}

/// `CVPixelBufferPoolRef` model: creation attributes plus the cache of
/// returned pixel buffers (`CVPixelBufferPoolCreatePixelBuffer` reuses them).
pub struct CVPixelBufferPool {
    attributes: CvDictionary,
    cache: Mutex<Vec<Arc<CVPixelBuffer>>>,
}

impl std::fmt::Debug for CVPixelBufferPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CVPixelBufferPool")
            .field("attributes", &self.attributes)
            .finish_non_exhaustive()
    }
}

impl CVPixelBufferPool {
    /// The creation attributes (`CVPixelBufferPoolCopyCreationAttributes`
    /// analogue, for tests).
    #[must_use]
    pub fn attributes(&self) -> &CvDictionary {
        &self.attributes
    }
}

/// The opaque of the pool-allocated `AVBufferRef`s (C: the data pointer is
/// the `CVPixelBufferRef` itself; see deviation 1).  The free callback
/// returns the pixel buffer to its pool's cache (`CVPixelBufferRelease`).
struct PixelBufferOwner {
    pixbuf: Arc<CVPixelBuffer>,
    pool: Arc<CVPixelBufferPool>,
}

/// The opaque of the `av_buffer_pool_init2` pool (C: the
/// `AVHWFramesContext *` itself; see deviation 2).
struct VtPoolOpaque {
    pool: Arc<Mutex<Option<Arc<CVPixelBufferPool>>>>,
}

/// Natural plane layout of every CoreVideo pixel format the C file can
/// create (see module docs: unpadded rows).  Returns `None` for formats
/// outside [`CV_PIX_FMTS`] (CoreVideo would reject them at pool creation).
fn cv_plane_layout(pixel_format: u32, width: usize, height: usize) -> Option<Vec<CvPlane>> {
    if width == 0 || height == 0 {
        return None;
    }
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let mut planes = Vec::new();
    let mut offset = 0usize;
    let mut push = |bytes_per_row: usize, rows: usize| {
        planes.push(CvPlane {
            offset,
            bytes_per_row,
            rows,
        });
        offset += bytes_per_row * rows;
    };
    match pixel_format {
        // Planar 8-bit 4:2:0 (Y, Cb, Cr).
        kCVPixelFormatType_420YpCbCr8Planar | kCVPixelFormatType_420YpCbCr8PlanarFullRange => {
            push(width, height);
            push(cw, ch);
            push(cw, ch);
        }
        // Packed 8-bit 4:2:2 (Cb Y0 Cr Y1 / Y0 Cb Y1 Cr).
        kCVPixelFormatType_422YpCbCr8 | kCVPixelFormatType_422YpCbCr8_yuvs => {
            push(2 * width, height);
        }
        // Packed 32-bit BGRA.
        kCVPixelFormatType_32BGRA => {
            push(4 * width, height);
        }
        // Bi-planar 8-bit 4:2:0 (Y, interleaved CbCr).
        kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        | kCVPixelFormatType_420YpCbCr8BiPlanarFullRange => {
            push(width, height);
            push(2 * cw, ch);
        }
        // Packed 4:4:4:4 8-bit / 16-bit.
        kCVPixelFormatType_4444AYpCbCr8 => {
            push(4 * width, height);
        }
        kCVPixelFormatType_4444AYpCbCr16 => {
            push(8 * width, height);
        }
        // Bi-planar 10-bit 4:2:0 (16-bit samples, interleaved CbCr).
        kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        | kCVPixelFormatType_420YpCbCr10BiPlanarFullRange => {
            push(2 * width, height);
            push(4 * cw, ch);
        }
        // Bi-planar 8-bit 4:2:2 (chroma at full height).
        kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange
        | kCVPixelFormatType_422YpCbCr8BiPlanarFullRange => {
            push(width, height);
            push(2 * cw, height);
        }
        // Bi-planar 10/16-bit 4:2:2.
        kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange
        | kCVPixelFormatType_422YpCbCr10BiPlanarFullRange
        | kCVPixelFormatType_422YpCbCr16BiPlanarVideoRange => {
            push(2 * width, height);
            push(4 * cw, height);
        }
        // Bi-planar 8-bit 4:4:4.
        kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange
        | kCVPixelFormatType_444YpCbCr8BiPlanarFullRange => {
            push(width, height);
            push(2 * width, height);
        }
        // Bi-planar 10/16-bit 4:4:4.
        kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange
        | kCVPixelFormatType_444YpCbCr10BiPlanarFullRange
        | kCVPixelFormatType_444YpCbCr16BiPlanarVideoRange => {
            push(2 * width, height);
            push(4 * width, height);
        }
        // Single-plane 16-bit versatile Bayer.
        kCVPixelFormatType_16VersatileBayer => {
            push(2 * width, height);
        }
        _ => return None,
    }
    Some(planes)
}

/// `CVPixelBufferPoolCreate(NULL, NULL, attributes, &pool)` — model.
///
/// Validates the pixel format / dimensions (CoreVideo rejects unknown
/// formats and non-positive sizes) and returns the pool.  Allocation
/// failure is not modelled (see module docs).
pub fn cv_pixel_buffer_pool_create(
    attributes: &CvDictionary,
) -> Result<Arc<CVPixelBufferPool>, CVReturn> {
    let pixel_format = match attributes.get(K_CVPIXELBUFFER_PIXEL_FORMAT_TYPE_KEY) {
        Some(CvAttachmentValue::I32(v)) => *v as u32,
        _ => return Err(kCVReturnInvalidPixelFormat),
    };
    let width = match attributes.get(K_CVPIXELBUFFER_WIDTH_KEY) {
        Some(CvAttachmentValue::I32(v)) => *v,
        _ => return Err(kCVReturnInvalidSize),
    };
    let height = match attributes.get(K_CVPIXELBUFFER_HEIGHT_KEY) {
        Some(CvAttachmentValue::I32(v)) => *v,
        _ => return Err(kCVReturnInvalidSize),
    };
    if width <= 0 || height <= 0 {
        return Err(kCVReturnInvalidSize);
    }
    if cv_plane_layout(pixel_format, width as usize, height as usize).is_none() {
        return Err(kCVReturnInvalidPixelFormat);
    }
    Ok(Arc::new(CVPixelBufferPool {
        attributes: attributes.clone(),
        cache: Mutex::new(Vec::new()),
    }))
}

/// `CVPixelBufferPoolCreatePixelBuffer(NULL, pool, &pixbuf)` — model:
/// reuses a cached pixel buffer or creates a fresh one from the pool
/// attributes.
pub fn cv_pixel_buffer_pool_create_pixel_buffer(
    pool: &Arc<CVPixelBufferPool>,
) -> Option<Arc<CVPixelBuffer>> {
    if let Some(pixbuf) = pool.cache.lock().expect("pixel buffer pool cache").pop() {
        return Some(pixbuf);
    }
    let attributes = &pool.attributes;
    let pixel_format = match attributes.get(K_CVPIXELBUFFER_PIXEL_FORMAT_TYPE_KEY) {
        Some(CvAttachmentValue::I32(v)) => *v as u32,
        _ => return None,
    };
    let width = match attributes.get(K_CVPIXELBUFFER_WIDTH_KEY) {
        Some(CvAttachmentValue::I32(v)) => *v,
        _ => return None,
    };
    let height = match attributes.get(K_CVPIXELBUFFER_HEIGHT_KEY) {
        Some(CvAttachmentValue::I32(v)) => *v,
        _ => return None,
    };
    let planes = cv_plane_layout(pixel_format, width as usize, height as usize)?;
    let storage_len = planes
        .iter()
        .map(|p| p.bytes_per_row * p.rows)
        .sum();
    let id = NEXT_PIXEL_BUFFER_ID.fetch_add(1, Ordering::Relaxed);
    Some(Arc::new(CVPixelBuffer {
        pixel_format,
        width: width as usize,
        height: height as usize,
        planes,
        storage: Mutex::new(vec![0u8; storage_len]),
        attachments: [Mutex::new(CvDictionary::new()), Mutex::new(CvDictionary::new())],
        lock_flags: AtomicU64::new(0),
        id,
    }))
}

/// `CVPixelBufferRelease(pixbuf)` — model: the free callback of the
/// pool-allocated `AVBufferRef` returns the pixel buffer to the pool cache
/// (the `Arc` drop when the last reference goes away deallocates it).
pub fn videotoolbox_buffer_release(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    _data: Vec<u8>,
) {
    let Some(opaque) = opaque else {
        return;
    };
    let Some(owner) = opaque.downcast_ref::<PixelBufferOwner>() else {
        return;
    };
    owner
        .pool
        .cache
        .lock()
        .expect("pixel buffer pool cache")
        .push(Arc::clone(&owner.pixbuf));
}

/// `CVPixelBufferPoolRelease(pool)` — model: drop the context's reference
/// (the pool survives while pixel buffers hold their own `Arc`, see
/// deviation 5).
pub fn cv_pixel_buffer_pool_release(pool: &mut Option<Arc<CVPixelBufferPool>>) {
    *pool = None;
}

// --- CVPixelBuffer accessors (the model's CoreVideo API surface) --------

/// `CVPixelBufferGetPixelFormatType(pixbuf)`.
#[must_use]
pub fn cv_pixel_buffer_get_pixel_format_type(pixbuf: &CVPixelBuffer) -> u32 {
    pixbuf.pixel_format
}

/// `CVPixelBufferGetWidth(pixbuf)` (`size_t`).
#[must_use]
pub fn cv_pixel_buffer_get_width(pixbuf: &CVPixelBuffer) -> usize {
    pixbuf.width
}

/// `CVPixelBufferGetHeight(pixbuf)` (`size_t`).
#[must_use]
pub fn cv_pixel_buffer_get_height(pixbuf: &CVPixelBuffer) -> usize {
    pixbuf.height
}

/// `CVPixelBufferIsPlanar(pixbuf)`.
#[must_use]
pub fn cv_pixel_buffer_is_planar(pixbuf: &CVPixelBuffer) -> bool {
    pixbuf.planes.len() > 1
}

/// `CVPixelBufferGetPlaneCount(pixbuf)` (only called when planar, as in C).
#[must_use]
pub fn cv_pixel_buffer_get_plane_count(pixbuf: &CVPixelBuffer) -> usize {
    pixbuf.planes.len()
}

/// `CVPixelBufferGetBaseAddressOfPlane(pixbuf, plane)` — model: the plane
/// offset inside the shared storage.
#[must_use]
pub fn cv_pixel_buffer_get_base_address_of_plane(pixbuf: &CVPixelBuffer, plane: usize) -> usize {
    pixbuf.planes.get(plane).map_or(0, |p| p.offset)
}

/// `CVPixelBufferGetBytesPerRowOfPlane(pixbuf, plane)`.
#[must_use]
pub fn cv_pixel_buffer_get_bytes_per_row_of_plane(pixbuf: &CVPixelBuffer, plane: usize) -> usize {
    pixbuf.planes.get(plane).map_or(0, |p| p.bytes_per_row)
}

/// `CVPixelBufferGetBaseAddress(pixbuf)` (non-planar; the storage start).
#[must_use]
pub fn cv_pixel_buffer_get_base_address(pixbuf: &CVPixelBuffer) -> usize {
    let _ = pixbuf;
    0
}

/// `CVPixelBufferGetBytesPerRow(pixbuf)` (non-planar).
#[must_use]
pub fn cv_pixel_buffer_get_bytes_per_row(pixbuf: &CVPixelBuffer) -> usize {
    pixbuf.planes.first().map_or(0, |p| p.bytes_per_row)
}

/// `CVPixelBufferLockBaseAddress(pixbuf, lockFlags)` — model: records the
/// flags (the C file only ever locks with 0 or `kCVPixelBufferLock_ReadOnly`).
pub fn cv_pixel_buffer_lock_base_address(pixbuf: &CVPixelBuffer, lock_flags: u64) -> CVReturn {
    pixbuf
        .lock_flags
        .store(lock_flags, Ordering::SeqCst);
    kCVReturnSuccess
}

/// `CVPixelBufferUnlockBaseAddress(pixbuf, unlockFlags)` — model: clears
/// the lock state.
pub fn cv_pixel_buffer_unlock_base_address(pixbuf: &CVPixelBuffer, unlock_flags: u64) -> CVReturn {
    let _ = unlock_flags;
    pixbuf.lock_flags.store(0, Ordering::SeqCst);
    kCVReturnSuccess
}

/// The model's lock state (test/debug helper; C has no public getter).
#[must_use]
pub fn cv_pixel_buffer_get_lock_flags(pixbuf: &CVPixelBuffer) -> u64 {
    pixbuf.lock_flags.load(Ordering::SeqCst)
}

/// `CVBufferSetAttachment(pixbuf, key, value, attachment_mode)`.
pub fn cv_buffer_set_attachment(
    pixbuf: &CVPixelBuffer,
    key: &str,
    value: CvAttachmentValue,
    attachment_mode: u32,
) {
    let idx = attachment_mode_index(attachment_mode);
    pixbuf.attachments[idx]
        .lock()
        .expect("pixel buffer attachments")
        .insert(key.to_string(), value);
}

/// `CVBufferRemoveAttachment(pixbuf, key, attachment_mode)`.
pub fn cv_buffer_remove_attachment(
    pixbuf: &CVPixelBuffer,
    key: &str,
    attachment_mode: u32,
) {
    let idx = attachment_mode_index(attachment_mode);
    pixbuf.attachments[idx]
        .lock()
        .expect("pixel buffer attachments")
        .remove(key);
}

/// `CVBufferGetAttachments(pixbuf, attachment_mode)` /
/// `CVBufferCopyAttachments` — model: a clone of the mode's dictionary.
#[must_use]
pub fn cv_buffer_copy_attachments(pixbuf: &CVPixelBuffer, attachment_mode: u32) -> CvDictionary {
    let idx = attachment_mode_index(attachment_mode);
    pixbuf.attachments[idx]
        .lock()
        .expect("pixel buffer attachments")
        .clone()
}

/// `CVBufferHasAttachment(pixbuf, key, attachment_mode)` (test helper).
#[must_use]
pub fn cv_buffer_has_attachment(pixbuf: &CVPixelBuffer, key: &str, attachment_mode: u32) -> bool {
    let idx = attachment_mode_index(attachment_mode);
    pixbuf.attachments[idx]
        .lock()
        .expect("pixel buffer attachments")
        .contains_key(key)
}

fn attachment_mode_index(attachment_mode: u32) -> usize {
    // C: kCVAttachmentMode_ShouldPropagate == 1 selects the propagated
    // attachments; every other value selects the non-propagated ones.
    if attachment_mode == kCVAttachmentMode_ShouldPropagate {
        1
    } else {
        0
    }
}

// ======================================================================
// libavutil/hwcontext_videotoolbox.c — functions
// ======================================================================

/// `av_malloc_array(nmemb, sizeof(enum AVPixelFormat))` for a typed
/// `Vec<i32>`: the `av_size_mult` overflow check, the process-wide
/// `av_max_alloc` gate and OOM -> `None` are reproduced exactly (as in the
/// VDPAU port).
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

/// `av_get_pix_fmt_name()` returning NULL for unknown formats; C's
/// `printf("%s", NULL)` prints `(null)` (glibc and MSVC), reproduced here.
fn pix_fmt_name_or_null(fmt: i32) -> &'static str {
    av_pix_fmt_name(fmt).unwrap_or("(null)")
}

/// Downcast helpers for the `void *hwctx` fields (C casts without checking;
/// a mismatch is UB there and a panic here).
#[allow(dead_code)] // `frames_priv` is used by the oracle tests only
fn frames_priv(ctx: &AVHWFramesContext) -> &VTFramesContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_ref::<VTFramesContext>()
        .expect("hwctx must be a VTFramesContext")
}

fn frames_priv_mut(ctx: &mut AVHWFramesContext) -> &mut VTFramesContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_mut::<VTFramesContext>()
        .expect("hwctx must be a VTFramesContext")
}

/// Recover the model pixel buffer from a VideoToolbox frame (deviation 1).
///
/// C: `CVPixelBufferRef pixbuf = (CVPixelBufferRef)frame->data[3];` — the
/// handle is the buffer data pointer; here it is the owning `AVBufferRef`'s
/// opaque.  Returns `None` when the frame carries no pool buffer (C would
/// read a garbage handle).
#[must_use]
pub fn vt_frame_pixbuf(frame: &AVFrame) -> Option<Arc<CVPixelBuffer>> {
    let buf = frame.opaque.get::<AVBufferRef>()?;
    // The frame's buffer came from `av_buffer_pool_get`, so its opaque is
    // the crate's `PoolRelease`; the allocator's `PixelBufferOwner` is read
    // back with `av_buffer_pool_buffer_get_opaque` (see
    // `vt_frame_pixbuf_from_buf`).
    let opaque = av_buffer_pool_buffer_get_opaque(buf)?;
    let owner = opaque.downcast_ref::<PixelBufferOwner>()?;
    Some(Arc::clone(&owner.pixbuf))
}

/// `static int vt_frames_get_constraints(AVHWDeviceContext *ctx, const void *hwconfig, AVHWFramesConstraints *constraints)`.
pub fn vt_frames_get_constraints(
    _ctx: &mut AVHWDeviceContext,
    _hwconfig: Option<&(dyn Any + Send + Sync)>,
    constraints: &mut AVHWFramesConstraints,
) -> i32 {
    // constraints->valid_sw_formats = av_malloc_array(FF_ARRAY_ELEMS(supported_formats) + 1, ...);
    let mut valid_sw_formats = match av_malloc_array_i32(SUPPORTED_FORMATS_LEN + 1) {
        Some(v) => v,
        None => {
            constraints.valid_sw_formats = None;
            return AVERROR_ENOMEM;
        }
    };

    for (i, fmt) in SUPPORTED_FORMATS.iter().enumerate() {
        valid_sw_formats[i] = *fmt;
    }
    valid_sw_formats[SUPPORTED_FORMATS_LEN] = AV_PIX_FMT_NONE;
    constraints.valid_sw_formats = Some(valid_sw_formats);

    // constraints->valid_hw_formats = av_malloc_array(2, ...);
    let mut valid_hw_formats = match av_malloc_array_i32(2) {
        Some(v) => v,
        None => {
            constraints.valid_hw_formats = None;
            return AVERROR_ENOMEM;
        }
    };
    valid_hw_formats[0] = AV_PIX_FMT_VIDEOTOOLBOX;
    valid_hw_formats[1] = AV_PIX_FMT_NONE;
    constraints.valid_hw_formats = Some(valid_hw_formats);

    0
}

/// `enum AVPixelFormat av_map_videotoolbox_format_to_pixfmt(uint32_t cv_fmt)`.
pub fn av_map_videotoolbox_format_to_pixfmt(cv_fmt: u32) -> i32 {
    for entry in CV_PIX_FMTS {
        if entry.cv_fmt == cv_fmt {
            return entry.pix_fmt;
        }
    }
    AV_PIX_FMT_NONE
}

/// `static uint32_t vt_format_from_pixfmt(enum AVPixelFormat pix_fmt, enum AVColorRange range)`.
pub fn vt_format_from_pixfmt(pix_fmt: i32, range: i32) -> u32 {
    for entry in CV_PIX_FMTS {
        if entry.pix_fmt == pix_fmt {
            let full_range = range == AVCOL_RANGE_JPEG;

            // Don't care if unspecified
            if range == AVCOL_RANGE_UNSPECIFIED {
                return entry.cv_fmt;
            }

            if entry.full_range == full_range {
                return entry.cv_fmt;
            }
        }
    }
    0
}

/// `uint32_t av_map_videotoolbox_format_from_pixfmt(enum AVPixelFormat pix_fmt)`.
pub fn av_map_videotoolbox_format_from_pixfmt(pix_fmt: i32) -> u32 {
    av_map_videotoolbox_format_from_pixfmt2(pix_fmt, false)
}

/// `uint32_t av_map_videotoolbox_format_from_pixfmt2(enum AVPixelFormat pix_fmt, bool full_range)`.
pub fn av_map_videotoolbox_format_from_pixfmt2(pix_fmt: i32, full_range: bool) -> u32 {
    vt_format_from_pixfmt(
        pix_fmt,
        if full_range {
            AVCOL_RANGE_JPEG
        } else {
            AVCOL_RANGE_MPEG
        },
    )
}

/// `static int vt_pool_alloc(AVHWFramesContext *ctx)`.
pub fn vt_pool_alloc(ctx: &mut AVHWFramesContext) -> i32 {
    // Copy the fields the C code reads through ctx before borrowing hwctx.
    let sw_format = ctx.sw_format;
    let width = ctx.width;
    let height = ctx.height;
    let fctx = frames_priv_mut(ctx);
    let color_range = fctx.p.color_range;

    // attributes = CFDictionaryCreateMutable(NULL, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    let mut attributes = cfdictionary_create_mutable()
        .expect("CFDictionaryCreateMutable (allocation failure not modelled)");

    let cv_pixfmt = vt_format_from_pixfmt(sw_format, color_range);
    // pixfmt = CFNumberCreate(NULL, kCFNumberSInt32Type, &cv_pixfmt);
    let pixfmt = cfnumber_create_i32(cv_pixfmt as i32);
    // CFDictionarySetValue(attributes, kCVPixelBufferPixelFormatTypeKey, pixfmt);
    attributes.insert(
        K_CVPIXELBUFFER_PIXEL_FORMAT_TYPE_KEY.to_string(),
        pixfmt.expect("CFNumberCreate (allocation failure not modelled)"),
    );

    // iosurface_properties = CFDictionaryCreateMutable(NULL, 0, ...);
    let iosurface_properties = cfdictionary_create_mutable()
        .expect("CFDictionaryCreateMutable (allocation failure not modelled)");
    attributes.insert(
        K_CVPIXELBUFFER_IOSURFACE_PROPERTIES_KEY.to_string(),
        CvAttachmentValue::Dict(iosurface_properties),
    );

    // w = CFNumberCreate(NULL, kCFNumberSInt32Type, &ctx->width);
    let w = cfnumber_create_i32(width);
    // h = CFNumberCreate(NULL, kCFNumberSInt32Type, &ctx->height);
    let h = cfnumber_create_i32(height);
    attributes.insert(
        K_CVPIXELBUFFER_WIDTH_KEY.to_string(),
        w.expect("CFNumberCreate (allocation failure not modelled)"),
    );
    attributes.insert(
        K_CVPIXELBUFFER_HEIGHT_KEY.to_string(),
        h.expect("CFNumberCreate (allocation failure not modelled)"),
    );

    // err = CVPixelBufferPoolCreate(NULL, NULL, attributes, &fctx->pool);
    match cv_pixel_buffer_pool_create(&attributes) {
        Ok(pool) => {
            fctx.pool = Some(Arc::clone(&pool));
            if let Some(handle) = &fctx.pool_handle {
                *handle.lock().expect("vt pool handle") = Some(pool);
            }
            0
        }
        Err(err) => {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Error creating CVPixelBufferPool: {err}\n"),
            );
            AVERROR_EXTERNAL
        }
    }
}

/// `static AVBufferRef *vt_pool_alloc_buffer(void *opaque, size_t size)`.
pub fn vt_pool_alloc_buffer(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    _size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let o = opaque.downcast_ref::<VtPoolOpaque>()?;
    let pool = o.pool.lock().expect("vt pool handle").clone()?;

    // err = CVPixelBufferPoolCreatePixelBuffer(NULL, fctx->pool, &pixbuf);
    let pixbuf = cv_pixel_buffer_pool_create_pixel_buffer(&pool).or_else(|| {
        av_log(
            None,
            AV_LOG_ERROR,
            "Failed to create pixel buffer from pool: -6680\n",
        );
        None
    })?;

    // C: buf = av_buffer_create((uint8_t *)pixbuf, size, videotoolbox_buffer_release, NULL, 0);
    // Model: the pixel buffer rides in the opaque (deviation 1); the data
    // vector is empty because nothing in the VideoToolbox code reads
    // `buf->data` as bytes (C reads it as the CVPixelBufferRef pointer).
    let owner: Box<dyn Any + Send + Sync> = Box::new(PixelBufferOwner {
        pixbuf: Arc::clone(&pixbuf),
        pool: Arc::clone(&pool),
    });
    av_buffer_create(Vec::new(), Some(videotoolbox_buffer_release), Some(owner), 0)
}

/// `static void vt_frames_uninit(AVHWFramesContext *ctx)`.
pub fn vt_frames_uninit(ctx: &mut AVHWFramesContext) {
    let fctx = frames_priv_mut(ctx);
    if fctx.pool.is_some() {
        // CVPixelBufferPoolRelease(fctx->pool);
        cv_pixel_buffer_pool_release(&mut fctx.pool);
    }
}

/// Core glue (hwcontext.c `av_hwframe_ctx_init()` tail, provisional):
/// `if (ctxi->pool_internal && !ctx->pool) ctx->pool = ctxi->pool_internal;`.
///
/// The VideoToolbox backend's [`vt_frames_init`] only fills `pool_internal`
/// (exactly like C); the core adopts it as the public `pool`.  Callers drive
/// the two-step flow explicitly: `vt_frames_init(ctx)` then
/// `vt_frames_ctx_adopt_pool(ctx)`.
pub fn vt_frames_ctx_adopt_pool(ctx: &mut AVHWFramesContext) {
    if ctx.pool.is_none() {
        ctx.pool = ctx.pool_internal.clone();
    }
}

/// `static int vt_frames_init(AVHWFramesContext *ctx)`.
pub fn vt_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    let sw_format = ctx.sw_format;
    let pool_present = ctx.pool.is_some();

    let mut found = false;
    for fmt in SUPPORTED_FORMATS {
        if *fmt == sw_format {
            found = true;
            break;
        }
    }
    if !found {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Pixel format '{}' is not supported\n",
                pix_fmt_name_or_null(sw_format)
            ),
        );
        return AVERROR_ENOSYS;
    }

    if !pool_present {
        // ffhwframesctx(ctx)->pool_internal =
        //     av_buffer_pool_init2(sizeof(CVPixelBufferRef), ctx, vt_pool_alloc_buffer, NULL);
        let handle: Arc<Mutex<Option<Arc<CVPixelBufferPool>>>> =
            Arc::new(Mutex::new(None));
        let opaque: Box<dyn Any + Send + Sync> = Box::new(VtPoolOpaque {
            pool: Arc::clone(&handle),
        });
        let pool = match av_buffer_pool_init2(
            core::mem::size_of::<usize>(), // sizeof(CVPixelBufferRef)
            Some(opaque),
            vt_pool_alloc_buffer,
            None,
        ) {
            Some(pool) => pool,
            None => return AVERROR_ENOMEM,
        };
        ctx.pool_internal = Some(Arc::new(pool));
        frames_priv_mut(ctx).pool_handle = Some(handle);
    }

    let ret = vt_pool_alloc(ctx);
    if ret < 0 {
        return ret;
    }

    0
}

/// `static int vt_get_buffer(AVHWFramesContext *ctx, AVFrame *frame)`.
pub fn vt_get_buffer(ctx: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    let pool = ctx
        .pool
        .as_ref()
        .expect("ctx->pool must be set (run vt_frames_ctx_adopt_pool)");
    let Some(buf) = av_buffer_pool_get(pool) else {
        return AVERROR_ENOMEM;
    };

    // C: frame->data[3] = frame->buf[0]->data; — the pixel buffer handle IS
    // the data pointer.  Model: the id is mirrored into data_offset[3], a
    // snapshot of the plane storage is placed in buf[0] and the owning
    // AVBufferRef rides in opaque (deviation 1).  The buf[0] snapshot is
    // never read as pixels by the VideoToolbox code (C reads buf[0]->data
    // as the CVPixelBufferRef pointer).
    let pixbuf = vt_frame_pixbuf_from_buf(&buf).expect("pool buffer must carry a CVPixelBuffer");
    frame.buf[0] = Some(AVBuffer::from_bytes(&pixbuf.storage_snapshot()));
    frame.data_offset[3] = pixbuf.id() as usize;
    frame.opaque = AVOpaque::new(buf);
    frame.format = AV_PIX_FMT_VIDEOTOOLBOX;
    frame.width = ctx.width;
    frame.height = ctx.height;

    0
}

/// The pixel buffer owned by a pool-allocated `AVBufferRef` (helper for
/// [`vt_get_buffer`]).
///
/// The crate's `av_buffer_pool_get` re-wraps the allocator's `AVBufferRef`
/// with its own `pool_release_buffer` free callback and a `PoolRelease`
/// opaque (the allocator's opaque is nested inside), so the original
/// `PixelBufferOwner` is read back with `av_buffer_pool_buffer_get_opaque`
/// (the `av_buffer_pool_buffer_get_opaque()` accessor of buffer.h).
fn vt_frame_pixbuf_from_buf(buf: &AVBufferRef) -> Option<Arc<CVPixelBuffer>> {
    let opaque = av_buffer_pool_buffer_get_opaque(buf)?;
    let owner = opaque.downcast_ref::<PixelBufferOwner>()?;
    Some(Arc::clone(&owner.pixbuf))
}

/// `static int vt_transfer_get_formats(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub fn vt_transfer_get_formats(
    ctx: &mut AVHWFramesContext,
    _dir: AVHWFrameTransferDirection,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    // enum AVPixelFormat *fmts = av_malloc_array(2, sizeof(*fmts));
    let mut fmts = match av_malloc_array_i32(2) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };

    fmts[0] = ctx.sw_format;
    fmts[1] = AV_PIX_FMT_NONE;

    *formats = Some(fmts);
    0
}

/// `static void vt_unmap(AVHWFramesContext *ctx, HWMapDescriptor *hwmap)`.
///
/// The C `ctx` parameter is unused upstream and dropped (deviation 4).
pub fn vt_unmap(hwmap: &mut HWMapDescriptor) {
    // C: CVPixelBufferRef pixbuf = (CVPixelBufferRef)hwmap->source->data[3];
    let Some(pixbuf) = vt_frame_pixbuf(&hwmap.source) else {
        // C would read a garbage handle; the model's source frame always
        // carries a pool buffer.
        return;
    };
    // CVPixelBufferUnlockBaseAddress(pixbuf, (uintptr_t)hwmap->priv);
    cv_pixel_buffer_unlock_base_address(&pixbuf, hwmap.priv_);
}

/// `static int vt_pixbuf_set_par(void *log_ctx, CVPixelBufferRef pixbuf, const AVFrame *src)`.
pub fn vt_pixbuf_set_par(
    _log_ctx: Option<&OptObject>,
    pixbuf: &Arc<CVPixelBuffer>,
    src: &AVFrame,
) -> i32 {
    // AVRational avpar = src->sample_aspect_ratio;
    let avpar = src.sample_aspect_ratio;

    if avpar.num == 0 {
        // CVBufferRemoveAttachment(pixbuf, kCVImageBufferPixelAspectRatioKey);
        cv_buffer_remove_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_KEY,
            kCVAttachmentMode_ShouldPropagate,
        );
        return 0;
    }

    // av_reduce(&avpar.num, &avpar.den, avpar.num, avpar.den, 0xFFFFFFFF);
    let (num, den, _exact) = av_reduce(
        avpar.num as i64,
        avpar.den as i64,
        0xFFFF_FFFF,
    );

    // num = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &avpar.num);
    let num = cfnumber_create_i32(num);
    // den = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &avpar.den);
    let den = cfnumber_create_i32(den);
    // par = CFDictionaryCreateMutable(kCFAllocatorDefault, 2, &kCFCopyStringDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    let par = cfdictionary_create_mutable();

    // C: if (!par || !num || !den) {
    //        if (par) CFRelease(par);
    //        if (num) CFRelease(num);
    //        if (den) CFRelease(den);
    //        return AVERROR(ENOMEM);
    //    }
    // (the model allocator never fails; the branch is kept for fidelity)
    if par.is_none() || num.is_none() || den.is_none() {
        return AVERROR_ENOMEM;
    }
    let mut par = par.expect("CFDictionaryCreateMutable (allocation failure not modelled)");

    // CFDictionarySetValue(par, kCVImageBufferPixelAspectRatioHorizontalSpacingKey, num);
    par.insert(
        K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_HORIZONTAL_SPACING_KEY.to_string(),
        num.expect("CFNumberCreate (allocation failure not modelled)"),
    );
    // CFDictionarySetValue(par, kCVImageBufferPixelAspectRatioVerticalSpacingKey, den);
    par.insert(
        K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_VERTICAL_SPACING_KEY.to_string(),
        den.expect("CFNumberCreate (allocation failure not modelled)"),
    );

    // CVBufferSetAttachment(pixbuf, kCVImageBufferPixelAspectRatioKey, par, kCVAttachmentMode_ShouldPropagate);
    cv_buffer_set_attachment(
        pixbuf,
        K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_KEY,
        CvAttachmentValue::Dict(par),
        kCVAttachmentMode_ShouldPropagate,
    );

    0
}

/// `CFStringRef av_map_videotoolbox_chroma_loc_from_av(enum AVChromaLocation loc)`.
///
/// C returns a borrowed CoreVideo constant; the port returns an owned
/// `String` (no `CFRelease` needed).
pub fn av_map_videotoolbox_chroma_loc_from_av(loc: i32) -> Option<String> {
    let s = match loc {
        AVCHROMA_LOC_LEFT => K_CVIMAGEBUFFER_CHROMA_LOCATION_LEFT,
        AVCHROMA_LOC_CENTER => K_CVIMAGEBUFFER_CHROMA_LOCATION_CENTER,
        AVCHROMA_LOC_TOP => K_CVIMAGEBUFFER_CHROMA_LOCATION_TOP,
        AVCHROMA_LOC_BOTTOM => K_CVIMAGEBUFFER_CHROMA_LOCATION_BOTTOM,
        AVCHROMA_LOC_TOPLEFT => K_CVIMAGEBUFFER_CHROMA_LOCATION_TOPLEFT,
        AVCHROMA_LOC_BOTTOMLEFT => K_CVIMAGEBUFFER_CHROMA_LOCATION_BOTTOMLEFT,
        _ => return None,
    };
    Some(s.to_string())
}

/// `static int vt_pixbuf_set_chromaloc(void *log_ctx, CVPixelBufferRef pixbuf, const AVFrame *src)`.
pub fn vt_pixbuf_set_chromaloc(
    _log_ctx: Option<&OptObject>,
    pixbuf: &Arc<CVPixelBuffer>,
    src: &AVFrame,
) -> i32 {
    // CFStringRef loc = av_map_videotoolbox_chroma_loc_from_av(src->chroma_location);
    let loc = av_map_videotoolbox_chroma_loc_from_av(src.chroma_location);

    if let Some(loc) = loc {
        // CVBufferSetAttachment(pixbuf, kCVImageBufferChromaLocationTopFieldKey, loc, kCVAttachmentMode_ShouldPropagate);
        cv_buffer_set_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_CHROMA_LOCATION_TOP_FIELD_KEY,
            CvAttachmentValue::Str(loc),
            kCVAttachmentMode_ShouldPropagate,
        );
    } else {
        // CVBufferRemoveAttachment(pixbuf, kCVImageBufferChromaLocationTopFieldKey);
        cv_buffer_remove_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_CHROMA_LOCATION_TOP_FIELD_KEY,
            kCVAttachmentMode_ShouldPropagate,
        );
    }

    0
}

/// The model of Apple's `CVYCbCrMatrixGetStringForIntegerCodePoint` (the
/// `default:` branch of [`av_map_videotoolbox_color_matrix_from_av`]); see
/// the module docs for the evidence and the documented limit.
///
/// Named constants for the four CoreVideo matrix strings; `NULL` for
/// codepoints Apple does not recognize: `0` (RGB — proven by upstream
/// commit `a1976e96`), `2` (unknown, Apple documentation), `3` (reserved)
/// and everything outside the H.273 matrix range.  The remaining defined
/// H.273 codepoints (4, 5, 8, 10..=17) get the synthesized `YCbCrMatrix#n`
/// form (Chromium observes `YCbCrMatrix#5` on macOS for BT470BG, which has
/// no named CoreVideo string).
fn cv_ycbcr_matrix_get_string_for_integer_code_point(code_point: i32) -> Option<String> {
    match code_point {
        1 => Some(K_CVIMAGEBUFFER_YCBCR_MATRIX_ITU_R_709_2.to_string()),
        6 => Some(K_CVIMAGEBUFFER_YCBCR_MATRIX_ITU_R_601_4.to_string()),
        7 => Some(K_CVIMAGEBUFFER_YCBCR_MATRIX_SMPTE_240M_1995.to_string()),
        9 => Some(K_CVIMAGEBUFFER_YCBCR_MATRIX_ITU_R_2020.to_string()),
        0 | 2 | 3 => None,
        n if (4..=17).contains(&n) => Some(format!("YCbCrMatrix#{n}")),
        _ => None,
    }
}

/// The model of Apple's `CVColorPrimariesGetStringForIntegerCodePoint`.
///
/// Named constants for the CoreVideo primaries strings; `NULL` for `0`
/// (reserved), `2` (unknown), `3` (reserved), the undefined H.273 slots
/// 13..=21 and everything out of range.  The remaining defined codepoints
/// (4, 5, 7, 8, 10) get the synthesized `ColorPrimaries#n` form.
fn cv_color_primaries_get_string_for_integer_code_point(code_point: i32) -> Option<String> {
    match code_point {
        1 => Some(K_CVIMAGEBUFFER_COLOR_PRIMARIES_ITU_R_709_2.to_string()),
        6 => Some(K_CVIMAGEBUFFER_COLOR_PRIMARIES_SMPTE_C.to_string()),
        9 => Some(K_CVIMAGEBUFFER_COLOR_PRIMARIES_ITU_R_2020.to_string()),
        11 => Some("DCI_P3".to_string()),
        12 => Some("P3_D65".to_string()),
        22 => Some(K_CVIMAGEBUFFER_COLOR_PRIMARIES_EBU_3213.to_string()),
        0 | 2 | 3 => None,
        n if (4..=12).contains(&n) => Some(format!("ColorPrimaries#{n}")),
        _ => None,
    }
}

/// The model of Apple's `CVTransferFunctionGetStringForIntegerCodePoint`.
///
/// Named constants for the CoreVideo transfer function strings; `NULL` for
/// `0` (reserved), `2` (unknown), `3` (reserved) and everything outside the
/// H.273 transfer range.  The remaining defined codepoints (4, 5, 6, 9, 10,
/// 11, 12) get the synthesized `TransferFunction#n` form.
fn cv_transfer_function_get_string_for_integer_code_point(code_point: i32) -> Option<String> {
    match code_point {
        1 => Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_ITU_R_709_2.to_string()),
        7 => Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_SMPTE_240M_1995.to_string()),
        8 => Some("Linear".to_string()),
        13 => Some("sRGB".to_string()),
        14 | 15 => Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_ITU_R_2020.to_string()),
        16 => Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_SMPTE_ST_2084_PQ.to_string()),
        17 => Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_SMPTE_ST_428_1.to_string()),
        18 => Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_ITU_R_2100_HLG.to_string()),
        0 | 2 | 3 => None,
        n if (4..=18).contains(&n) => Some(format!("TransferFunction#{n}")),
        _ => None,
    }
}

/// `CFStringRef av_map_videotoolbox_color_matrix_from_av(enum AVColorSpace space)`.
pub fn av_map_videotoolbox_color_matrix_from_av(space: i32) -> Option<String> {
    match space {
        AVCOL_SPC_BT2020_CL | AVCOL_SPC_BT2020_NCL => {
            // #if HAVE_KCVIMAGEBUFFERYCBCRMATRIX_ITU_R_2020
            // if (__builtin_available(macOS 10.11, iOS 9, *))
            Some(K_CVIMAGEBUFFER_YCBCR_MATRIX_ITU_R_2020.to_string())
            // #endif
            // return CFSTR("ITU_R_2020");
        }
        AVCOL_SPC_BT470BG | AVCOL_SPC_SMPTE170M => {
            Some(K_CVIMAGEBUFFER_YCBCR_MATRIX_ITU_R_601_4.to_string())
        }
        AVCOL_SPC_BT709 => Some(K_CVIMAGEBUFFER_YCBCR_MATRIX_ITU_R_709_2.to_string()),
        AVCOL_SPC_SMPTE240M => {
            Some(K_CVIMAGEBUFFER_YCBCR_MATRIX_SMPTE_240M_1995.to_string())
        }
        _ => {
            // #if HAVE_KCVIMAGEBUFFERTRANSFERFUNCTION_ITU_R_2100_HLG
            // if (__builtin_available(macOS 10.13, iOS 11, tvOS 11, watchOS 4, *))
            let r = cv_ycbcr_matrix_get_string_for_integer_code_point(space);
            if r.is_some() {
                return r;
            }
            // #endif
            // av_fallthrough;
            // case AVCOL_SPC_UNSPECIFIED:
            None
        }
    }
}

/// `CFStringRef av_map_videotoolbox_color_primaries_from_av(enum AVColorPrimaries pri)`.
pub fn av_map_videotoolbox_color_primaries_from_av(pri: i32) -> Option<String> {
    match pri {
        AVCOL_PRI_BT2020 => {
            // #if HAVE_KCVIMAGEBUFFERCOLORPRIMARIES_ITU_R_2020
            // if (__builtin_available(macOS 10.11, iOS 9, *))
            Some(K_CVIMAGEBUFFER_COLOR_PRIMARIES_ITU_R_2020.to_string())
            // #endif
            // return CFSTR("ITU_R_2020");
        }
        AVCOL_PRI_BT709 => Some(K_CVIMAGEBUFFER_COLOR_PRIMARIES_ITU_R_709_2.to_string()),
        AVCOL_PRI_SMPTE170M => Some(K_CVIMAGEBUFFER_COLOR_PRIMARIES_SMPTE_C.to_string()),
        AVCOL_PRI_BT470BG => Some(K_CVIMAGEBUFFER_COLOR_PRIMARIES_EBU_3213.to_string()),
        _ => {
            // #if HAVE_KCVIMAGEBUFFERTRANSFERFUNCTION_ITU_R_2100_HLG
            // if (__builtin_available(macOS 10.13, iOS 11, tvOS 11, watchOS 4, *))
            let r = cv_color_primaries_get_string_for_integer_code_point(pri);
            if r.is_some() {
                return r;
            }
            // #endif
            // av_fallthrough;
            // case AVCOL_PRI_UNSPECIFIED:
            None
        }
    }
}

/// `CFStringRef av_map_videotoolbox_color_trc_from_av(enum AVColorTransferCharacteristic trc)`.
pub fn av_map_videotoolbox_color_trc_from_av(trc: i32) -> Option<String> {
    match trc {
        AVCOL_TRC_SMPTE2084 => {
            // #if HAVE_KCVIMAGEBUFFERTRANSFERFUNCTION_SMPTE_ST_2084_PQ
            // if (__builtin_available(macOS 10.13, iOS 11, *))
            Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_SMPTE_ST_2084_PQ.to_string())
            // #endif
            // return CFSTR("SMPTE_ST_2084_PQ");
        }
        AVCOL_TRC_BT2020_10 | AVCOL_TRC_BT2020_12 => {
            // #if HAVE_KCVIMAGEBUFFERTRANSFERFUNCTION_ITU_R_2020
            // if (__builtin_available(macOS 10.11, iOS 9, *))
            Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_ITU_R_2020.to_string())
            // #endif
            // return CFSTR("ITU_R_2020");
        }
        AVCOL_TRC_BT709 => Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_ITU_R_709_2.to_string()),
        AVCOL_TRC_SMPTE240M => {
            Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_SMPTE_240M_1995.to_string())
        }
        AVCOL_TRC_SMPTE428 => {
            // #if HAVE_KCVIMAGEBUFFERTRANSFERFUNCTION_SMPTE_ST_428_1
            // if (__builtin_available(macOS 10.12, iOS 10, *))
            Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_SMPTE_ST_428_1.to_string())
            // #endif
            // return CFSTR("SMPTE_ST_428_1");
        }
        AVCOL_TRC_ARIB_STD_B67 => {
            // #if HAVE_KCVIMAGEBUFFERTRANSFERFUNCTION_ITU_R_2100_HLG
            // if (__builtin_available(macOS 10.13, iOS 11, *))
            Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_ITU_R_2100_HLG.to_string())
            // #endif
            // return CFSTR("ITU_R_2100_HLG");
        }
        AVCOL_TRC_GAMMA22 | AVCOL_TRC_GAMMA28 => {
            Some(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_USE_GAMMA.to_string())
        }
        _ => {
            // #if HAVE_KCVIMAGEBUFFERTRANSFERFUNCTION_ITU_R_2100_HLG
            // if (__builtin_available(macOS 10.13, iOS 11, tvOS 11, watchOS 4, *))
            let r = cv_transfer_function_get_string_for_integer_code_point(trc);
            if r.is_some() {
                return r;
            }
            // #endif
            // av_fallthrough;
            // case AVCOL_TRC_UNSPECIFIED:
            None
        }
    }
}

/// `static CFDictionaryRef vt_cv_buffer_copy_attachments(CVBufferRef buffer, CVAttachmentMode attachment_mode)`.
///
/// The C code uses `CVBufferCopyAttachments` on macOS 12+ / iOS 15+ and
/// falls back to `CVBufferGetAttachments` + `CFDictionaryCreateCopy`
/// otherwise; both are a copy of the mode's attachment dictionary, which is
/// what the model returns.
#[must_use]
pub fn vt_cv_buffer_copy_attachments(
    pixbuf: &CVPixelBuffer,
    attachment_mode: u32,
) -> CvDictionary {
    cv_buffer_copy_attachments(pixbuf, attachment_mode)
}

/// `static int vt_pixbuf_set_colorspace(void *log_ctx, CVPixelBufferRef pixbuf, const AVFrame *src)`.
// The C initializer `CGColorSpaceRef colorspace = NULL;` is read when the
// macOS 10.8 availability check fails; the port models the check as
// always-true (see the module docs), so the initializer is dead code here.
#[allow(unused_assignments)]
pub fn vt_pixbuf_set_colorspace(
    log_ctx: Option<&OptObject>,
    pixbuf: &Arc<CVPixelBuffer>,
    src: &AVFrame,
) -> i32 {
    // CGColorSpaceRef colorspace = NULL;
    let mut colorspace: Option<CgColorSpace> = None;

    // colormatrix = av_map_videotoolbox_color_matrix_from_av(src->colorspace);
    let colormatrix = av_map_videotoolbox_color_matrix_from_av(src.colorspace);
    if let Some(colormatrix) = colormatrix {
        // CVBufferSetAttachment(pixbuf, kCVImageBufferYCbCrMatrixKey, colormatrix, kCVAttachmentMode_ShouldPropagate);
        cv_buffer_set_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_YCBCR_MATRIX_KEY,
            CvAttachmentValue::Str(colormatrix),
            kCVAttachmentMode_ShouldPropagate,
        );
    } else {
        // CVBufferRemoveAttachment(pixbuf, kCVImageBufferYCbCrMatrixKey);
        cv_buffer_remove_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_YCBCR_MATRIX_KEY,
            kCVAttachmentMode_ShouldPropagate,
        );
        if src.colorspace != AVCOL_SPC_UNSPECIFIED && src.colorspace != AVCOL_SPC_RGB {
            // av_log(log_ctx, AV_LOG_WARNING, "Color space %s is not supported.\n", av_color_space_name(src->colorspace));
            av_log(
                log_ctx,
                AV_LOG_WARNING,
                &format!(
                    "Color space {} is not supported.\n",
                    color_space_name_or_null(src.colorspace)
                ),
            );
        }
    }

    // colorpri = av_map_videotoolbox_color_primaries_from_av(src->color_primaries);
    let colorpri = av_map_videotoolbox_color_primaries_from_av(src.color_primaries);
    if let Some(colorpri) = colorpri {
        cv_buffer_set_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_COLOR_PRIMARIES_KEY,
            CvAttachmentValue::Str(colorpri),
            kCVAttachmentMode_ShouldPropagate,
        );
    } else {
        cv_buffer_remove_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_COLOR_PRIMARIES_KEY,
            kCVAttachmentMode_ShouldPropagate,
        );
        if src.color_primaries != AVCOL_PRI_UNSPECIFIED {
            av_log(
                log_ctx,
                AV_LOG_WARNING,
                &format!(
                    "Color primaries {} is not supported.\n",
                    color_primaries_name_or_null(src.color_primaries)
                ),
            );
        }
    }

    // colortrc = av_map_videotoolbox_color_trc_from_av(src->color_trc);
    let colortrc = av_map_videotoolbox_color_trc_from_av(src.color_trc);
    if let Some(colortrc) = colortrc {
        cv_buffer_set_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_TRANSFER_FUNCTION_KEY,
            CvAttachmentValue::Str(colortrc),
            kCVAttachmentMode_ShouldPropagate,
        );
    } else {
        cv_buffer_remove_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_TRANSFER_FUNCTION_KEY,
            kCVAttachmentMode_ShouldPropagate,
        );
        if src.color_trc != AVCOL_TRC_UNSPECIFIED {
            av_log(
                log_ctx,
                AV_LOG_WARNING,
                &format!(
                    "Color transfer function {} is not supported.\n",
                    color_transfer_name_or_null(src.color_trc)
                ),
            );
        }
    }

    // if (src->color_trc == AVCOL_TRC_GAMMA22) gamma = 2.2;
    // else if (src->color_trc == AVCOL_TRC_GAMMA28) gamma = 2.8;
    let gamma: f32 = if src.color_trc == AVCOL_TRC_GAMMA22 {
        2.2
    } else if src.color_trc == AVCOL_TRC_GAMMA28 {
        2.8
    } else {
        0.0
    };

    if gamma != 0.0 {
        // CFNumberRef gamma_level = CFNumberCreate(NULL, kCFNumberFloat32Type, &gamma);
        let gamma_level = cfnumber_create_f32(gamma);
        // CVBufferSetAttachment(pixbuf, kCVImageBufferGammaLevelKey, gamma_level, kCVAttachmentMode_ShouldPropagate);
        cv_buffer_set_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_GAMMA_LEVEL_KEY,
            gamma_level.expect("CFNumberCreate (allocation failure not modelled)"),
            kCVAttachmentMode_ShouldPropagate,
        );
    } else {
        // CVBufferRemoveAttachment(pixbuf, kCVImageBufferGammaLevelKey);
        cv_buffer_remove_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_GAMMA_LEVEL_KEY,
            kCVAttachmentMode_ShouldPropagate,
        );
    }

    // #if (TARGET_OS_OSX && __MAC_OS_X_VERSION_MAX_ALLOWED >= 100800) || ...
    // if (__builtin_available(macOS 10.8, iOS 10, *)) {
    // CFDictionaryRef attachments = vt_cv_buffer_copy_attachments(pixbuf, kCVAttachmentMode_ShouldPropagate);
    let attachments = vt_cv_buffer_copy_attachments(pixbuf, kCVAttachmentMode_ShouldPropagate);
    // if (attachments) {
    //     colorspace = CVImageBufferCreateColorSpaceFromAttachments(attachments);
    //     CFRelease(attachments);
    // }
    colorspace = cv_image_buffer_create_color_space_from_attachments(&attachments);
    // }
    // #endif

    // Done outside the above preprocessor code and if's so that in any case
    // a wrong kCVImageBufferCGColorSpaceKey is removed if the above code is
    // not used or fails.
    if let Some(colorspace) = colorspace {
        // CVBufferSetAttachment(pixbuf, kCVImageBufferCGColorSpaceKey, colorspace, kCVAttachmentMode_ShouldPropagate);
        cv_buffer_set_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_CG_COLOR_SPACE_KEY,
            CvAttachmentValue::ColorSpace(colorspace),
            kCVAttachmentMode_ShouldPropagate,
        );
    } else {
        // CVBufferRemoveAttachment(pixbuf, kCVImageBufferCGColorSpaceKey);
        cv_buffer_remove_attachment(
            pixbuf,
            K_CVIMAGEBUFFER_CG_COLOR_SPACE_KEY,
            kCVAttachmentMode_ShouldPropagate,
        );
    }

    0
}

/// `static int vt_pixbuf_set_attachments(void *log_ctx, CVPixelBufferRef pixbuf, const AVFrame *src)`.
pub fn vt_pixbuf_set_attachments(
    log_ctx: Option<&OptObject>,
    pixbuf: &Arc<CVPixelBuffer>,
    src: &AVFrame,
) -> i32 {
    let ret = vt_pixbuf_set_par(log_ctx, pixbuf, src);
    if ret < 0 {
        return ret;
    }
    let ret = vt_pixbuf_set_colorspace(log_ctx, pixbuf, src);
    if ret < 0 {
        return ret;
    }
    let ret = vt_pixbuf_set_chromaloc(log_ctx, pixbuf, src);
    if ret < 0 {
        return ret;
    }
    0
}

/// `int av_vt_pixbuf_set_attachments(void *log_ctx, CVPixelBufferRef pixbuf, const AVFrame *src)`.
pub fn av_vt_pixbuf_set_attachments(
    log_ctx: Option<&OptObject>,
    pixbuf: &Arc<CVPixelBuffer>,
    src: &AVFrame,
) -> i32 {
    vt_pixbuf_set_attachments(log_ctx, pixbuf, src)
}

/// `ff_hwframe_map_create(hwframe_ref, dst, src, unmap, priv)` (hwcontext.c,
/// provisional glue — see deviation 3).
///
/// C stores the `HWMapDescriptor` as `dst->buf[0]`'s data pointer with
/// `ff_hwframe_unmap` as the free callback; the model wraps the descriptor
/// in an `AVBufferRef` (empty data, the descriptor in the opaque) and moves
/// it into `dst->opaque`.
pub fn ff_hwframe_map_create(
    _hwframe_ref: &AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    unmap: fn(&mut HWMapDescriptor),
    priv_: u64,
) -> i32 {
    let hwmap = HWMapDescriptor {
        // hwmap->source = av_frame_alloc(); av_frame_ref(hwmap->source, src);
        source: src.clone(),
        // hwmap->hw_frames_ctx = av_buffer_ref(hwframe_ref);
        // (model limit: see HWMapDescriptor::hw_frames_ctx)
        hw_frames_ctx: None,
        // hwmap->unmap = unmap;
        unmap: Some(unmap),
        // hwmap->priv = priv;
        priv_,
    };

    // dst->buf[0] = av_buffer_create((uint8_t*)hwmap, sizeof(*hwmap), &ff_hwframe_unmap, ctx, 0);
    let opaque: Box<dyn Any + Send + Sync> = Box::new(hwmap);
    match av_buffer_create(Vec::new(), Some(ff_hwframe_unmap), Some(opaque), 0) {
        Some(buf) => {
            dst.opaque = AVOpaque::new(buf);
            0
        }
        None => AVERROR_ENOMEM,
    }
}

/// `static void ff_hwframe_unmap(void *opaque, uint8_t *data)` (hwcontext.c).
///
/// The free callback of the mapped frame's `AVBufferRef`: runs the unmap
/// function, then drops the source frame reference and the frames-context
/// reference (the `Box<HWMapDescriptor>` opaque).
pub fn ff_hwframe_unmap(opaque: Option<&mut (dyn Any + Send + Sync)>, _data: Vec<u8>) {
    let Some(opaque) = opaque else {
        return;
    };
    let Some(hwmap) = opaque.downcast_mut::<HWMapDescriptor>() else {
        return;
    };
    // if (hwmap->unmap) hwmap->unmap(ctx, hwmap);
    if let Some(unmap) = hwmap.unmap {
        unmap(hwmap);
    }
    // av_frame_free(&hwmap->source); av_buffer_unref(&hwmap->hw_frames_ctx); av_free(hwmap);
    // (the Box<HWMapDescriptor> opaque drops here)
}

/// `static int vt_map_frame(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn vt_map_frame(
    ctx: &AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    // CVPixelBufferRef pixbuf = (CVPixelBufferRef)src->data[3];
    let Some(pixbuf) = vt_frame_pixbuf(src) else {
        // C reads src->data[3] unconditionally: a frame without a pool
        // buffer would dereference NULL/garbage (UB).  The model reports
        // the failure as AVERROR_UNKNOWN instead of crashing.
        return AVERROR_UNKNOWN;
    };
    let pixel_format = cv_pixel_buffer_get_pixel_format_type(&pixbuf);

    // OSType pixel_format = CVPixelBufferGetPixelFormatType(pixbuf);
    // format = av_map_videotoolbox_format_to_pixfmt(pixel_format);
    let format = av_map_videotoolbox_format_to_pixfmt(pixel_format);
    if dst.format != format {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Unsupported or mismatching pixel format: {}\n",
                av_fourcc_make_string(pixel_format)
            ),
        );
        return AVERROR_UNKNOWN;
    }

    if cv_pixel_buffer_get_width(&pixbuf) != ctx.width as usize
        || cv_pixel_buffer_get_height(&pixbuf) != ctx.height as usize
    {
        av_log(None, AV_LOG_ERROR, "Inconsistent frame dimensions.\n");
        return AVERROR_UNKNOWN;
    }

    // if (flags == AV_HWFRAME_MAP_READ) map_flags = kCVPixelBufferLock_ReadOnly;
    let map_flags: u32 = if flags == AV_HWFRAME_MAP_READ {
        kCVPixelBufferLock_ReadOnly as u32
    } else {
        0
    };

    // err = CVPixelBufferLockBaseAddress(pixbuf, map_flags);
    let err = cv_pixel_buffer_lock_base_address(&pixbuf, map_flags as u64);
    if err != kCVReturnSuccess {
        av_log(None, AV_LOG_ERROR, "Error locking the pixel buffer.\n");
        return AVERROR_UNKNOWN;
    }

    if cv_pixel_buffer_is_planar(&pixbuf) {
        let planes = cv_pixel_buffer_get_plane_count(&pixbuf);
        for i in 0..planes {
            // dst->data[i]     = CVPixelBufferGetBaseAddressOfPlane(pixbuf, i);
            dst.data_offset[i] = cv_pixel_buffer_get_base_address_of_plane(&pixbuf, i);
            // dst->linesize[i] = CVPixelBufferGetBytesPerRowOfPlane(pixbuf, i);
            dst.linesize[i] = cv_pixel_buffer_get_bytes_per_row_of_plane(&pixbuf, i) as i32;
        }
        // The mapped plane storage is a snapshot (the crate's AVBuffer is
        // copy-on-write, so a shared storage Arc would COW away from the
        // pixel buffer on write; see deviation 1).
        dst.buf[0] = Some(AVBuffer::from_bytes(&pixbuf.storage_snapshot()));
    } else {
        // dst->data[0]     = CVPixelBufferGetBaseAddress(pixbuf);
        dst.data_offset[0] = cv_pixel_buffer_get_base_address(&pixbuf);
        // dst->linesize[0] = CVPixelBufferGetBytesPerRow(pixbuf);
        dst.linesize[0] = cv_pixel_buffer_get_bytes_per_row(&pixbuf) as i32;
        dst.buf[0] = Some(AVBuffer::from_bytes(&pixbuf.storage_snapshot()));
    }

    // ret = ff_hwframe_map_create(src->hw_frames_ctx, dst, src, vt_unmap, (void *)(uintptr_t)map_flags);
    let ret = ff_hwframe_map_create(ctx, dst, src, vt_unmap, map_flags as u64);
    if ret < 0 {
        // unlock:
        // CVPixelBufferUnlockBaseAddress(pixbuf, map_flags);
        cv_pixel_buffer_unlock_base_address(&pixbuf, map_flags as u64);
        return ret;
    }

    0
}

/// `static int vt_transfer_data_from(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src)`.
pub fn vt_transfer_data_from(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    // AVFrame *map; int err;
    if dst.width > hwfc.width || dst.height > hwfc.height {
        return AVERROR_EINVAL;
    }

    // map = av_frame_alloc();
    let mut map = AVFrame::new();
    // map->format = dst->format;
    map.format = dst.format;

    // err = vt_map_frame(hwfc, map, src, AV_HWFRAME_MAP_READ);
    let err = vt_map_frame(hwfc, &mut map, src, AV_HWFRAME_MAP_READ);
    if err != 0 {
        // goto fail; (av_frame_free(&map) == drop)
        return err;
    }

    // map->width  = dst->width;
    map.width = dst.width;
    // map->height = dst->height;
    map.height = dst.height;

    // err = av_frame_copy(dst, map);
    let err = av_frame_copy(dst, &map);
    if err != 0 {
        return err;
    }

    // err = 0;
    0
}

/// `static int vt_transfer_data_to(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src)`.
pub fn vt_transfer_data_to(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    if src.width > hwfc.width || src.height > hwfc.height {
        return AVERROR_EINVAL;
    }

    // map = av_frame_alloc();
    let mut map = AVFrame::new();
    // map->format = src->format;
    map.format = src.format;

    // err = vt_map_frame(hwfc, map, dst, AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE);
    let err = vt_map_frame(
        hwfc,
        &mut map,
        dst,
        AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE,
    );
    if err != 0 {
        return err;
    }

    // map->width  = src->width;
    map.width = src.width;
    // map->height = src->height;
    map.height = src.height;

    // err = av_frame_copy(map, src);
    let err = av_frame_copy(&mut map, src);
    if err != 0 {
        return err;
    }

    // The C av_frame_copy writes straight into the pixel buffer's base
    // address (the mapped frame's data pointers ARE the pixel buffer
    // memory).  The model maps a storage snapshot (see vt_map_frame), so
    // write the snapshot back into the pixel buffer here.
    // err = vt_pixbuf_set_attachments(hwfc, (CVPixelBufferRef)dst->data[3], src);
    let Some(pixbuf) = vt_frame_pixbuf(dst) else {
        return AVERROR_UNKNOWN;
    };
    if let Some(map_buf) = &map.buf[0] {
        pixbuf.write_storage(map_buf.as_slice());
    }
    let err = vt_pixbuf_set_attachments(None, &pixbuf, src);
    if err != 0 {
        return err;
    }

    // err = 0;
    0
}

/// `static int vt_map_from(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn vt_map_from(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    if dst.format == AV_PIX_FMT_NONE {
        dst.format = hwfc.sw_format;
    } else if dst.format != hwfc.sw_format {
        return AVERROR_ENOSYS;
    }

    let err = vt_map_frame(hwfc, dst, src, flags);
    if err != 0 {
        return err;
    }

    dst.width = src.width;
    dst.height = src.height;

    // av_frame_copy_props copies the C `opaque` user field, which the model
    // uses for the map owner (deviation 3): save and restore it around the
    // call so the map stays alive.
    let saved_opaque = dst.opaque.clone();
    let err = av_frame_copy_props(dst, src);
    dst.opaque = saved_opaque;
    if err != 0 {
        return err;
    }

    0
}

/// `static int vt_device_create(AVHWDeviceContext *ctx, const char *device, AVDictionary *opts, int flags)`.
pub fn vt_device_create(
    _ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    _opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    if let Some(device) = device {
        if !device.is_empty() {
            av_log(None, AV_LOG_ERROR, "Device selection unsupported.\n");
            return AVERROR_UNKNOWN;
        }
    }

    0
}

/// `void av_hwframe_constraints_free(AVHWFramesConstraints **constraints)`
/// (hwcontext.c; the `Vec` fields free themselves when the struct is
/// dropped, so this just releases the caller's handle).
pub fn av_hwframe_constraints_free(constraints: &mut Option<AVHWFramesConstraints>) {
    *constraints = None;
}

/// `const HWContextType ff_hwcontext_type_videotoolbox` (hwcontext_videotoolbox.c).
///
/// `.device_hwctx_size` / `.device_hwconfig_size` are 0 (not set upstream),
/// `.device_create` is [`vt_device_create`], `.pix_fmts` is the C compound
/// literal `(const enum AVPixelFormat[]){ AV_PIX_FMT_VIDEOTOOLBOX, AV_PIX_FMT_NONE }`.
pub const FF_HWCONTEXT_TYPE_VIDEOTOOLBOX: HWContextType = HWContextType {
    type_: AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
    name: "videotoolbox",
    pix_fmts: &[AV_PIX_FMT_VIDEOTOOLBOX, AV_PIX_FMT_NONE],
    device_hwctx_size: 0,
    device_hwconfig_size: 0,
    frames_hwctx_size: core::mem::size_of::<VTFramesContext>(),
    device_create: Some(vt_device_create),
    device_derive: None,
    device_init: None,
    device_uninit: None,
    frames_get_constraints: Some(vt_frames_get_constraints),
    frames_init: Some(vt_frames_init),
    frames_uninit: Some(vt_frames_uninit),
    frames_get_buffer: Some(vt_get_buffer),
    transfer_buffer_alloc: None,
    transfer_get_formats: Some(vt_transfer_get_formats),
    transfer_data_to: Some(vt_transfer_data_to),
    transfer_data_from: Some(vt_transfer_data_from),
    map_to: None,
    map_from: Some(vt_map_from),
    frames_derive_to: None,
    frames_derive_from: None,
};

// ======================================================================
// libavutil/pixdesc.c color-name helpers (only used by the warning logs in
// vt_pixbuf_set_colorspace; the crate's pixdesc port does not export them).
// Exact upstream tables and range checks.
// ======================================================================

const COLOR_SPACE_NAMES: &[Option<&str>] = &[
    Some("gbr"),       // AVCOL_SPC_RGB
    Some("bt709"),     // AVCOL_SPC_BT709
    Some("unknown"),   // AVCOL_SPC_UNSPECIFIED
    Some("reserved"),  // AVCOL_SPC_RESERVED
    Some("fcc"),       // AVCOL_SPC_FCC
    Some("bt470bg"),   // AVCOL_SPC_BT470BG
    Some("smpte170m"), // AVCOL_SPC_SMPTE170M
    Some("smpte240m"), // AVCOL_SPC_SMPTE240M
    Some("ycgco"),     // AVCOL_SPC_YCGCO
    Some("bt2020nc"),  // AVCOL_SPC_BT2020_NCL
    Some("bt2020c"),   // AVCOL_SPC_BT2020_CL
    Some("smpte2085"), // AVCOL_SPC_SMPTE2085
    Some("chroma-derived-nc"), // AVCOL_SPC_CHROMA_DERIVED_NCL
    Some("chroma-derived-c"),  // AVCOL_SPC_CHROMA_DERIVED_CL
    Some("ictcp"),     // AVCOL_SPC_ICTCP
    Some("ipt-c2"),    // AVCOL_SPC_IPT_C2
    Some("ycgco-re"),  // AVCOL_SPC_YCGCO_RE
    Some("ycgco-ro"),  // AVCOL_SPC_YCGCO_RO
];

const COLOR_PRIMARIES_NAMES: &[Option<&str>] = &[
    Some("reserved"),  // AVCOL_PRI_RESERVED0
    Some("bt709"),     // AVCOL_PRI_BT709
    Some("unknown"),   // AVCOL_PRI_UNSPECIFIED
    Some("reserved"),  // AVCOL_PRI_RESERVED
    Some("bt470m"),    // AVCOL_PRI_BT470M
    Some("bt470bg"),   // AVCOL_PRI_BT470BG
    Some("smpte170m"), // AVCOL_PRI_SMPTE170M
    Some("smpte240m"), // AVCOL_PRI_SMPTE240M
    Some("film"),      // AVCOL_PRI_FILM
    Some("bt2020"),    // AVCOL_PRI_BT2020
    Some("smpte428"),  // AVCOL_PRI_SMPTE428
    Some("smpte431"),  // AVCOL_PRI_SMPTE431
    Some("smpte432"),  // AVCOL_PRI_SMPTE432
    None,              // 13 (unset slot, as in the C designated initializers)
    None,              // 14
    None,              // 15
    None,              // 16
    None,              // 17
    None,              // 18
    None,              // 19
    None,              // 20
    None,              // 21
    Some("ebu3213"),   // AVCOL_PRI_EBU3213
];

/// `color_primaries_names_ext[AVCOL_PRI_EXT_NB - AVCOL_PRI_EXT_BASE]`.
const COLOR_PRIMARIES_NAMES_EXT: &[Option<&str>] = &[
    Some("vgamut"), // AVCOL_PRI_V_GAMUT - AVCOL_PRI_EXT_BASE
];

const COLOR_TRANSFER_NAMES: &[Option<&str>] = &[
    Some("reserved"),     // AVCOL_TRC_RESERVED0
    Some("bt709"),        // AVCOL_TRC_BT709
    Some("unknown"),      // AVCOL_TRC_UNSPECIFIED
    Some("reserved"),     // AVCOL_TRC_RESERVED
    Some("bt470m"),       // AVCOL_TRC_GAMMA22
    Some("bt470bg"),      // AVCOL_TRC_GAMMA28
    Some("smpte170m"),    // AVCOL_TRC_SMPTE170M
    Some("smpte240m"),    // AVCOL_TRC_SMPTE240M
    Some("linear"),       // AVCOL_TRC_LINEAR
    Some("log100"),       // AVCOL_TRC_LOG
    Some("log316"),       // AVCOL_TRC_LOG_SQRT
    Some("iec61966-2-4"), // AVCOL_TRC_IEC61966_2_4
    Some("bt1361e"),      // AVCOL_TRC_BT1361_ECG
    Some("iec61966-2-1"), // AVCOL_TRC_IEC61966_2_1
    Some("bt2020-10"),    // AVCOL_TRC_BT2020_10
    Some("bt2020-12"),    // AVCOL_TRC_BT2020_12
    Some("smpte2084"),    // AVCOL_TRC_SMPTE2084
    Some("smpte428"),     // AVCOL_TRC_SMPTE428
    Some("arib-std-b67"), // AVCOL_TRC_ARIB_STD_B67
];

/// `color_transfer_names_ext[AVCOL_TRC_EXT_NB - AVCOL_TRC_EXT_BASE]`.
const COLOR_TRANSFER_NAMES_EXT: &[Option<&str>] = &[
    Some("vlog"), // AVCOL_TRC_V_LOG - AVCOL_TRC_EXT_BASE
];

/// `const char *av_color_space_name(enum AVColorSpace space)` (pixdesc.c).
#[must_use]
pub fn av_color_space_name(space: i32) -> Option<&'static str> {
    if (space as u32) < crate::csp::AVCOL_SPC_NB as u32 {
        COLOR_SPACE_NAMES[space as usize]
    } else {
        None
    }
}

/// `const char *av_color_primaries_name(enum AVColorPrimaries primaries)` (pixdesc.c).
///
/// The extension-range index subtracts `AVCOL_TRC_EXT_BASE` upstream (a
/// copy-paste bug in pixdesc.c; the value is 256 either way) — reproduced
/// literally.
#[must_use]
pub fn av_color_primaries_name(primaries: i32) -> Option<&'static str> {
    if (primaries as u32) < crate::csp::AVCOL_PRI_NB as u32 {
        COLOR_PRIMARIES_NAMES[primaries as usize]
    } else if (primaries as u32) >= crate::csp::AVCOL_PRI_EXT_BASE as u32
        && (primaries as u32) < crate::csp::AVCOL_PRI_EXT_NB as u32
    {
        COLOR_PRIMARIES_NAMES_EXT[(primaries - crate::csp::AVCOL_TRC_EXT_BASE) as usize]
    } else {
        None
    }
}

/// `const char *av_color_transfer_name(enum AVColorTransferCharacteristic transfer)` (pixdesc.c).
#[must_use]
pub fn av_color_transfer_name(transfer: i32) -> Option<&'static str> {
    if (transfer as u32) < crate::csp::AVCOL_TRC_NB as u32 {
        COLOR_TRANSFER_NAMES[transfer as usize]
    } else if (transfer as u32) >= crate::csp::AVCOL_TRC_EXT_BASE as u32
        && (transfer as u32) < crate::csp::AVCOL_TRC_EXT_NB as u32
    {
        COLOR_TRANSFER_NAMES_EXT[(transfer - crate::csp::AVCOL_TRC_EXT_BASE) as usize]
    } else {
        None
    }
}

/// `av_color_space_name()` returning NULL for unknown values; C's
/// `printf("%s", NULL)` prints `(null)`.
fn color_space_name_or_null(space: i32) -> &'static str {
    av_color_space_name(space).unwrap_or("(null)")
}

/// `av_color_primaries_name()` returning NULL for unknown values.
fn color_primaries_name_or_null(primaries: i32) -> &'static str {
    av_color_primaries_name(primaries).unwrap_or("(null)")
}

/// `av_color_transfer_name()` returning NULL for unknown values.
fn color_transfer_name_or_null(transfer: i32) -> &'static str {
    av_color_transfer_name(transfer).unwrap_or("(null)")
}

// ======================================================================
// tests
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::av_frame_get_buffer;
    use crate::pixfmt::AV_PIX_FMT_RGB24;

    /// Serializes the tests that install a process-global `av_log` callback
    /// (the callback and its captured log buffer are shared state).
    static LOG_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn frames_ctx(sw_format: i32, width: i32, height: i32) -> AVHWFramesContext {
        AVHWFramesContext {
            hwctx: Some(Box::new(VTFramesContext::default())),
            sw_format,
            format: AV_PIX_FMT_VIDEOTOOLBOX,
            width,
            height,
            ..Default::default()
        }
    }

    fn init_ctx(sw_format: i32, width: i32, height: i32) -> AVHWFramesContext {
        let mut ctx = frames_ctx(sw_format, width, height);
        assert_eq!(vt_frames_init(&mut ctx), 0);
        vt_frames_ctx_adopt_pool(&mut ctx);
        ctx
    }

    fn get_frame(ctx: &mut AVHWFramesContext) -> AVFrame {
        let mut frame = AVFrame::new();
        assert_eq!(vt_get_buffer(ctx, &mut frame), 0);
        frame
    }

    #[test]
    fn descriptor_fields() {
        let t = &FF_HWCONTEXT_TYPE_VIDEOTOOLBOX;
        assert_eq!(t.type_, AV_HWDEVICE_TYPE_VIDEOTOOLBOX);
        assert_eq!(t.name, "videotoolbox");
        assert_eq!(t.pix_fmts, &[AV_PIX_FMT_VIDEOTOOLBOX, AV_PIX_FMT_NONE]);
        assert_eq!(t.device_hwctx_size, 0);
        assert_eq!(t.device_hwconfig_size, 0);
        assert_eq!(t.frames_hwctx_size, core::mem::size_of::<VTFramesContext>());
        assert!(t.device_create.is_some());
        assert!(t.device_derive.is_none());
        assert!(t.device_init.is_none());
        assert!(t.device_uninit.is_none());
        assert!(t.frames_get_constraints.is_some());
        assert!(t.frames_init.is_some());
        assert!(t.frames_uninit.is_some());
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
    fn tables_are_well_formed() {
        assert_eq!(CV_PIX_FMTS_LEN, 22);
        assert_eq!(SUPPORTED_FORMATS_LEN, 15);
        // Every supported format has at least one cv_pix_fmts entry.
        for fmt in SUPPORTED_FORMATS {
            assert!(
                CV_PIX_FMTS.iter().any(|e| e.pix_fmt == *fmt),
                "supported format {fmt} has no cv_pix_fmts entry"
            );
        }
        // Every cv_pix_fmts entry maps to a supported format.
        for e in CV_PIX_FMTS {
            assert!(
                SUPPORTED_FORMATS.contains(&e.pix_fmt),
                "cv_pix_fmts entry {:x} maps to unsupported format {}",
                e.cv_fmt,
                e.pix_fmt
            );
        }
        // No duplicate cv_fmt values.
        for (i, a) in CV_PIX_FMTS.iter().enumerate() {
            for b in &CV_PIX_FMTS[i + 1..] {
                assert_ne!(a.cv_fmt, b.cv_fmt);
            }
        }
    }

    #[test]
    fn format_mapping_roundtrip() {
        for e in CV_PIX_FMTS {
            assert_eq!(
                av_map_videotoolbox_format_to_pixfmt(e.cv_fmt),
                e.pix_fmt,
                "to_pixfmt({:x})",
                e.cv_fmt
            );
        }
        // from_pixfmt2 with the entry's own range returns the entry's cv_fmt.
        for e in CV_PIX_FMTS {
            let range = if e.full_range {
                AVCOL_RANGE_JPEG
            } else {
                AVCOL_RANGE_MPEG
            };
            assert_eq!(
                vt_format_from_pixfmt(e.pix_fmt, range),
                e.cv_fmt,
                "from_pixfmt2({}, {})",
                e.pix_fmt,
                e.full_range
            );
            assert_eq!(
                av_map_videotoolbox_format_from_pixfmt2(e.pix_fmt, e.full_range),
                e.cv_fmt
            );
        }
        // Unspecified range returns the first entry for the format.
        for fmt in SUPPORTED_FORMATS {
            let first = CV_PIX_FMTS.iter().find(|e| e.pix_fmt == *fmt).unwrap();
            assert_eq!(vt_format_from_pixfmt(*fmt, AVCOL_RANGE_UNSPECIFIED), first.cv_fmt);
        }
        // Unknown formats.
        assert_eq!(av_map_videotoolbox_format_to_pixfmt(0), AV_PIX_FMT_NONE);
        assert_eq!(av_map_videotoolbox_format_to_pixfmt(0xFFFF_FFFF), AV_PIX_FMT_NONE);
        assert_eq!(vt_format_from_pixfmt(AV_PIX_FMT_NONE, AVCOL_RANGE_MPEG), 0);
        assert_eq!(av_map_videotoolbox_format_from_pixfmt(AV_PIX_FMT_NONE), 0);
        assert_eq!(av_map_videotoolbox_format_from_pixfmt(AV_PIX_FMT_RGB24), 0);
    }

    #[test]
    fn chroma_loc_mapping() {
        assert_eq!(
            av_map_videotoolbox_chroma_loc_from_av(AVCHROMA_LOC_LEFT),
            Some("Left".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_chroma_loc_from_av(AVCHROMA_LOC_CENTER),
            Some("Center".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_chroma_loc_from_av(AVCHROMA_LOC_TOP),
            Some("Top".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_chroma_loc_from_av(AVCHROMA_LOC_BOTTOM),
            Some("Bottom".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_chroma_loc_from_av(AVCHROMA_LOC_TOPLEFT),
            Some("TopLeft".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_chroma_loc_from_av(AVCHROMA_LOC_BOTTOMLEFT),
            Some("BottomLeft".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_chroma_loc_from_av(AVCHROMA_LOC_UNSPECIFIED),
            None
        );
        assert_eq!(av_map_videotoolbox_chroma_loc_from_av(AVCHROMA_LOC_NB), None);
        assert_eq!(av_map_videotoolbox_chroma_loc_from_av(-1), None);
    }

    #[test]
    fn color_matrix_mapping() {
        use crate::csp::*;
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_BT2020_CL),
            Some("ITU_R_2020".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_BT2020_NCL),
            Some("ITU_R_2020".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_BT470BG),
            Some("ITU_R_601_4".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_SMPTE170M),
            Some("ITU_R_601_4".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_BT709),
            Some("ITU_R_709_2".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_SMPTE240M),
            Some("SMPTE_240M_1995".to_string())
        );
        // Fallback: named codepoints and the synthesized form.
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_RGB),
            None,
            "RGB (codepoint 0) yields NULL (FFmpeg commit a1976e96)"
        );
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(crate::csp::AVCOL_SPC_RESERVED),
            None,
            "reserved codepoint 3 is not recognized"
        );
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_SMPTE2085),
            Some("YCbCrMatrix#11".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_ICTCP),
            Some("YCbCrMatrix#14".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(crate::csp::AVCOL_SPC_FCC),
            Some("YCbCrMatrix#4".to_string())
        );
        // 2 (unknown) and out-of-range.
        assert_eq!(
            av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_UNSPECIFIED),
            None
        );
        assert_eq!(av_map_videotoolbox_color_matrix_from_av(AVCOL_SPC_NB), None);
        assert_eq!(av_map_videotoolbox_color_matrix_from_av(-1), None);
        assert_eq!(av_map_videotoolbox_color_matrix_from_av(256), None);
    }

    #[test]
    fn color_primaries_mapping() {
        use crate::csp::*;
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_BT2020),
            Some("ITU_R_2020".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_BT709),
            Some("ITU_R_709_2".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_SMPTE170M),
            Some("SMPTE_C".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_BT470BG),
            Some("EBU_3213".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_SMPTE431),
            Some("DCI_P3".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_SMPTE432),
            Some("P3_D65".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_EBU3213),
            Some("EBU_3213".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_BT470M),
            Some("ColorPrimaries#4".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_FILM),
            Some("ColorPrimaries#8".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(crate::csp::AVCOL_PRI_RESERVED0),
            None,
            "reserved codepoint 0 is not recognized"
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(crate::csp::AVCOL_PRI_RESERVED),
            None,
            "reserved codepoint 3 is not recognized"
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(crate::csp::AVCOL_PRI_SMPTE240M),
            Some("ColorPrimaries#7".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_UNSPECIFIED),
            None
        );
        assert_eq!(
            av_map_videotoolbox_color_primaries_from_av(AVCOL_PRI_NB),
            None
        );
        assert_eq!(av_map_videotoolbox_color_primaries_from_av(-1), None);
    }

    #[test]
    fn color_trc_mapping() {
        use crate::csp::*;
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_SMPTE2084),
            Some("SMPTE_ST_2084_PQ".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_BT2020_10),
            Some("ITU_R_2020".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_BT2020_12),
            Some("ITU_R_2020".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_BT709),
            Some("ITU_R_709_2".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_SMPTE240M),
            Some("SMPTE_240M_1995".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_SMPTE428),
            Some("SMPTE_ST_428_1".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_ARIB_STD_B67),
            Some("ITU_R_2100_HLG".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_GAMMA22),
            Some("UseGamma".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_GAMMA28),
            Some("UseGamma".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_LINEAR),
            Some("Linear".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_IEC61966_2_1),
            Some("sRGB".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_SMPTE170M),
            Some("TransferFunction#6".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(crate::csp::AVCOL_TRC_RESERVED0),
            None,
            "reserved codepoint 0 is not recognized"
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(crate::csp::AVCOL_TRC_RESERVED),
            None,
            "reserved codepoint 3 is not recognized"
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(crate::csp::AVCOL_TRC_LOG),
            Some("TransferFunction#9".to_string())
        );
        assert_eq!(
            av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_UNSPECIFIED),
            None
        );
        assert_eq!(av_map_videotoolbox_color_trc_from_av(AVCOL_TRC_NB), None);
        assert_eq!(av_map_videotoolbox_color_trc_from_av(-1), None);
    }

    #[test]
    fn constraints_contents() {
        let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VIDEOTOOLBOX);
        let mut constraints = AVHWFramesConstraints::default();
        assert_eq!(
            vt_frames_get_constraints(&mut dev, None, &mut constraints),
            0
        );
        let sw = constraints.valid_sw_formats.as_ref().unwrap();
        let expected: Vec<i32> = SUPPORTED_FORMATS
            .iter()
            .copied()
            .chain([AV_PIX_FMT_NONE])
            .collect();
        assert_eq!(sw, &expected);
        assert_eq!(
            constraints.valid_hw_formats.as_ref().unwrap(),
            &[AV_PIX_FMT_VIDEOTOOLBOX, AV_PIX_FMT_NONE]
        );
        // The C core sets these before calling the backend.
        assert_eq!(constraints.min_width, 0);
        assert_eq!(constraints.min_height, 0);
        assert_eq!(constraints.max_width, 0);
        assert_eq!(constraints.max_height, 0);
        av_hwframe_constraints_free(&mut Some(constraints));
    }

    #[test]
    fn transfer_get_formats_contents() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let mut formats = None;
        assert_eq!(
            vt_transfer_get_formats(&mut ctx, AV_HWFRAME_TRANSFER_DIRECTION_FROM, &mut formats),
            0
        );
        assert_eq!(formats.as_deref(), Some(&[AV_PIX_FMT_YUV420P, AV_PIX_FMT_NONE][..]));
        let mut formats = None;
        assert_eq!(
            vt_transfer_get_formats(&mut ctx, AV_HWFRAME_TRANSFER_DIRECTION_TO, &mut formats),
            0
        );
        assert_eq!(formats.as_deref(), Some(&[AV_PIX_FMT_YUV420P, AV_PIX_FMT_NONE][..]));
    }

    #[test]
    fn device_create_rejects_selection() {
        let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VIDEOTOOLBOX);
        assert_eq!(vt_device_create(&mut dev, None, None, 0), 0);
        assert_eq!(vt_device_create(&mut dev, Some(""), None, 0), 0);
        assert_eq!(
            vt_device_create(&mut dev, Some("0"), None, 0),
            AVERROR_UNKNOWN
        );
    }

    #[test]
    fn frames_init_rejects_unsupported_format() {
        let mut ctx = frames_ctx(AV_PIX_FMT_RGB24, 64, 64);
        assert_eq!(vt_frames_init(&mut ctx), AVERROR_ENOSYS);
        assert!(ctx.pool_internal.is_none());
        assert!(frames_priv(&ctx).pool.is_none());
    }

    #[test]
    fn frames_init_creates_pool() {
        for fmt in SUPPORTED_FORMATS {
            let mut ctx = frames_ctx(*fmt, 64, 64);
            assert_eq!(vt_frames_init(&mut ctx), 0, "format {fmt}");
            assert!(ctx.pool_internal.is_some());
            assert!(frames_priv(&ctx).pool.is_some());
            // The pool attributes carry the mapped cv format.
            let pool = frames_priv(&ctx).pool.as_ref().unwrap();
            let attrs = pool.attributes();
            let cv_fmt = vt_format_from_pixfmt(*fmt, AVCOL_RANGE_UNSPECIFIED);
            assert_eq!(
                attrs.get(K_CVPIXELBUFFER_PIXEL_FORMAT_TYPE_KEY),
                Some(&CvAttachmentValue::I32(cv_fmt as i32))
            );
            assert_eq!(
                attrs.get(K_CVPIXELBUFFER_WIDTH_KEY),
                Some(&CvAttachmentValue::I32(64))
            );
            assert_eq!(
                attrs.get(K_CVPIXELBUFFER_HEIGHT_KEY),
                Some(&CvAttachmentValue::I32(64))
            );
            assert!(attrs
                .get(K_CVPIXELBUFFER_IOSURFACE_PROPERTIES_KEY)
                .is_some());
            vt_frames_uninit(&mut ctx);
            assert!(frames_priv(&ctx).pool.is_none());
        }
    }

    #[test]
    fn frames_init_color_range_selects_full_range() {
        let mut ctx = frames_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        frames_priv_mut(&mut ctx).p.color_range = AVCOL_RANGE_JPEG;
        assert_eq!(vt_frames_init(&mut ctx), 0);
        let pool = frames_priv(&ctx).pool.as_ref().unwrap();
        assert_eq!(
            pool.attributes().get(K_CVPIXELBUFFER_PIXEL_FORMAT_TYPE_KEY),
            Some(&CvAttachmentValue::I32(
                kCVPixelFormatType_420YpCbCr8PlanarFullRange as i32
            ))
        );
    }

    #[test]
    fn get_buffer_sets_frame_fields() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let frame = get_frame(&mut ctx);
        assert_eq!(frame.format, AV_PIX_FMT_VIDEOTOOLBOX);
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 64);
        assert!(frame.buf[0].is_some());
        assert!(frame.plane_exists(3));
        let pixbuf = vt_frame_pixbuf(&frame).expect("frame must carry a pixel buffer");
        assert_eq!(frame.data_offset[3], pixbuf.id() as usize);
        assert_eq!(cv_pixel_buffer_get_pixel_format_type(&pixbuf), kCVPixelFormatType_420YpCbCr8Planar);
        assert_eq!(cv_pixel_buffer_get_width(&pixbuf), 64);
        assert_eq!(cv_pixel_buffer_get_height(&pixbuf), 64);
        assert_eq!(cv_pixel_buffer_get_plane_count(&pixbuf), 3);
        assert!(cv_pixel_buffer_is_planar(&pixbuf));
    }

    #[test]
    fn pool_reuses_pixel_buffers() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let id1 = {
            let frame = get_frame(&mut ctx);
            vt_frame_pixbuf(&frame).unwrap().id()
        };
        let id2 = {
            let frame = get_frame(&mut ctx);
            vt_frame_pixbuf(&frame).unwrap().id()
        };
        // The first frame was dropped, returning its buffer to the pool cache.
        assert_eq!(id1, id2);
    }

    #[test]
    fn map_frame_planar() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let src = get_frame(&mut ctx);
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_YUV420P;
        assert_eq!(vt_map_frame(&ctx, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
        assert_eq!(dst.format, AV_PIX_FMT_YUV420P);
        assert_eq!(dst.linesize[0], 64);
        assert_eq!(dst.linesize[1], 32);
        assert_eq!(dst.linesize[2], 32);
        assert_eq!(dst.data_offset[0], 0);
        assert_eq!(dst.data_offset[1], 64 * 64);
        assert_eq!(dst.data_offset[2], 64 * 64 + 32 * 32);
        assert!(dst.buf[0].is_some());
        // The base address is locked read-only until the map is dropped.
        let pixbuf = vt_frame_pixbuf(&src).unwrap();
        assert_eq!(cv_pixel_buffer_get_lock_flags(&pixbuf), kCVPixelBufferLock_ReadOnly);
        drop(dst);
        assert_eq!(cv_pixel_buffer_get_lock_flags(&pixbuf), 0);
    }

    #[test]
    fn map_frame_packed() {
        let mut ctx = init_ctx(AV_PIX_FMT_UYVY422, 64, 64);
        let src = get_frame(&mut ctx);
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_UYVY422;
        assert_eq!(vt_map_frame(&ctx, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
        assert_eq!(dst.linesize[0], 128);
        assert_eq!(dst.data_offset[0], 0);
        assert!(!cv_pixel_buffer_is_planar(&vt_frame_pixbuf(&src).unwrap()));
    }

    #[test]
    fn map_frame_mismatching_format() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let src = get_frame(&mut ctx);
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_NV12;
        assert_eq!(
            vt_map_frame(&ctx, &mut dst, &src, AV_HWFRAME_MAP_READ),
            AVERROR_UNKNOWN
        );
    }

    #[test]
    fn map_frame_mismatching_dimensions() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let src = get_frame(&mut ctx);
        let narrow = AVHWFramesContext {
            hwctx: Some(Box::new(VTFramesContext::default())),
            sw_format: AV_PIX_FMT_YUV420P,
            format: AV_PIX_FMT_VIDEOTOOLBOX,
            width: 32,
            height: 64,
            ..Default::default()
        };
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_YUV420P;
        assert_eq!(
            vt_map_frame(&narrow, &mut dst, &src, AV_HWFRAME_MAP_READ),
            AVERROR_UNKNOWN
        );
    }

    #[test]
    fn transfer_data_from_roundtrip() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let src = get_frame(&mut ctx);
        // Fill the pixel buffer with a pattern through a map.
        {
            let mut map = AVFrame::new();
            map.format = AV_PIX_FMT_YUV420P;
            assert_eq!(vt_map_frame(&ctx, &mut map, &src, AV_HWFRAME_MAP_WRITE), 0);
            for (i, b) in map.plane_mut(0).iter_mut().enumerate() {
                *b = (i % 256) as u8;
            }
        }
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_YUV420P;
        dst.width = 64;
        dst.height = 64;
        assert_eq!(av_frame_get_buffer(&mut dst, 0), 0);
        assert_eq!(vt_transfer_data_from(&mut ctx, &mut dst, &src), 0);
        let pixbuf = vt_frame_pixbuf(&src).unwrap();
        let storage = pixbuf.storage_snapshot();
        assert_eq!(&dst.plane(0)[..64 * 64], &storage[..64 * 64]);
    }

    #[test]
    fn transfer_data_to_roundtrip() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let hw = get_frame(&mut ctx);
        let mut src = AVFrame::new();
        src.format = AV_PIX_FMT_YUV420P;
        src.width = 64;
        src.height = 64;
        assert_eq!(av_frame_get_buffer(&mut src, 0), 0);
        for (i, b) in src.plane_mut(0).iter_mut().enumerate() {
            *b = (255 - (i % 256)) as u8;
        }
        src.colorspace = AVCOL_SPC_BT709;
        src.color_primaries = AVCOL_PRI_BT709;
        src.color_trc = AVCOL_TRC_BT709;
        src.chroma_location = AVCHROMA_LOC_LEFT;
        src.sample_aspect_ratio = crate::rational::AVRational::new(1920, 1080);
        let mut hw_dst = hw.clone();
        assert_eq!(vt_transfer_data_to(&mut ctx, &mut hw_dst, &src), 0);
        // The attachments were set on the destination pixel buffer.
        let dst_pixbuf = vt_frame_pixbuf(&hw).unwrap();
        let att = cv_buffer_copy_attachments(&dst_pixbuf, kCVAttachmentMode_ShouldPropagate);
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_YCBCR_MATRIX_KEY),
            Some(&CvAttachmentValue::Str("ITU_R_709_2".to_string()))
        );
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_COLOR_PRIMARIES_KEY),
            Some(&CvAttachmentValue::Str("ITU_R_709_2".to_string()))
        );
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_KEY),
            Some(&CvAttachmentValue::Str("ITU_R_709_2".to_string()))
        );
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_CHROMA_LOCATION_TOP_FIELD_KEY),
            Some(&CvAttachmentValue::Str("Left".to_string()))
        );
        // The pixel data was copied into the pixel buffer.
        let storage = dst_pixbuf.storage_snapshot();
        assert_eq!(&storage[..64 * 64], &src.plane(0)[..64 * 64]);
    }

    #[test]
    fn transfer_data_dimension_checks() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let src = get_frame(&mut ctx);
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_YUV420P;
        dst.width = 128;
        dst.height = 64;
        assert_eq!(
            vt_transfer_data_from(&mut ctx, &mut dst, &src),
            AVERROR_EINVAL
        );
        let mut big = AVFrame::new();
        big.format = AV_PIX_FMT_YUV420P;
        big.width = 128;
        big.height = 64;
        assert_eq!(av_frame_get_buffer(&mut big, 0), 0);
        let mut hw_src = src.clone();
        assert_eq!(
            vt_transfer_data_to(&mut ctx, &mut hw_src, &big),
            AVERROR_EINVAL
        );
    }

    #[test]
    fn map_from_format_selection() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let src = get_frame(&mut ctx);
        // dst->format == AV_PIX_FMT_NONE -> hwfc->sw_format.
        let mut dst = AVFrame::new();
        assert_eq!(vt_map_from(&mut ctx, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
        assert_eq!(dst.format, AV_PIX_FMT_YUV420P);
        assert_eq!(dst.width, 64);
        assert_eq!(dst.height, 64);
        // Wrong explicit format -> ENOSYS.
        let mut dst = AVFrame::new();
        dst.format = AV_PIX_FMT_NV12;
        assert_eq!(
            vt_map_from(&mut ctx, &mut dst, &src, AV_HWFRAME_MAP_READ),
            AVERROR_ENOSYS
        );
        // copy_props ran: metadata from src is present.
        let mut src2 = get_frame(&mut ctx);
        src2.pts = 42;
        src2.sample_aspect_ratio = crate::rational::AVRational::new(1, 1);
        let mut dst = AVFrame::new();
        assert_eq!(vt_map_from(&mut ctx, &mut dst, &src2, AV_HWFRAME_MAP_READ), 0);
        assert_eq!(dst.pts, 42);
        assert_eq!(dst.sample_aspect_ratio, crate::rational::AVRational::new(1, 1));
        // The map owner survived copy_props (deviation 3): the lock is held.
        let pixbuf = vt_frame_pixbuf(&src2).unwrap();
        assert_eq!(cv_pixel_buffer_get_lock_flags(&pixbuf), kCVPixelBufferLock_ReadOnly);
        drop(dst);
        assert_eq!(cv_pixel_buffer_get_lock_flags(&pixbuf), 0);
    }

    #[test]
    fn pixbuf_set_par() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let frame = get_frame(&mut ctx);
        let pixbuf = vt_frame_pixbuf(&frame).unwrap();

        // avpar.num == 0 -> attachment removed.
        cv_buffer_set_attachment(
            &pixbuf,
            K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_KEY,
            CvAttachmentValue::Str("stale".to_string()),
            kCVAttachmentMode_ShouldPropagate,
        );
        let mut src = AVFrame::new();
        src.sample_aspect_ratio = crate::rational::AVRational::new(0, 1);
        assert_eq!(vt_pixbuf_set_par(None, &pixbuf, &src), 0);
        assert!(!cv_buffer_has_attachment(
            &pixbuf,
            K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_KEY,
            kCVAttachmentMode_ShouldPropagate
        ));

        // 1920/1080 -> 16/9.
        src.sample_aspect_ratio = crate::rational::AVRational::new(1920, 1080);
        assert_eq!(vt_pixbuf_set_par(None, &pixbuf, &src), 0);
        let att = cv_buffer_copy_attachments(&pixbuf, kCVAttachmentMode_ShouldPropagate);
        let par = match att.get(K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_KEY) {
            Some(CvAttachmentValue::Dict(d)) => d,
            other => panic!("unexpected PAR value: {other:?}"),
        };
        assert_eq!(
            par.get(K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_HORIZONTAL_SPACING_KEY),
            Some(&CvAttachmentValue::I32(16))
        );
        assert_eq!(
            par.get(K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_VERTICAL_SPACING_KEY),
            Some(&CvAttachmentValue::I32(9))
        );
    }

    #[test]
    fn pixbuf_set_chromaloc() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let frame = get_frame(&mut ctx);
        let pixbuf = vt_frame_pixbuf(&frame).unwrap();
        let cases = [
            (AVCHROMA_LOC_LEFT, "Left"),
            (AVCHROMA_LOC_CENTER, "Center"),
            (AVCHROMA_LOC_TOP, "Top"),
            (AVCHROMA_LOC_BOTTOM, "Bottom"),
            (AVCHROMA_LOC_TOPLEFT, "TopLeft"),
            (AVCHROMA_LOC_BOTTOMLEFT, "BottomLeft"),
        ];
        for (loc, name) in cases {
            let mut src = AVFrame::new();
            src.chroma_location = loc;
            assert_eq!(vt_pixbuf_set_chromaloc(None, &pixbuf, &src), 0);
            let att = cv_buffer_copy_attachments(&pixbuf, kCVAttachmentMode_ShouldPropagate);
            assert_eq!(
                att.get(K_CVIMAGEBUFFER_CHROMA_LOCATION_TOP_FIELD_KEY),
                Some(&CvAttachmentValue::Str(name.to_string()))
            );
        }
        // Unspecified -> removed.
        let mut src = AVFrame::new();
        src.chroma_location = AVCHROMA_LOC_UNSPECIFIED;
        assert_eq!(vt_pixbuf_set_chromaloc(None, &pixbuf, &src), 0);
        assert!(!cv_buffer_has_attachment(
            &pixbuf,
            K_CVIMAGEBUFFER_CHROMA_LOCATION_TOP_FIELD_KEY,
            kCVAttachmentMode_ShouldPropagate
        ));
    }

    #[test]
    fn pixbuf_set_colorspace_attachments() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let frame = get_frame(&mut ctx);
        let pixbuf = vt_frame_pixbuf(&frame).unwrap();

        let mut src = AVFrame::new();
        src.colorspace = AVCOL_SPC_BT709;
        src.color_primaries = AVCOL_PRI_BT709;
        src.color_trc = AVCOL_TRC_BT709;
        assert_eq!(vt_pixbuf_set_colorspace(None, &pixbuf, &src), 0);
        let att = cv_buffer_copy_attachments(&pixbuf, kCVAttachmentMode_ShouldPropagate);
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_YCBCR_MATRIX_KEY),
            Some(&CvAttachmentValue::Str("ITU_R_709_2".to_string()))
        );
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_COLOR_PRIMARIES_KEY),
            Some(&CvAttachmentValue::Str("ITU_R_709_2".to_string()))
        );
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_KEY),
            Some(&CvAttachmentValue::Str("ITU_R_709_2".to_string()))
        );
        // The three keys synthesize a CGColorSpace attachment.
        match att.get(K_CVIMAGEBUFFER_CG_COLOR_SPACE_KEY) {
            Some(CvAttachmentValue::ColorSpace(cs)) => {
                assert_eq!(cs.color_primaries.as_deref(), Some("ITU_R_709_2"));
                assert_eq!(cs.transfer_function.as_deref(), Some("ITU_R_709_2"));
                assert_eq!(cs.ycbcr_matrix.as_deref(), Some("ITU_R_709_2"));
                assert!(!cs.icc_profile);
            }
            other => panic!("unexpected CGColorSpace value: {other:?}"),
        }
        // No gamma for BT709.
        assert!(!att.contains_key(K_CVIMAGEBUFFER_GAMMA_LEVEL_KEY));

        // GAMMA22 -> UseGamma + gamma 2.2.
        src.color_trc = AVCOL_TRC_GAMMA22;
        assert_eq!(vt_pixbuf_set_colorspace(None, &pixbuf, &src), 0);
        let att = cv_buffer_copy_attachments(&pixbuf, kCVAttachmentMode_ShouldPropagate);
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_KEY),
            Some(&CvAttachmentValue::Str("UseGamma".to_string()))
        );
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_GAMMA_LEVEL_KEY),
            Some(&CvAttachmentValue::F32(2.2))
        );
        // GAMMA28 -> gamma 2.8.
        src.color_trc = AVCOL_TRC_GAMMA28;
        assert_eq!(vt_pixbuf_set_colorspace(None, &pixbuf, &src), 0);
        let att = cv_buffer_copy_attachments(&pixbuf, kCVAttachmentMode_ShouldPropagate);
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_GAMMA_LEVEL_KEY),
            Some(&CvAttachmentValue::F32(2.8))
        );
        // Unspecified trc -> gamma removed.
        src.color_trc = AVCOL_TRC_UNSPECIFIED;
        assert_eq!(vt_pixbuf_set_colorspace(None, &pixbuf, &src), 0);
        let att = cv_buffer_copy_attachments(&pixbuf, kCVAttachmentMode_ShouldPropagate);
        assert!(!att.contains_key(K_CVIMAGEBUFFER_GAMMA_LEVEL_KEY));
        assert!(!att.contains_key(K_CVIMAGEBUFFER_CG_COLOR_SPACE_KEY));
    }

    #[test]
    fn pixbuf_set_colorspace_warning_logs() {
        use crate::log::{av_log_get_level, av_log_set_callback, av_log_set_level};
        static LOGS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn capture(_avcl: Option<&OptObject>, _level: i32, msg: &str) {
            LOGS.lock().unwrap().push(msg.to_string());
        }
        let _guard = LOG_TEST_LOCK.lock().unwrap();
        let old_level = av_log_get_level();
        av_log_set_level(AV_LOG_WARNING);
        av_log_set_callback(Some(capture));
        LOGS.lock().unwrap().clear();

        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let frame = get_frame(&mut ctx);
        let pixbuf = vt_frame_pixbuf(&frame).unwrap();
        let mut src = AVFrame::new();
        // AVCOL_SPC_RESERVED (3) is unsupported and not RGB/UNSPECIFIED.
        src.colorspace = crate::csp::AVCOL_SPC_RESERVED;
        src.color_primaries = crate::csp::AVCOL_PRI_RESERVED;
        src.color_trc = crate::csp::AVCOL_TRC_RESERVED;
        assert_eq!(vt_pixbuf_set_colorspace(None, &pixbuf, &src), 0);

        av_log_set_callback(None);
        av_log_set_level(old_level);
        let logs = LOGS.lock().unwrap();
        assert_eq!(
            logs.iter().collect::<Vec<_>>(),
            &[
                "Color space reserved is not supported.\n",
                "Color primaries reserved is not supported.\n",
                "Color transfer function reserved is not supported.\n",
            ]
        );
    }

    #[test]
    fn pixbuf_set_colorspace_rgb_matrix_is_unsupported_but_silent() {
        use crate::log::{av_log_get_level, av_log_set_callback, av_log_set_level};
        static LOGS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn capture(_avcl: Option<&OptObject>, _level: i32, msg: &str) {
            LOGS.lock().unwrap().push(msg.to_string());
        }
        let _guard = LOG_TEST_LOCK.lock().unwrap();
        let old_level = av_log_get_level();
        av_log_set_level(AV_LOG_WARNING);
        av_log_set_callback(Some(capture));
        LOGS.lock().unwrap().clear();

        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let frame = get_frame(&mut ctx);
        let pixbuf = vt_frame_pixbuf(&frame).unwrap();
        let mut src = AVFrame::new();
        src.colorspace = AVCOL_SPC_RGB;
        assert_eq!(vt_pixbuf_set_colorspace(None, &pixbuf, &src), 0);

        av_log_set_callback(None);
        av_log_set_level(old_level);
        // AVCOL_SPC_RGB is excluded from the warning (C: != UNSPECIFIED && != RGB).
        assert!(LOGS.lock().unwrap().is_empty());
        let att = cv_buffer_copy_attachments(&pixbuf, kCVAttachmentMode_ShouldPropagate);
        assert!(!att.contains_key(K_CVIMAGEBUFFER_YCBCR_MATRIX_KEY));
    }

    #[test]
    fn av_vt_pixbuf_set_attachments_composes_all_three() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let frame = get_frame(&mut ctx);
        let pixbuf = vt_frame_pixbuf(&frame).unwrap();
        let mut src = AVFrame::new();
        src.sample_aspect_ratio = crate::rational::AVRational::new(4, 3);
        src.colorspace = AVCOL_SPC_BT470BG;
        src.color_primaries = AVCOL_PRI_BT470BG;
        src.color_trc = AVCOL_TRC_GAMMA22;
        src.chroma_location = AVCHROMA_LOC_CENTER;
        assert_eq!(av_vt_pixbuf_set_attachments(None, &pixbuf, &src), 0);
        let att = cv_buffer_copy_attachments(&pixbuf, kCVAttachmentMode_ShouldPropagate);
        assert!(att.contains_key(K_CVIMAGEBUFFER_PIXEL_ASPECT_RATIO_KEY));
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_YCBCR_MATRIX_KEY),
            Some(&CvAttachmentValue::Str("ITU_R_601_4".to_string()))
        );
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_COLOR_PRIMARIES_KEY),
            Some(&CvAttachmentValue::Str("EBU_3213".to_string()))
        );
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_TRANSFER_FUNCTION_KEY),
            Some(&CvAttachmentValue::Str("UseGamma".to_string()))
        );
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_GAMMA_LEVEL_KEY),
            Some(&CvAttachmentValue::F32(2.2))
        );
        assert_eq!(
            att.get(K_CVIMAGEBUFFER_CHROMA_LOCATION_TOP_FIELD_KEY),
            Some(&CvAttachmentValue::Str("Center".to_string()))
        );
    }

    #[test]
    fn cv_buffer_copy_attachments_modes_are_independent() {
        let mut ctx = init_ctx(AV_PIX_FMT_YUV420P, 64, 64);
        let frame = get_frame(&mut ctx);
        let pixbuf = vt_frame_pixbuf(&frame).unwrap();
        cv_buffer_set_attachment(
            &pixbuf,
            "k",
            CvAttachmentValue::Str("propagated".to_string()),
            kCVAttachmentMode_ShouldPropagate,
        );
        cv_buffer_set_attachment(
            &pixbuf,
            "k",
            CvAttachmentValue::Str("local".to_string()),
            kCVAttachmentMode_ShouldNotPropagate,
        );
        let prop = cv_buffer_copy_attachments(&pixbuf, kCVAttachmentMode_ShouldPropagate);
        let local = cv_buffer_copy_attachments(&pixbuf, kCVAttachmentMode_ShouldNotPropagate);
        assert_eq!(
            prop.get("k"),
            Some(&CvAttachmentValue::Str("propagated".to_string()))
        );
        assert_eq!(
            local.get("k"),
            Some(&CvAttachmentValue::Str("local".to_string()))
        );
    }

    #[test]
    fn color_name_helpers() {
        use crate::csp::*;
        assert_eq!(av_color_space_name(AVCOL_SPC_BT709), Some("bt709"));
        assert_eq!(av_color_space_name(AVCOL_SPC_RGB), Some("gbr"));
        assert_eq!(av_color_space_name(AVCOL_SPC_NB), None);
        assert_eq!(av_color_space_name(-1), None);
        assert_eq!(av_color_primaries_name(AVCOL_PRI_BT709), Some("bt709"));
        assert_eq!(av_color_primaries_name(AVCOL_PRI_EBU3213), Some("ebu3213"));
        assert_eq!(av_color_primaries_name(AVCOL_PRI_NB), None);
        assert_eq!(av_color_transfer_name(AVCOL_TRC_BT709), Some("bt709"));
        assert_eq!(av_color_transfer_name(AVCOL_TRC_ARIB_STD_B67), Some("arib-std-b67"));
        assert_eq!(av_color_transfer_name(AVCOL_TRC_NB), None);
    }

    #[test]
    fn vt_frame_pixbuf_none_for_plain_frame() {
        let frame = AVFrame::new();
        assert!(vt_frame_pixbuf(&frame).is_none());
    }

    #[test]
    fn pool_attributes_invalid_format() {
        let mut attrs = CvDictionary::new();
        attrs.insert(
            K_CVPIXELBUFFER_PIXEL_FORMAT_TYPE_KEY.to_string(),
            CvAttachmentValue::I32(0x1234_5678),
        );
        attrs.insert(
            K_CVPIXELBUFFER_WIDTH_KEY.to_string(),
            CvAttachmentValue::I32(64),
        );
        attrs.insert(
            K_CVPIXELBUFFER_HEIGHT_KEY.to_string(),
            CvAttachmentValue::I32(64),
        );
        assert_eq!(
            cv_pixel_buffer_pool_create(&attrs).err(),
            Some(kCVReturnInvalidPixelFormat)
        );
        // Missing dimensions.
        let mut attrs2 = CvDictionary::new();
        attrs2.insert(
            K_CVPIXELBUFFER_PIXEL_FORMAT_TYPE_KEY.to_string(),
            CvAttachmentValue::I32(kCVPixelFormatType_420YpCbCr8Planar as i32),
        );
        assert_eq!(
            cv_pixel_buffer_pool_create(&attrs2).err(),
            Some(kCVReturnInvalidSize)
        );
        // Zero width.
        attrs2.insert(
            K_CVPIXELBUFFER_WIDTH_KEY.to_string(),
            CvAttachmentValue::I32(0),
        );
        attrs2.insert(
            K_CVPIXELBUFFER_HEIGHT_KEY.to_string(),
            CvAttachmentValue::I32(64),
        );
        assert_eq!(
            cv_pixel_buffer_pool_create(&attrs2).err(),
            Some(kCVReturnInvalidSize)
        );
    }

    #[test]
    fn cg_color_space_synthesis_contract() {
        // ICC profile alone is enough.
        let mut att = CvDictionary::new();
        att.insert(
            K_CVIMAGEBUFFER_ICC_PROFILE_KEY.to_string(),
            CvAttachmentValue::Str("icc".to_string()),
        );
        let cs = cv_image_buffer_create_color_space_from_attachments(&att).unwrap();
        assert!(cs.icc_profile);
        // Partial color triple -> None.
        let mut att = CvDictionary::new();
        att.insert(
            K_CVIMAGEBUFFER_COLOR_PRIMARIES_KEY.to_string(),
            CvAttachmentValue::Str("ITU_R_709_2".to_string()),
        );
        assert!(cv_image_buffer_create_color_space_from_attachments(&att).is_none());
        // Empty -> None.
        assert!(cv_image_buffer_create_color_space_from_attachments(&CvDictionary::new()).is_none());
    }
}
