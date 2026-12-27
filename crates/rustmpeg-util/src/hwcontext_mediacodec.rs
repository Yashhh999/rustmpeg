//! `libavutil/hwcontext_mediacodec.c` + `hwcontext_mediacodec.h` (FFmpeg
//! release/9.1, upstream `6f15ff604593a812df10eb506960fe870557fc76`): the
//! Android MediaCodec hardware device backend.
//!
//! The C translation unit is small: one `device_create` callback
//! ([`mc_device_create`]) that rejects device selection and parses the
//! `create_window` option, one `device_init` callback ([`mc_device_init`])
//! that optionally creates a persistent input surface through
//! `dlopen("libmediandk.so")` +
//! `dlsym(..., "AMediaCodec_createPersistentInputSurface")`, one
//! `device_uninit` callback ([`mc_device_uninit`]) that releases the
//! surface, and the backend descriptor [`ff_hwcontext_type_mediacodec`]
//! (C `ff_hwcontext_type_mediacodec`) advertising
//! `AV_PIX_FMT_MEDIACODEC` as the only hardware pixel format.
//!
//! # Safe-Rust model (the crate is `#![forbid(unsafe_code)]`)
//!
//! * [`HWContextType`] (hwcontext_internal.h) is reproduced field-for-field;
//!   C function pointers become plain safe-Rust `fn` pointers.  The backend
//!   files of this crate are self-contained translation units (cf.
//!   `hwcontext_oh`, `hwcontext_vdpau`, `hwcontext_vaapi`, `hwcontext_drm`),
//!   so the `hwcontext.h` / `hwcontext_internal.h` types are mirrored here.
//! * [`AVHWDeviceContext`] keeps the C field order.  The leading
//!   `const AVClass *av_class` is `Option<Arc<AVClass>>` (set by
//!   `av_hwdevice_ctx_alloc` in C, which is not part of this translation
//!   unit — `.rustmpeg/PROGRESS.json` records `hwcontext.c` as not feasible
//!   in the safe-Rust clean-room port).
//! * **`hwctx` is embedded** (the `hwcontext_drm` pattern): C
//!   `av_hwdevice_ctx_alloc()` always `av_mallocz()`es
//!   `device_hwctx_size` bytes for this backend (`sizeof
//!   (MediaCodecDeviceContext) != 0`) and the C callbacks cast
//!   `ctx->hwctx` without a NULL check, so the port stores the
//!   [`MediaCodecDeviceContext`] directly.  This is also the only way to
//!   keep the C raw pointer fields (`*mut c_void` is `!Send`/`!Sync`, so a
//!   `Box<dyn Any + Send + Sync>` like the vdpau/vaapi backends use cannot
//!   hold this struct).
//! * `void *` fields that are only stored, tested for NULL or forwarded stay
//!   raw pointers (`*mut c_void`), which are safe to *hold* in this crate —
//!   they are never dereferenced here.
//! * **Dynamic loading.**  C calls `dlopen`/`dlsym`/`dlclose` and
//!   `ANativeWindow_release`.  The safe-Rust port cannot: the
//!   `dlopen`+`dlsym` pair is modeled by a process-wide hook
//!   ([`set_mediacodec_loader`]) and `dlclose` by a symmetric hook
//!   ([`set_mediacodec_unloader`]) that the embedding application installs
//!   (on Android it performs the real load/unload in its own unsafe code
//!   and returns the two load stages separately so the `mc_device_init`
//!   failure paths stay bit-exact).  With no hooks installed the load fails
//!   like a host without `libmediandk.so` and the handle is simply cleared.
//!   `ANativeWindow_release` is modeled by dropping the owned
//!   [`ANativeWindow`] handle (the payload's `Drop` runs).
//! * **`ANativeWindow`.**  The C struct body is private to libandroid; the
//!   port models the handle as an owned token with an arbitrary payload.
//!   `AVMediaCodecDeviceContext.native_window` is typed
//!   `Option<Box<ANativeWindow>>` (the C header declares `void *`); the
//!   `#[repr(C)]` layout is unchanged (both are one pointer-sized word).
//! * **`create_window` parsing.**  C `atoi()` is ported bit-exactly
//!   (private `c_atoi`) through the crate-wide [`crate::opt::c_strtol`]:
//!   leading whitespace, optional sign, decimal digits, saturation at the
//!   host `long` width (32-bit Windows/LLP64, 64-bit Unix/LP64) and the
//!   `(int)` truncation.  C standard UB on overflow is thereby resolved
//!   exactly like the C build on the host.  A `create_window` entry with a
//!   NULL value is UB in C (`atoi(NULL)`); the port maps it to 0
//!   (documented deviation).
//! * **`device[0]`.**  C tests the first byte of the device string; the port
//!   checks `d.as_bytes().first() != Some(&0)` so a leading NUL behaves like
//!   the empty C string.
//! * **Log context.**  `av_log(ctx, ...)` is emitted with the context when
//!   `av_class` is set (an [`OptObject`] view of the class is materialized;
//!   the device class has no log-level-offset field, so the level is
//!   unchanged) and as `av_log(None, ...)` for a bare
//!   [`AVHWDeviceContext::new`] shell (the vdpau/vaapi convention).
//!
//! Oracle: `tests/oracle_util_hwcontext_mediacodec.rs` checks the descriptor
//! against the C designated initializer, the struct layouts against
//! `sizeof`, the behavior against a gcc-compiled C harness of the unmodified
//! upstream source (differential), and the device-type / pixel-format names
//! against the system FFmpeg 9.1 CLI (`-pix_fmts`, `-hwaccels`,
//! `-init_hw_device mediacodec=...`).

use std::any::Any;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex};

use crate::buffer::{AVBufferPool, AVBufferRef};
use crate::error::AVERROR_UNKNOWN;
use crate::frame::AVFrame;
use crate::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR};
use crate::opt::{
    av_dict_iterate, class_category, AVDictionary, AVDictionaryEntry, AVClass, OptObject,
};
use crate::pixfmt::AV_PIX_FMT_NONE;
use crate::version::LIBAVUTIL_VERSION_INT;

/// `AV_PIX_FMT_MEDIACODEC` (pixfmt.h): hardware decoding through MediaCodec.
///
/// The descriptor table in [`crate::pixfmt`] stores this entry as id 164
/// (`"mediacodec"`, `AV_PIX_FMT_FLAG_HWACCEL`) but exports no named
/// constant; this is the constant the `pix_fmts` initializer of
/// [`ff_hwcontext_type_mediacodec`] uses.
pub const AV_PIX_FMT_MEDIACODEC: i32 = 164;

/// `enum AVHWDeviceType` (hwcontext.h), in declaration order.
///
/// `AV_HWDEVICE_TYPE_MEDIACODEC` is 10; there is no `_NB` sentinel in this
/// enum (unlike most FFmpeg enums).
#[allow(non_camel_case_types)] // the C names are the API
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum AVHWDeviceType {
    AV_HWDEVICE_TYPE_NONE = 0,
    AV_HWDEVICE_TYPE_VDPAU = 1,
    AV_HWDEVICE_TYPE_CUDA = 2,
    AV_HWDEVICE_TYPE_VAAPI = 3,
    AV_HWDEVICE_TYPE_DXVA2 = 4,
    AV_HWDEVICE_TYPE_QSV = 5,
    AV_HWDEVICE_TYPE_VIDEOTOOLBOX = 6,
    AV_HWDEVICE_TYPE_D3D11VA = 7,
    AV_HWDEVICE_TYPE_DRM = 8,
    AV_HWDEVICE_TYPE_OPENCL = 9,
    AV_HWDEVICE_TYPE_MEDIACODEC = 10,
    AV_HWDEVICE_TYPE_VULKAN = 11,
    AV_HWDEVICE_TYPE_D3D12VA = 12,
    AV_HWDEVICE_TYPE_AMF = 13,
    AV_HWDEVICE_TYPE_OHCODEC = 14,
}

/// `enum AVHWFrameTransferDirection` (hwcontext.h).
#[allow(non_camel_case_types)] // the C names are the API
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum AVHWFrameTransferDirection {
    /// Transfer the data from the queried hw frame.
    AV_HWFRAME_TRANSFER_DIRECTION_FROM = 0,
    /// Transfer the data to the queried hw frame.
    AV_HWFRAME_TRANSFER_DIRECTION_TO = 1,
}

// ---------------------------------------------------------------------------
// media/NdkMediaError.h — media_status_t.  Crate convention: C enums with
// aliased / non-sequential values are i32 constants (cf. pixfmt/samplefmt).
// ---------------------------------------------------------------------------

/// `media_status_t` (media/NdkMediaError.h): the NDK media status codes.
pub type MediaStatus = i32;

/// `AMEDIA_OK` — the requested media operation completed successfully.
pub const AMEDIA_OK: MediaStatus = 0;
/// `AMEDIACODEC_ERROR_INSUFFICIENT_RESOURCE` — required resource was not
/// able to be allocated.
pub const AMEDIACODEC_ERROR_INSUFFICIENT_RESOURCE: MediaStatus = 1100;
/// `AMEDIACODEC_ERROR_RECLAIMED` — the resource manager reclaimed the media
/// resource; the codec must be released.
pub const AMEDIACODEC_ERROR_RECLAIMED: MediaStatus = 1101;
/// `AMEDIA_ERROR_BASE`.
pub const AMEDIA_ERROR_BASE: MediaStatus = -10000;
/// `AMEDIA_ERROR_UNKNOWN` (= `AMEDIA_ERROR_BASE`).
pub const AMEDIA_ERROR_UNKNOWN: MediaStatus = AMEDIA_ERROR_BASE;
/// `AMEDIA_ERROR_MALFORMED`.
pub const AMEDIA_ERROR_MALFORMED: MediaStatus = AMEDIA_ERROR_BASE - 1;
/// `AMEDIA_ERROR_UNSUPPORTED`.
pub const AMEDIA_ERROR_UNSUPPORTED: MediaStatus = AMEDIA_ERROR_BASE - 2;
/// `AMEDIA_ERROR_INVALID_OBJECT`.
pub const AMEDIA_ERROR_INVALID_OBJECT: MediaStatus = AMEDIA_ERROR_BASE - 3;
/// `AMEDIA_ERROR_INVALID_PARAMETER`.
pub const AMEDIA_ERROR_INVALID_PARAMETER: MediaStatus = AMEDIA_ERROR_BASE - 4;
/// `AMEDIA_ERROR_INVALID_OPERATION`.
pub const AMEDIA_ERROR_INVALID_OPERATION: MediaStatus = AMEDIA_ERROR_BASE - 5;
/// `AMEDIA_ERROR_END_OF_STREAM`.
pub const AMEDIA_ERROR_END_OF_STREAM: MediaStatus = AMEDIA_ERROR_BASE - 6;
/// `AMEDIA_ERROR_IO`.
pub const AMEDIA_ERROR_IO: MediaStatus = AMEDIA_ERROR_BASE - 7;
/// `AMEDIA_ERROR_WOULD_BLOCK`.
pub const AMEDIA_ERROR_WOULD_BLOCK: MediaStatus = AMEDIA_ERROR_BASE - 8;
/// `AMEDIA_DRM_ERROR_BASE`.
pub const AMEDIA_DRM_ERROR_BASE: MediaStatus = -20000;
/// `AMEDIA_IMGREADER_ERROR_BASE`.
pub const AMEDIA_IMGREADER_ERROR_BASE: MediaStatus = -30000;

/// `ANativeWindow` (android/native_window.h) — opaque native window handle.
///
/// The C struct body is private to libandroid; the port models the handle as
/// an owned token with an arbitrary payload.  `ANativeWindow_release()` is
/// modeled by dropping the handle (the payload's `Drop` runs), which is what
/// [`mc_device_uninit`] does with `dev->native_window`.
#[derive(Default)]
pub struct ANativeWindow {
    /// Opaque payload (C: the struct body is private to libandroid).
    pub opaque: Option<Box<dyn Any + Send + Sync>>,
}

impl ANativeWindow {
    /// A window carrying `opaque`.
    #[must_use]
    pub fn new(opaque: Box<dyn Any + Send + Sync>) -> Self {
        Self { opaque: Some(opaque) }
    }

    /// The payload downcast to `T` (C: the embedder casts the opaque handle).
    #[must_use]
    pub fn opaque<T: 'static>(&self) -> Option<&T> {
        self.opaque.as_ref()?.downcast_ref::<T>()
    }
}

impl std::fmt::Debug for ANativeWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ANativeWindow")
            .field("opaque", &self.opaque.is_some())
            .finish_non_exhaustive()
    }
}

/// `ANativeWindow_release(ANativeWindow *window)` — release a native window.
///
/// The port takes ownership of the handle and drops it (the payload's
/// `Drop` runs); the C `dev->native_window = NULL` is the `Option::take()`
/// at the call site.
#[allow(non_snake_case)] // the C API name
pub fn ANativeWindow_release(window: Box<ANativeWindow>) {
    drop(window);
}

// ---------------------------------------------------------------------------
// hwcontext_mediacodec.h — public device context
// ---------------------------------------------------------------------------

/// `AVMediaCodecDeviceContext` (hwcontext_mediacodec.h): MediaCodec details,
/// allocated as `AVHWDeviceContext.hwctx`.
///
/// `#[repr(C)]` with the C field order: identical layout to the C struct
/// (`2 * sizeof(void *) + sizeof(int)` + tail padding, pointer alignment) on
/// every host.
#[derive(Debug)]
#[repr(C)]
pub struct AVMediaCodecDeviceContext {
    /// `void *surface` — android/view/Surface handle, to be filled by the
    /// user; the default surface used by decoders on this device.
    ///
    /// Raw pointer exactly like C: safe to hold, never dereferenced by this
    /// module (only tested for NULL).
    pub surface: *mut c_void,
    /// `void *native_window` — pointer to ANativeWindow.
    ///
    /// The C field is `void *`; the port types it as the owned
    /// [`ANativeWindow`] box (the only safe representation: the C code
    /// assigns the `create_surface` result here and releases it in
    /// `mc_device_uninit`).  One pointer-sized word, so the `#[repr(C)]`
    /// layout is unchanged.
    pub native_window: Option<Box<ANativeWindow>>,
    /// `int create_window` — enable createPersistentInputSurface
    /// automatically (disabled by default).  Set directly or through the
    /// `create_window` AVDictionary option of `av_hwdevice_ctx_create()`.
    pub create_window: i32,
}

impl Default for AVMediaCodecDeviceContext {
    /// Zero-initialized, like `av_mallocz(sizeof(AVMediaCodecDeviceContext))`.
    fn default() -> Self {
        Self {
            surface: ptr::null_mut(),
            native_window: None,
            create_window: 0,
        }
    }
}

/// `MediaCodecDeviceContext` (hwcontext_mediacodec.c): the private device
/// context, the first member of which is the public
/// [`AVMediaCodecDeviceContext`] (C casts `ctx->hwctx` to both).
///
/// Exposed for the oracle tests; `#[repr(C)]` with the C field order, so
/// `size_of::<Self>()` is exactly the C `sizeof(MediaCodecDeviceContext)`
/// (40 bytes on LP64, 20 on ILP32).
#[derive(Debug)]
#[repr(C)]
pub struct MediaCodecDeviceContext {
    /// `AVMediaCodecDeviceContext ctx`.
    pub ctx: AVMediaCodecDeviceContext,
    /// `void *libmedia` — the `dlopen("libmediandk.so", RTLD_NOW)` handle
    /// (`NULL` when not loaded).  Raw pointer exactly like C: safe to hold,
    /// never dereferenced (only tested for NULL).
    pub libmedia: *mut c_void,
    /// `media_status_t (*create_surface)(ANativeWindow **surface)` — the
    /// `dlsym(handle, "AMediaCodec_createPersistentInputSurface")` result
    /// (`NULL` when not resolved).
    pub create_surface: Option<CreateSurfaceFn>,
}

impl Default for MediaCodecDeviceContext {
    /// Zero-initialized, like `av_mallocz(device_hwctx_size)`.
    fn default() -> Self {
        Self {
            ctx: AVMediaCodecDeviceContext::default(),
            libmedia: ptr::null_mut(),
            create_surface: None,
        }
    }
}

// ---------------------------------------------------------------------------
// hwcontext.h — public structs (self-contained backend mirror)
// ---------------------------------------------------------------------------

/// `AVHWDeviceContext` (hwcontext.h): aggregates all the hardware/vendor
/// specific "high-level" state, reference-counted with the AVBuffer mechanism
/// upstream.
///
/// The C struct is reference-counted through an `AVBufferRef`; this port
/// hands out the plain struct (the generic `hwcontext.c` lifecycle is not
/// part of this translation unit).  The leading `const AVClass *av_class`
/// makes the C struct an AVOptions-enabled object; it is
/// [`hwdevice_ctx_class`] when allocated through
/// [`AVHWDeviceContext::new_mediacodec`] and `None` in a bare
/// [`AVHWDeviceContext::new`] shell (the vdpau/vaapi convention).
///
/// `hwctx` is the *embedded* [`MediaCodecDeviceContext`] (the
/// `hwcontext_drm` pattern): C `av_hwdevice_ctx_alloc()` always allocates
/// it (`device_hwctx_size != 0`) and the C callbacks cast it without a NULL
/// check.  See the module docs for why it is not a `Box<dyn Any + Send +
/// Sync>` like the vdpau/vaapi backends.
pub struct AVHWDeviceContext {
    /// `const AVClass *av_class`.
    pub av_class: Option<Arc<AVClass>>,
    /// `enum AVHWDeviceType type` — set at allocation, never changed.
    pub type_: AVHWDeviceType,
    /// C `void *hwctx` — the format-specific context, embedded.
    pub hwctx: MediaCodecDeviceContext,
    /// `void (*free)(struct AVHWDeviceContext *ctx)` — called when the last
    /// reference is released, immediately before the context is freed.
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// `void *user_opaque` — arbitrary user data for the `free` callback.
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for AVHWDeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWDeviceContext")
            .field("type", &self.type_)
            .field("hwctx", &self.hwctx)
            .field("has_free", &self.free.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for AVHWDeviceContext {
    fn default() -> Self {
        Self::new(AVHWDeviceType::AV_HWDEVICE_TYPE_NONE)
    }
}

impl AVHWDeviceContext {
    /// `av_hwdevice_ctx_alloc(type)` shell: a zeroed context of the given
    /// type with a zeroed [`MediaCodecDeviceContext`] in `hwctx` (C:
    /// `av_mallocz(device_hwctx_size)`).
    #[must_use]
    pub fn new(type_: AVHWDeviceType) -> Self {
        Self {
            av_class: None,
            type_,
            hwctx: MediaCodecDeviceContext::default(),
            free: None,
            user_opaque: None,
        }
    }

    /// `av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_MEDIACODEC)`: the
    /// [`hwdevice_ctx_class`] class and a zeroed [`MediaCodecDeviceContext`]
    /// in `hwctx`.
    #[must_use]
    pub fn new_mediacodec() -> Self {
        Self {
            av_class: Some(Arc::new(hwdevice_ctx_class())),
            type_: AVHWDeviceType::AV_HWDEVICE_TYPE_MEDIACODEC,
            hwctx: MediaCodecDeviceContext::default(),
            free: None,
            user_opaque: None,
        }
    }
}

/// `AVHWFramesContext` (hwcontext.h): a set/pool of hardware frames tied to
/// an [`AVHWDeviceContext`].  The MediaCodec backend registers no
/// `frames_*` callbacks, so only the type shape (the `HWContextType`
/// signatures) is needed; the fields mirror the C struct.
pub struct AVHWFramesContext {
    /// `const AVClass *av_class`.
    pub av_class: Option<Arc<AVClass>>,
    /// `AVBufferRef *device_ref` — owned reference to the parent device.
    pub device_ref: Option<Arc<AVHWDeviceContext>>,
    /// `AVHWDeviceContext *device_ctx` — the same shared device.
    pub device_ctx: Option<Arc<AVHWDeviceContext>>,
    /// `void *hwctx` — format-specific frame context (`NULL` for MediaCodec:
    /// `frames_hwctx_size == 0`).
    pub hwctx: Option<Box<dyn Any + Send + Sync>>,
    /// `void (*free)(struct AVHWFramesContext *ctx)`.
    pub free: Option<fn(&mut AVHWFramesContext)>,
    /// `void *user_opaque`.
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
    /// `AVBufferPool *pool`.
    pub pool: Option<Arc<AVBufferPool>>,
    /// `int initial_pool_size`.
    pub initial_pool_size: i32,
    /// `enum AVPixelFormat format` — the HW surface format.
    pub format: i32,
    /// `enum AVPixelFormat sw_format` — the software data layout.
    pub sw_format: i32,
    /// `int width, height` — allocated dimensions.
    pub width: i32,
    pub height: i32,
}

impl std::fmt::Debug for AVHWFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWFramesContext")
            .field("format", &self.format)
            .field("sw_format", &self.sw_format)
            .field("width", &self.width)
            .field("height", &self.height)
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
            initial_pool_size: 0,
            format: AV_PIX_FMT_NONE,
            sw_format: AV_PIX_FMT_NONE,
            width: 0,
            height: 0,
        }
    }
}

/// `AVHWFramesConstraints` (hwcontext.h): constraints on hardware frames for
/// a device, returned by `av_hwdevice_get_hwframe_constraints()`.
///
/// The format lists are `AV_PIX_FMT_NONE`-terminated `Vec<i32>`s (C: heap
/// arrays owned by the caller, released with `av_hwframe_constraints_free`).
#[derive(Debug, Default)]
pub struct AVHWFramesConstraints {
    /// `enum AVPixelFormat *valid_hw_formats`.
    pub valid_hw_formats: Option<Vec<i32>>,
    /// `enum AVPixelFormat *valid_sw_formats`.
    pub valid_sw_formats: Option<Vec<i32>>,
    /// `int min_width` (0 if not known).
    pub min_width: i32,
    /// `int min_height`.
    pub min_height: i32,
    /// `int max_width` (`INT_MAX` if not known / no limit).
    pub max_width: i32,
    /// `int max_height`.
    pub max_height: i32,
}

// ---------------------------------------------------------------------------
// hwcontext_internal.h — HWContextType callback signatures.
//
// C `AVHWDeviceContext *` / `AVHWFramesContext *` (non-const) become
// `&mut …`; `const` pointers become `&…`.  C `void *` that is only stored or
// forwarded stays a raw pointer / opaque box.  Signatures match the
// vdpau/vaapi backend mirrors.
// ---------------------------------------------------------------------------

/// C `int (*device_create)(AVHWDeviceContext *ctx, const char *device, AVDictionary *opts, int flags)`.
pub type DeviceCreateFn =
    fn(&mut AVHWDeviceContext, Option<&str>, Option<&AVDictionary>, i32) -> i32;
/// C `int (*device_derive)(AVHWDeviceContext *dst_ctx, AVHWDeviceContext *src_ctx, AVDictionary *opts, int flags)`.
pub type DeviceDeriveFn =
    fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32;
/// C `int (*device_init)(AVHWDeviceContext *ctx)`.
pub type DeviceInitFn = fn(&mut AVHWDeviceContext) -> i32;
/// C `void (*device_uninit)(AVHWDeviceContext *ctx)`.
pub type DeviceUninitFn = fn(&mut AVHWDeviceContext);
/// C `int (*frames_get_constraints)(AVHWDeviceContext *ctx, const void *hwconfig, AVHWFramesConstraints *constraints)`.
pub type FramesGetConstraintsFn =
    fn(&mut AVHWDeviceContext, Option<&(dyn Any + Send + Sync)>, &mut AVHWFramesConstraints) -> i32;
/// C `int (*frames_init)(AVHWFramesContext *ctx)`.
pub type FramesInitFn = fn(&mut AVHWFramesContext) -> i32;
/// C `void (*frames_uninit)(AVHWFramesContext *ctx)`.
pub type FramesUninitFn = fn(&mut AVHWFramesContext);
/// C `int (*frames_get_buffer)(AVHWFramesContext *ctx, AVFrame *frame)`.
pub type FramesGetBufferFn = fn(&mut AVHWFramesContext, &mut AVFrame) -> i32;
/// C `AVBufferRef *(*transfer_buffer_alloc)(void *device_ref, size_t size)`.
pub type TransferBufferAllocFn = fn(Option<&mut (dyn Any + Send + Sync)>, usize) -> Option<AVBufferRef>;
/// C `int (*transfer_get_formats)(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub type TransferGetFormatsFn =
    fn(&mut AVHWFramesContext, AVHWFrameTransferDirection, &mut Option<Vec<i32>>) -> i32;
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

/// `HWContextType` (hwcontext_internal.h): the backend descriptor.
///
/// Every callback is a safe-Rust `fn` pointer; C `void *` / opaque
/// parameters are modeled as documented on the individual type aliases. All
/// fields except `device_create` / `device_init` / `device_uninit` are
/// `None` for the MediaCodec backend, exactly like the C designated
/// initializer leaves them NULL.
///
/// `PartialEq` is intentionally not derived: comparing `fn` pointers with
/// `==` is meaningless in Rust (use [`std::ptr::fn_addr_eq`]).
#[derive(Debug, Clone, Copy)]
pub struct HWContextType {
    /// C `enum AVHWDeviceType type`.
    pub type_: AVHWDeviceType,
    /// C `const char *name`.
    pub name: &'static str,
    /// C `const enum AVPixelFormat *pix_fmts` — NULL-terminated array. The
    /// slice includes the `AV_PIX_FMT_NONE` terminator, like C.
    pub pix_fmts: &'static [i32],
    /// C `size_t device_hwctx_size` — size of the public hardware-specific
    /// device context (`AVHWDeviceContext.hwctx`).
    pub device_hwctx_size: usize,
    /// C `size_t device_hwconfig_size` — size of the hardware-specific
    /// device configuration (used to query hwframe constraints).
    pub device_hwconfig_size: usize,
    /// C `size_t frames_hwctx_size` — size of the public frame-pool
    /// hardware-specific context (`AVHWFramesContext.hwctx`).
    pub frames_hwctx_size: usize,
    /// C `int (*device_create)(AVHWDeviceContext *ctx, const char *device, AVDictionary *opts, int flags)`.
    pub device_create: Option<DeviceCreateFn>,
    /// C `int (*device_derive)(AVHWDeviceContext *dst_ctx, AVHWDeviceContext *src_ctx, AVDictionary *opts, int flags)`.
    pub device_derive: Option<DeviceDeriveFn>,
    /// C `int (*device_init)(AVHWDeviceContext *ctx)`.
    pub device_init: Option<DeviceInitFn>,
    /// C `void (*device_uninit)(AVHWDeviceContext *ctx)`.
    pub device_uninit: Option<DeviceUninitFn>,
    /// C `int (*frames_get_constraints)(AVHWDeviceContext *ctx, const void *hwconfig, AVHWFramesConstraints *constraints)`.
    pub frames_get_constraints: Option<FramesGetConstraintsFn>,
    /// C `int (*frames_init)(AVHWFramesContext *ctx)`.
    pub frames_init: Option<FramesInitFn>,
    /// C `void (*frames_uninit)(AVHWFramesContext *ctx)`.
    pub frames_uninit: Option<FramesUninitFn>,
    /// C `int (*frames_get_buffer)(AVHWFramesContext *ctx, AVFrame *frame)`.
    pub frames_get_buffer: Option<FramesGetBufferFn>,
    /// C `AVBufferRef *(*transfer_buffer_alloc)(void *device_ref, size_t size)`.
    pub transfer_buffer_alloc: Option<TransferBufferAllocFn>,
    /// C `int (*transfer_get_formats)(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
    pub transfer_get_formats: Option<TransferGetFormatsFn>,
    /// C `int (*transfer_data_to)(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
    pub transfer_data_to: Option<TransferDataToFn>,
    /// C `int (*transfer_data_from)(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
    pub transfer_data_from: Option<TransferDataFromFn>,
    /// C `int (*map_to)(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src, int flags)`.
    pub map_to: Option<MapToFn>,
    /// C `int (*map_from)(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src, int flags)`.
    pub map_from: Option<MapFromFn>,
    /// C `int (*frames_derive_to)(AVHWFramesContext *dst_ctx, AVHWFramesContext *src_ctx, int flags)`.
    pub frames_derive_to: Option<FramesDeriveToFn>,
    /// C `int (*frames_derive_from)(AVHWFramesContext *dst_ctx, AVHWFramesContext *src_ctx, int flags)`.
    pub frames_derive_from: Option<FramesDeriveFromFn>,
}

/// `const HWContextType ff_hwcontext_type_mediacodec` (hwcontext_mediacodec.c).
///
/// Field-for-field the C designated initializer:
/// `type = AV_HWDEVICE_TYPE_MEDIACODEC`, `name = "mediacodec"`,
/// `device_hwctx_size = sizeof(MediaCodecDeviceContext)`,
/// `device_create = mc_device_create`, `device_init = mc_device_init`,
/// `device_uninit = mc_device_uninit`,
/// `pix_fmts = { AV_PIX_FMT_MEDIACODEC, AV_PIX_FMT_NONE }`.
#[allow(non_upper_case_globals)] // the C symbol is the API
pub static ff_hwcontext_type_mediacodec: HWContextType = HWContextType {
    type_: AVHWDeviceType::AV_HWDEVICE_TYPE_MEDIACODEC,
    name: "mediacodec",
    pix_fmts: &[AV_PIX_FMT_MEDIACODEC, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<MediaCodecDeviceContext>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: 0,
    device_create: Some(mc_device_create),
    device_derive: None,
    device_init: Some(mc_device_init),
    device_uninit: Some(mc_device_uninit),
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

// ---------------------------------------------------------------------------
// hwcontext.c — the device class (provided because the generic lifecycle is
// not ported; see the module docs).
// ---------------------------------------------------------------------------

/// `hwdevice_ctx_get_name()` (hwcontext.c): `ctx->hw_type->name`.
///
/// For every context created by this module the hardware type is MediaCodec,
/// so the item name is `"mediacodec"`.
pub fn hwdevice_ctx_get_name(_obj: &OptObject) -> String {
    "mediacodec".to_string()
}

/// `static const AVClass hwdevice_ctx_class` (hwcontext.c):
/// `.class_name = "AVHWDeviceContext"`, `.item_name = hwdevice_ctx_get_name`,
/// `.category = AV_CLASS_CATEGORY_HWDEVICE`,
/// `.version = LIBAVUTIL_VERSION_INT`.
#[must_use]
pub fn hwdevice_ctx_class() -> AVClass {
    AVClass {
        class_name: "AVHWDeviceContext",
        item_name: Some(hwdevice_ctx_get_name),
        version: LIBAVUTIL_VERSION_INT,
        category: class_category::HWDEVICE,
        ..AVClass::new("AVHWDeviceContext")
    }
}

/// `av_log(ctx, level, msg)`: the C context is an AVOptions-enabled object
/// (leading `const AVClass *av_class`).  The port materializes the class
/// into an [`OptObject`] view (the device class has no log-level-offset
/// field, so the level is unchanged) and falls back to `av_log(None, ...)`
/// when `av_class` is unset (a bare [`AVHWDeviceContext::new`] shell).
fn ctx_log(ctx: &AVHWDeviceContext, level: i32, msg: &str) {
    match &ctx.av_class {
        Some(class) => {
            let obj = OptObject::fake(class.clone());
            av_log(Some(&obj), level, msg);
        }
        None => av_log(None, level, msg),
    }
}

// ---------------------------------------------------------------------------
// Dynamic loading — the safe-Rust model (see the module docs).
// ---------------------------------------------------------------------------

/// `media_status_t (*create_surface)(ANativeWindow **surface)` — the
/// `AMediaCodec_createPersistentInputSurface` entry point resolved by
/// `dlsym(handle, "AMediaCodec_createPersistentInputSurface")`.
///
/// The safe-Rust signature passes the out-parameter as a mutable reference
/// to the owned window (C: `ANativeWindow **`); [`mc_device_init`] discards
/// the return value exactly as in C.
pub type CreateSurfaceFn = fn(&mut Option<Box<ANativeWindow>>) -> MediaStatus;

/// The two stages of [`mc_device_init`]'s dynamic load, exactly as the C
/// code performs them:
/// * `handle: None` — `dlopen("libmediandk.so", RTLD_NOW)` returned NULL →
///   `AVERROR_UNKNOWN`, `libmedia` / `create_surface` stay NULL.
/// * `handle: Some(_), create_surface: None` — `dlsym` returned NULL →
///   `AVERROR_UNKNOWN`, but `libmedia` IS set (so [`mc_device_uninit`]
///   still runs `dlclose`).
/// * both `Some` — success.
///
/// `PartialEq` is intentionally not derived: `create_surface` is a fn
/// pointer, and comparing fn pointers with `==` is meaningless in Rust (use
/// [`std::ptr::fn_addr_eq`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct MediaCodecLoad {
    /// `dlopen` result: the opaque library handle (`NULL` on failure).
    pub handle: Option<*mut c_void>,
    /// `dlsym` result: the resolved entry point (`NULL` on failure).
    pub create_surface: Option<CreateSurfaceFn>,
}

/// The `dlopen("libmediandk.so", RTLD_NOW)` +
/// `dlsym(handle, "AMediaCodec_createPersistentInputSurface")` pair of
/// [`mc_device_init`], modeled as a safe hook.
///
/// The C code calls the real dynamic loader; the safe-Rust port cannot
/// (`#![forbid(unsafe_code)]`).  The embedding application installs a loader
/// that performs the real load (on Android, via JNI / `dlopen` in its own
/// unsafe code) and returns the two stages separately so the failure paths
/// stay bit-exact.  With no loader installed the load fails like a host
/// without `libmediandk.so` (`dlopen` returns NULL).
pub type MediaCodecLoader = fn() -> MediaCodecLoad;

/// The `dlclose(s->libmedia)` of [`mc_device_uninit`], modeled as a safe
/// hook (symmetric with [`MediaCodecLoader`]).
///
/// C calls the real `dlclose`; the safe-Rust port cannot.  The embedding
/// application installs an unloader that performs the real unload (on
/// Android).  With no unloader installed the handle is simply cleared — the
/// default, where no unload side effect is observable in safe Rust.
pub type MediaCodecUnloader = fn(*mut c_void);

static MEDIA_CODEC_LOADER: Mutex<Option<MediaCodecLoader>> = Mutex::new(None);
static MEDIA_CODEC_UNLOADER: Mutex<Option<MediaCodecUnloader>> = Mutex::new(None);

/// Install the process-wide MediaCodec dynamic loader (C: the real
/// `dlopen` / `dlsym`).  `None` restores the default (a failed `dlopen`).
pub fn set_mediacodec_loader(loader: Option<MediaCodecLoader>) {
    *MEDIA_CODEC_LOADER
        .lock()
        .expect("mediacodec loader lock") = loader;
}

/// Install the process-wide MediaCodec `dlclose` hook.  `None` restores the
/// default (the handle is cleared without an unload side effect).
pub fn set_mediacodec_unloader(unloader: Option<MediaCodecUnloader>) {
    *MEDIA_CODEC_UNLOADER
        .lock()
        .expect("mediacodec unloader lock") = unloader;
}

/// The installed loader, or the default failed `dlopen`.
fn mediacodec_dlopen_dlsym() -> MediaCodecLoad {
    // Copy the fn pointer out before calling: a loader that (re-)installs
    // itself must not deadlock on the non-reentrant mutex.
    let loader = *MEDIA_CODEC_LOADER
        .lock()
        .expect("mediacodec loader lock");
    match loader {
        Some(f) => f(),
        None => MediaCodecLoad::default(),
    }
}

/// The installed unloader, if any.
fn mediacodec_dlclose() -> Option<MediaCodecUnloader> {
    *MEDIA_CODEC_UNLOADER
        .lock()
        .expect("mediacodec unloader lock")
}

// ---------------------------------------------------------------------------
// hwcontext_mediacodec.c — the callbacks
// ---------------------------------------------------------------------------

/// C `atoi()` (stdlib.h): `(int)strtol(nptr, NULL, 10)`.
///
/// Delegates to the crate-wide [`crate::opt::c_strtol`], which saturates at
/// the host `long` width (`core::ffi::c_long`: 32-bit on Windows/LLP64,
/// 64-bit on Unix/LP64) exactly like the C library, and the `(int)` cast
/// truncates (frame.rs `clong_to_int` convention).  C standard UB on
/// overflow is thereby resolved the same way as the C build on the host.
#[allow(clippy::unnecessary_cast)] // c_long is i32 on Windows/LLP64, i64 on LP64
fn c_atoi(s: &str) -> i32 {
    crate::opt::c_strtol(s, 10).0 as i32
}

/// `mc_device_create()` (hwcontext_mediacodec.c): the MediaCodec
/// `device_create` callback.
///
/// Any non-empty `device` string is rejected with [`AVERROR_UNKNOWN`] after
/// an `AV_LOG_ERROR` log (MediaCodec devices cannot be selected by name);
/// `NULL` / empty selects the default device.  The `create_window` option
/// (C `atoi`, bit-exact) is parsed from `opts`; `flags` is ignored.
pub fn mc_device_create(
    ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    let _ = flags; // C leaves flags unused.

    // if (device && device[0]) — the first BYTE is tested, so a leading NUL
    // behaves like the empty C string.
    if device.is_some_and(|d| matches!(d.as_bytes().first(), Some(&b) if b != 0)) {
        ctx_log(ctx, AV_LOG_ERROR, "Device selection unsupported.\n");
        return AVERROR_UNKNOWN;
    }

    // MediaCodecDeviceContext *s = ctx->hwctx;
    // AVMediaCodecDeviceContext *dev = &s->ctx;
    // const AVDictionaryEntry *entry = NULL;
    // while ((entry = av_dict_iterate(opts, entry)))
    let create_window = {
        let s = &mut ctx.hwctx;
        let dev = &mut s.ctx;
        let mut entry: Option<&AVDictionaryEntry> = None;
        while let Some(e) = av_dict_iterate(opts, entry) {
            entry = Some(e);
            // if (!strcmp(entry->key, "create_window"))
            if e.key == "create_window" {
                // dev->create_window = atoi(entry->value);
                // C dereferences a NULL value here (UB); the port maps it
                // to 0 (documented deviation).
                dev.create_window = c_atoi(e.value.as_deref().unwrap_or(""));
            }
        }
        dev.create_window
    };

    // av_log(ctx, AV_LOG_DEBUG, "%s createPersistentInputSurface\n",
    //        dev->create_window ? "Enable" : "Disable");
    ctx_log(
        ctx,
        AV_LOG_DEBUG,
        &format!(
            "{} createPersistentInputSurface\n",
            if create_window != 0 { "Enable" } else { "Disable" }
        ),
    );

    0
}

/// `mc_device_init()` (hwcontext_mediacodec.c): the MediaCodec
/// `device_init` callback.
///
/// Returns 0 immediately when `surface` or `native_window` is already set,
/// or when `create_window` is 0 (the backward-compatible dummy-device path).
/// Otherwise it performs the `dlopen("libmediandk.so", RTLD_NOW)` +
/// `dlsym(..., "AMediaCodec_createPersistentInputSurface")` pair through the
/// installed [`MediaCodecLoader`] and, on success, calls
/// `create_surface(&native_window)` and stores the result in
/// `dev->native_window` (the return value is discarded, exactly as in C).
pub fn mc_device_init(ctx: &mut AVHWDeviceContext) -> i32 {
    // MediaCodecDeviceContext *s = ctx->hwctx;
    // AVMediaCodecDeviceContext *dev = (AVMediaCodecDeviceContext *)s;
    let MediaCodecDeviceContext {
        ctx: dev,
        libmedia,
        create_surface,
    } = &mut ctx.hwctx;

    // ANativeWindow *native_window = NULL;
    // if (dev->surface) return 0;
    if !dev.surface.is_null() {
        return 0;
    }
    // if (dev->native_window) return 0;
    if dev.native_window.is_some() {
        return 0;
    }
    // For backward compatibility, don't return error for a dummy
    // AVHWDeviceContext without surface or native_window.
    // if (!dev->create_window) return 0;
    if dev.create_window == 0 {
        return 0;
    }

    // s->libmedia = dlopen("libmediandk.so", RTLD_NOW);
    let load = mediacodec_dlopen_dlsym();
    *libmedia = load.handle.unwrap_or(ptr::null_mut());
    // if (!s->libmedia) return AVERROR_UNKNOWN;
    if libmedia.is_null() {
        return AVERROR_UNKNOWN;
    }

    // s->create_surface = dlsym(s->libmedia, "AMediaCodec_createPersistentInputSurface");
    *create_surface = load.create_surface;
    // if (!s->create_surface) return AVERROR_UNKNOWN;
    let Some(create_surface) = *create_surface else {
        return AVERROR_UNKNOWN;
    };

    // s->create_surface(&native_window);
    let mut native_window: Option<Box<ANativeWindow>> = None;
    create_surface(&mut native_window);
    // dev->native_window = native_window;
    dev.native_window = native_window;
    0
}

/// `mc_device_uninit()` (hwcontext_mediacodec.c): the MediaCodec
/// `device_uninit` callback.
///
/// Does nothing when `libmedia` is NULL.  Otherwise it releases
/// `dev->native_window` ([`ANativeWindow_release`], modeled by dropping the
/// owned handle), clears it, and "unloads" the library (C `dlclose`,
/// through the installed [`MediaCodecUnloader`]; the port clears the opaque
/// handle either way — see the module docs).  `create_surface` is left
/// untouched, exactly as in C.
pub fn mc_device_uninit(ctx: &mut AVHWDeviceContext) {
    // MediaCodecDeviceContext *s = ctx->hwctx;
    // AVMediaCodecDeviceContext *dev = ctx->hwctx;
    let MediaCodecDeviceContext {
        ctx: dev,
        libmedia,
        ..
    } = &mut ctx.hwctx;

    // if (!s->libmedia) return;
    if libmedia.is_null() {
        return;
    }

    // if (dev->native_window) {
    //     ANativeWindow_release(dev->native_window);
    //     dev->native_window = NULL;
    // }
    if let Some(window) = dev.native_window.take() {
        ANativeWindow_release(window);
    }

    // dlclose(s->libmedia);
    if let Some(unload) = mediacodec_dlclose() {
        unload(*libmedia);
    }
    // s->libmedia = NULL;
    *libmedia = ptr::null_mut();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::av_dict_set;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Serializes the tests that install a process-wide loader.
    static LOADER_LOCK: Mutex<()> = Mutex::new(());
    static CREATE_SURFACE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static RELEASE_CALLS: AtomicUsize = AtomicUsize::new(0);

    /// Payload whose `Drop` counts `ANativeWindow_release()` calls.
    struct ReleaseCounter;
    impl Drop for ReleaseCounter {
        fn drop(&mut self) {
            RELEASE_CALLS.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn loader_ok() -> MediaCodecLoad {
        MediaCodecLoad {
            handle: Some(0x1234 as *mut c_void),
            create_surface: Some(test_create_surface),
        }
    }
    fn loader_open_fail() -> MediaCodecLoad {
        MediaCodecLoad::default()
    }
    fn loader_sym_fail() -> MediaCodecLoad {
        MediaCodecLoad {
            handle: Some(0x1234 as *mut c_void),
            create_surface: None,
        }
    }
    fn test_create_surface(window: &mut Option<Box<ANativeWindow>>) -> MediaStatus {
        CREATE_SURFACE_CALLS.fetch_add(1, Ordering::SeqCst);
        *window = Some(Box::new(ANativeWindow::new(Box::new(ReleaseCounter))));
        AMEDIA_OK
    }

    fn device_ctx() -> AVHWDeviceContext {
        AVHWDeviceContext::new_mediacodec()
    }

    fn dict(pairs: &[(&str, &str)]) -> AVDictionary {
        let mut d: Option<AVDictionary> = None;
        for (k, v) in pairs {
            assert_eq!(av_dict_set(&mut d, Some(k), Some(v), 0), 0);
        }
        d.expect("non-empty dict")
    }

    #[test]
    fn descriptor_matches_c_initializer() {
        let t = &ff_hwcontext_type_mediacodec;
        assert_eq!(t.type_, AVHWDeviceType::AV_HWDEVICE_TYPE_MEDIACODEC);
        assert_eq!(t.name, "mediacodec");
        assert_eq!(t.device_hwctx_size, size_of::<MediaCodecDeviceContext>());
        assert_eq!(t.device_hwconfig_size, 0);
        assert_eq!(t.frames_hwctx_size, 0);
        assert_eq!(t.pix_fmts, &[AV_PIX_FMT_MEDIACODEC, AV_PIX_FMT_NONE]);
        let expected: DeviceCreateFn = mc_device_create;
        assert!(std::ptr::fn_addr_eq(t.device_create.unwrap(), expected));
        let expected: DeviceInitFn = mc_device_init;
        assert!(std::ptr::fn_addr_eq(t.device_init.unwrap(), expected));
        let expected: DeviceUninitFn = mc_device_uninit;
        assert!(std::ptr::fn_addr_eq(t.device_uninit.unwrap(), expected));
        assert!(t.device_derive.is_none());
        assert!(t.frames_get_constraints.is_none());
        assert!(t.frames_init.is_none());
        assert!(t.frames_uninit.is_none());
        assert!(t.frames_get_buffer.is_none());
        assert!(t.transfer_buffer_alloc.is_none());
        assert!(t.transfer_get_formats.is_none());
        assert!(t.transfer_data_to.is_none());
        assert!(t.transfer_data_from.is_none());
        assert!(t.map_to.is_none());
        assert!(t.map_from.is_none());
        assert!(t.frames_derive_to.is_none());
        assert!(t.frames_derive_from.is_none());
    }

    #[test]
    fn layout_and_discriminants() {
        use std::mem::{align_of, size_of};
        // sizeof(MediaCodecDeviceContext) == 2 * sizeof(void*) + 8 on LP64
        // (AVMediaCodecDeviceContext 24 + libmedia 8 + create_surface 8).
        assert_eq!(
            size_of::<AVMediaCodecDeviceContext>(),
            2 * size_of::<*mut c_void>() + size_of::<i32>() + 4
        );
        assert_eq!(
            size_of::<MediaCodecDeviceContext>(),
            size_of::<AVMediaCodecDeviceContext>() + 2 * size_of::<*mut c_void>()
        );
        assert_eq!(
            align_of::<MediaCodecDeviceContext>(),
            align_of::<*mut c_void>()
        );
        assert_eq!(AVHWDeviceType::AV_HWDEVICE_TYPE_NONE as i32, 0);
        assert_eq!(AVHWDeviceType::AV_HWDEVICE_TYPE_MEDIACODEC as i32, 10);
        assert_eq!(AVHWDeviceType::AV_HWDEVICE_TYPE_OHCODEC as i32, 14);
        assert_eq!(
            AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_FROM as i32,
            0
        );
        assert_eq!(
            AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_TO as i32,
            1
        );
        assert_eq!(AV_PIX_FMT_MEDIACODEC, 164);
        assert_eq!(AVERROR_UNKNOWN, -0x4E4B_4E55);
        // Zeroed image, like av_mallocz(device_hwctx_size).
        let zero = MediaCodecDeviceContext::default();
        assert!(zero.libmedia.is_null());
        assert!(zero.create_surface.is_none());
        assert!(zero.ctx.surface.is_null());
        assert!(zero.ctx.native_window.is_none());
        assert_eq!(zero.ctx.create_window, 0);
    }

    #[test]
    fn device_create_rejects_selection() {
        let mut ctx = device_ctx();
        let d = dict(&[("create_window", "1")]);
        assert_eq!(
            mc_device_create(&mut ctx, Some("0"), Some(&d), 123),
            AVERROR_UNKNOWN
        );
        assert_eq!(
            mc_device_create(&mut ctx, Some("mediacodec"), None, 0),
            AVERROR_UNKNOWN
        );
        // NULL / empty / leading-NUL device selects the default device.
        assert_eq!(mc_device_create(&mut ctx, None, None, 0), 0);
        assert_eq!(mc_device_create(&mut ctx, Some(""), None, 0), 0);
        assert_eq!(mc_device_create(&mut ctx, Some("\0abc"), None, 0), 0);
    }

    #[test]
    fn device_create_parses_create_window() {
        // C atoi overflow is UB; the crate resolves it like the C build on
        // the host: c_strtol saturates at the host `long` width (32-bit
        // Windows/LLP64, 64-bit Unix/LP64) and the (int) cast truncates.
        let (cw_2p31, cw_big, cw_longmin, cw_2p32) = if cfg!(windows) {
            (i32::MAX, i32::MAX, i32::MIN, i32::MAX)
        } else {
            (i32::MIN, -1, 0, 0)
        };
        let cases: &[(&str, i32)] = &[
            ("1", 1),
            ("0", 0),
            ("2", 2),
            ("-1", -1),
            ("abc", 0),
            ("  12abc", 12),
            ("+7", 7),
            ("\t\n 3", 3),
            ("2147483648", cw_2p31),
            ("99999999999999999999", cw_big),
            ("-99999999999999999999", if cfg!(windows) { i32::MIN } else { 0 }),
            ("4294967296", cw_2p32),
            ("-9223372036854775808", cw_longmin),
            ("", 0),
        ];
        for (value, want) in cases {
            let mut ctx = device_ctx();
            let d = dict(&[("create_window", value)]);
            let _guard = LOADER_LOCK.lock().unwrap();
            let ret = mc_device_create(&mut ctx, None, Some(&d), 0);
            drop(_guard);
            assert_eq!(ret, 0, "value {value:?}");
            assert_eq!(ctx.hwctx.ctx.create_window, *want, "value {value:?}");
        }
    }

    #[test]
    fn c_atoi_edges() {
        assert_eq!(c_atoi(""), 0);
        assert_eq!(c_atoi("   "), 0);
        assert_eq!(c_atoi("+"), 0);
        assert_eq!(c_atoi("-"), 0);
        assert_eq!(c_atoi("0x10"), 0);
        assert_eq!(c_atoi("12.5"), 12);
        assert_eq!(c_atoi("2147483647"), 2147483647);
        assert_eq!(c_atoi("-2147483648"), -2147483648);
        // Out-of-int-range values follow the host `long` width (see
        // device_create_parses_create_window).
        if cfg!(windows) {
            assert_eq!(c_atoi("9223372036854775807"), i32::MAX);
            assert_eq!(c_atoi("-9223372036854775808"), i32::MIN);
        } else {
            assert_eq!(c_atoi("9223372036854775807"), -1); // (int)LONG_MAX
            assert_eq!(c_atoi("-9223372036854775808"), 0); // (int)LONG_MIN
        }
    }

    #[test]
    fn device_init_short_circuits() {
        static SURFACE_SENTINEL: u8 = 0;
        let _guard = LOADER_LOCK.lock().unwrap();
        set_mediacodec_loader(Some(loader_ok));
        CREATE_SURFACE_CALLS.store(0, Ordering::SeqCst);

        // surface set -> 0, no load.
        let mut ctx = device_ctx();
        ctx.hwctx.ctx.surface = &SURFACE_SENTINEL as *const u8 as *mut c_void;
        assert_eq!(mc_device_init(&mut ctx), 0);
        assert_eq!(CREATE_SURFACE_CALLS.load(Ordering::SeqCst), 0);

        // native_window set -> 0, no load.
        let mut ctx = device_ctx();
        ctx.hwctx.ctx.native_window = Some(Box::new(ANativeWindow::default()));
        ctx.hwctx.ctx.create_window = 1;
        assert_eq!(mc_device_init(&mut ctx), 0);
        assert_eq!(CREATE_SURFACE_CALLS.load(Ordering::SeqCst), 0);

        // create_window == 0 -> 0, no load.
        let mut ctx = device_ctx();
        assert_eq!(mc_device_init(&mut ctx), 0);
        assert_eq!(CREATE_SURFACE_CALLS.load(Ordering::SeqCst), 0);

        set_mediacodec_loader(None);
    }

    #[test]
    fn device_init_load_failures() {
        let _guard = LOADER_LOCK.lock().unwrap();

        // dlopen fails: libmedia / create_surface stay NULL.
        set_mediacodec_loader(Some(loader_open_fail));
        let mut ctx = device_ctx();
        ctx.hwctx.ctx.create_window = 1;
        assert_eq!(mc_device_init(&mut ctx), AVERROR_UNKNOWN);
        assert!(ctx.hwctx.libmedia.is_null());
        assert!(ctx.hwctx.create_surface.is_none());
        assert!(ctx.hwctx.ctx.native_window.is_none());

        // dlsym fails: libmedia IS set, create_surface NULL.
        set_mediacodec_loader(Some(loader_sym_fail));
        let mut ctx = device_ctx();
        ctx.hwctx.ctx.create_window = 1;
        assert_eq!(mc_device_init(&mut ctx), AVERROR_UNKNOWN);
        assert!(!ctx.hwctx.libmedia.is_null());
        assert!(ctx.hwctx.create_surface.is_none());
        assert!(ctx.hwctx.ctx.native_window.is_none());

        // uninit still runs (dlclose) when libmedia is set.
        mc_device_uninit(&mut ctx);
        assert!(ctx.hwctx.libmedia.is_null());

        set_mediacodec_loader(None);
    }

    #[test]
    fn device_init_success_and_reinit() {
        let _guard = LOADER_LOCK.lock().unwrap();
        set_mediacodec_loader(Some(loader_ok));
        CREATE_SURFACE_CALLS.store(0, Ordering::SeqCst);
        RELEASE_CALLS.store(0, Ordering::SeqCst);

        let mut ctx = device_ctx();
        ctx.hwctx.ctx.create_window = 1;
        assert_eq!(mc_device_init(&mut ctx), 0);
        assert_eq!(CREATE_SURFACE_CALLS.load(Ordering::SeqCst), 1);
        assert!(!ctx.hwctx.libmedia.is_null());
        assert!(ctx.hwctx.create_surface.is_some());
        assert!(ctx.hwctx.ctx.native_window.is_some());

        // Second init returns 0 immediately (native_window set).
        assert_eq!(mc_device_init(&mut ctx), 0);
        assert_eq!(CREATE_SURFACE_CALLS.load(Ordering::SeqCst), 1);

        // uninit releases the window and clears libmedia.
        mc_device_uninit(&mut ctx);
        assert_eq!(RELEASE_CALLS.load(Ordering::SeqCst), 1);
        assert!(ctx.hwctx.ctx.native_window.is_none());
        assert!(ctx.hwctx.libmedia.is_null());
        // create_surface is left untouched, like C.
        assert!(ctx.hwctx.create_surface.is_some());
        // Second uninit is a no-op.
        mc_device_uninit(&mut ctx);
        assert_eq!(RELEASE_CALLS.load(Ordering::SeqCst), 1);

        set_mediacodec_loader(None);
    }

    #[test]
    fn device_init_create_surface_error_still_succeeds() {
        let _guard = LOADER_LOCK.lock().unwrap();
        // create_surface returns an error and leaves *surface NULL: the C
        // code discards the return value and stores NULL, returning 0.
        fn err_surface(window: &mut Option<Box<ANativeWindow>>) -> MediaStatus {
            *window = None;
            AMEDIA_ERROR_UNKNOWN
        }
        set_mediacodec_loader(Some(|| MediaCodecLoad {
            handle: Some(0x1234 as *mut c_void),
            create_surface: Some(err_surface),
        }));
        let mut ctx = device_ctx();
        ctx.hwctx.ctx.create_window = 1;
        assert_eq!(mc_device_init(&mut ctx), 0);
        assert!(ctx.hwctx.ctx.native_window.is_none());
        assert!(!ctx.hwctx.libmedia.is_null());
        // A second init retries the load (native_window still NULL).
        assert_eq!(mc_device_init(&mut ctx), 0);
        set_mediacodec_loader(None);
    }

    #[test]
    fn uninit_without_load_is_noop() {
        let mut ctx = device_ctx();
        mc_device_uninit(&mut ctx); // libmedia NULL: returns immediately.
        assert!(ctx.hwctx.libmedia.is_null());
        assert!(ctx.hwctx.create_surface.is_none());
    }

    #[test]
    fn device_uninit_calls_unloader() {
        static UNLOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
        static UNLOAD_HANDLE: AtomicUsize = AtomicUsize::new(0);
        fn unload(handle: *mut c_void) {
            UNLOAD_CALLS.fetch_add(1, Ordering::SeqCst);
            UNLOAD_HANDLE.store(handle as usize, Ordering::SeqCst);
        }
        let _guard = LOADER_LOCK.lock().unwrap();
        set_mediacodec_unloader(Some(unload));
        set_mediacodec_loader(Some(loader_ok));
        UNLOAD_CALLS.store(0, Ordering::SeqCst);
        UNLOAD_HANDLE.store(0, Ordering::SeqCst);

        let mut ctx = device_ctx();
        ctx.hwctx.ctx.create_window = 1;
        assert_eq!(mc_device_init(&mut ctx), 0);
        let handle = ctx.hwctx.libmedia;
        mc_device_uninit(&mut ctx);
        assert_eq!(UNLOAD_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(UNLOAD_HANDLE.load(Ordering::SeqCst), handle as usize);
        // Second uninit: libmedia NULL, no dlclose.
        mc_device_uninit(&mut ctx);
        assert_eq!(UNLOAD_CALLS.load(Ordering::SeqCst), 1);

        set_mediacodec_loader(None);
        set_mediacodec_unloader(None);
    }

    #[test]
    fn log_context_with_and_without_class() {
        // With av_class set (new_mediacodec), the log callback receives the
        // context; with a bare shell it receives None.  Both produce the
        // same message; the oracle test checks the C-exact text.
        let ctx = device_ctx();
        assert!(ctx.av_class.is_some());
        let class = ctx.av_class.as_ref().unwrap();
        assert_eq!(class.class_name, "AVHWDeviceContext");
        assert_eq!(class.category, class_category::HWDEVICE);
        assert_eq!(class.version, LIBAVUTIL_VERSION_INT);
        let obj = OptObject::fake(ctx.av_class.clone().unwrap());
        assert_eq!(crate::log::item_name(&obj), "mediacodec");

        let mut bare = AVHWDeviceContext::new(AVHWDeviceType::AV_HWDEVICE_TYPE_MEDIACODEC);
        assert!(bare.av_class.is_none());
        assert_eq!(
            mc_device_create(&mut bare, Some("x"), None, 0),
            AVERROR_UNKNOWN
        );
    }
}
