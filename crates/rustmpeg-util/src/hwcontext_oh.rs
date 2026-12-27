//! `libavutil/hwcontext_oh.c` + `hwcontext_oh.h` (FFmpeg release/9.1,
//! upstream `6f15ff604593a812df10eb506960fe870557fc76`): the OpenHarmony
//! codec hardware device backend.
//!
//! The C translation unit is tiny: one `device_create` callback
//! ([`oh_device_create`]) that rejects any device selection (OpenHarmony
//! codec devices cannot be opened by name), and the backend descriptor
//! [`FF_HWCONTEXT_TYPE_OH`] (C `ff_hwcontext_type_oh`) advertising
//! `AV_PIX_FMT_OHCODEC` as the only hardware pixel format.
//!
//! The OpenHarmony SDK header
//! `<multimedia/player_framework/native_avcodec_base.h>` is *not* needed:
//! the only type it contributes, `OHNativeWindow`, is opaque and appears
//! solely behind the `void *native_window` field of
//! [`AVOHCodecDeviceContext`].
//!
//! ## Safe-Rust modeling notes
//!
//! * [`HWContextType`] (hwcontext_internal.h) is reproduced field-for-field.
//!   C function pointers become plain safe-Rust `fn` pointers; C `void *`
//!   parameters that are only ever stored/forwarded stay raw pointers
//!   (`*mut c_void`), which are safe to *hold* in this
//!   `#![forbid(unsafe_code)]` crate — they are never dereferenced here.
//! * [`AVHWDeviceContext`] / [`AVHWFramesContext`] keep the C field order and
//!   types. The leading `const AVClass *av_class` makes the C struct an
//!   AVOptions-enabled object, so the option storage is the embedded
//!   [`OptObject`] (crate convention, cf. `AVCodecContext::opts`) and
//!   `av_class()` exposes the C field.
//! * The generic `hwcontext.c` lifecycle (`av_hwdevice_ctx_alloc` etc.) is
//!   NOT part of this translation unit and is intentionally not ported here
//!   (`.rustmpeg/PROGRESS.json` records hwcontext.c as not feasible in the
//!   safe-Rust clean-room port). Everything defined below is exactly what
//!   `hwcontext_oh.c` itself needs.
//!
//! Oracle: `tests/oracle_util_hwcontext_oh.rs` checks the descriptor against
//! the C designated initializer, the struct layouts against `sizeof`, and the
//! device-type / pixel-format names against the system FFmpeg 9.1 CLI
//! (`-pix_fmts`, `-hwaccels`, `-hwaccel ohcodec`).

use crate::buffer::{AVBufferPool, AVBufferRef};
use crate::error::AVERROR_UNKNOWN;
use crate::frame::AVFrame;
use crate::log::{av_log, AV_LOG_ERROR};
use crate::opt::{AVClass, AVDictionary, OptObject};
use crate::pixfmt::AV_PIX_FMT_NONE;
use std::ffi::c_void;

/// `AV_PIX_FMT_OHCODEC` (pixfmt.h): hardware decoding through OpenHarmony.
///
/// The descriptor table in [`crate::pixfmt`] stores this entry as id 266
/// (`"ohcodec"`, `AV_PIX_FMT_FLAG_HWACCEL`) but exports no named constant;
/// this is the constant the `pix_fmts` initializer of
/// [`FF_HWCONTEXT_TYPE_OH`] uses.
pub const AV_PIX_FMT_OHCODEC: i32 = 266;

/// `enum AVHWDeviceType` (hwcontext.h), in declaration order.
///
/// `AV_HWDEVICE_TYPE_OHCODEC` is the last entry (14), added for the
/// OpenHarmony codec device. There is no `_NB` sentinel in this enum
/// (unlike most FFmpeg enums).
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
    /// OpenHarmony Codec device.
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

/// `AVOHCodecDeviceContext` (hwcontext_oh.h): OpenHarmony codec device
/// context.
///
/// `#[repr(C)]` with a single pointer field: identical layout to the C
/// struct (`sizeof == sizeof(void *)`, pointer alignment).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct AVOHCodecDeviceContext {
    /// `void *native_window` — pointer to OHNativeWindow (opaque).
    ///
    /// Raw pointer exactly like C: safe to hold, never dereferenced by this
    /// module.
    pub native_window: *mut c_void,
}

impl Default for AVOHCodecDeviceContext {
    /// Zero-initialized, like `av_mallocz(sizeof(AVOHCodecDeviceContext))`.
    fn default() -> Self {
        Self {
            native_window: std::ptr::null_mut(),
        }
    }
}

/// `AVHWDeviceContext` (hwcontext.h): aggregates all the hardware/vendor
/// specific "high-level" state, reference-counted with the AVBuffer mechanism
/// upstream.
///
/// The C struct is AVOptions-enabled (leading `const AVClass *av_class`), so
/// the option-addressable storage is the embedded [`OptObject`] (crate
/// convention, cf. `AVCodecContext::opts`);
/// [`AVHWDeviceContext::av_class`] exposes the C field. `hwctx` /
/// `user_opaque` stay opaque raw pointers exactly like C (`void *`).
#[derive(Debug)]
pub struct AVHWDeviceContext {
    /// AVOptions storage; C `const AVClass *av_class` is its class.
    pub opts: OptObject,
    /// C `enum AVHWDeviceType type` — set at allocation, never changed.
    pub type_: AVHWDeviceType,
    /// C `void *hwctx` — format-specific context. For this backend an
    /// [`AVOHCodecDeviceContext`], allocated with `device_hwctx_size` bytes.
    pub hwctx: *mut c_void,
    /// C `void (*free)(struct AVHWDeviceContext *ctx)` — called when the
    /// last reference is released, immediately before the context is freed.
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// C `void *user_opaque` — arbitrary user data for the `free` callback.
    pub user_opaque: *mut c_void,
}

impl AVHWDeviceContext {
    /// C `ctx->av_class`.
    #[must_use]
    pub fn av_class(&self) -> &AVClass {
        self.opts.class()
    }
}

/// `AVHWFramesContext` (hwcontext.h): a set/pool of hardware frames tied to
/// an [`AVHWDeviceContext`].
///
/// Same modeling as [`AVHWDeviceContext`]: the leading `const AVClass
/// *av_class` is the class of the embedded [`OptObject`]; `device_ctx` is a
/// non-owning raw pointer into `device_ref`'s data (self-referential in C,
/// so a raw pointer is the only safe representation).
#[derive(Debug)]
pub struct AVHWFramesContext {
    /// AVOptions storage; C `const AVClass *av_class` is its class.
    pub opts: OptObject,
    /// C `AVBufferRef *device_ref` — owned reference to the parent device.
    pub device_ref: Option<AVBufferRef>,
    /// C `AVHWDeviceContext *device_ctx` — `device_ref->data`, set by
    /// `av_hwframe_ctx_init()`.
    pub device_ctx: *mut AVHWDeviceContext,
    /// C `void *hwctx` — format-specific frame context (NULL for OHCODEC:
    /// `frames_hwctx_size == 0`).
    pub hwctx: *mut c_void,
    /// C `void (*free)(struct AVHWFramesContext *ctx)`.
    pub free: Option<fn(&mut AVHWFramesContext)>,
    /// C `void *user_opaque`.
    pub user_opaque: *mut c_void,
    /// C `AVBufferPool *pool` — frame pool, allocated internally when NULL.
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
}

/// `AVHWFramesConstraints` (hwcontext.h): constraints on hardware frames for
/// a device, returned by `av_hwdevice_get_hwframe_constraints()`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AVHWFramesConstraints {
    /// C `enum AVPixelFormat *valid_hw_formats` — NULL-terminated list;
    /// `None` is the C NULL. The C list includes the `AV_PIX_FMT_NONE`
    /// terminator, mirrored by the last `i32` of the `Vec`.
    pub valid_hw_formats: Option<Vec<i32>>,
    /// C `enum AVPixelFormat *valid_sw_formats` — NULL-terminated, may be
    /// NULL when unknown.
    pub valid_sw_formats: Option<Vec<i32>>,
    /// C `int min_width` (0 if not known).
    pub min_width: i32,
    /// C `int min_height`.
    pub min_height: i32,
    /// C `int max_width` (`INT_MAX` if not known / no limit).
    pub max_width: i32,
    /// C `int max_height`.
    pub max_height: i32,
}

// ---------------------------------------------------------------------------
// HWContextType callback signatures (hwcontext_internal.h).
//
// C `AVHWDeviceContext *` / `AVHWFramesContext *` (non-const) become
// `&mut …`; `const` pointers become `&…`. C `void *` that is only stored or
// forwarded stays a raw pointer. `enum AVPixelFormat **formats` (an
// allocation-returning out-parameter) becomes `&mut Vec<i32>`.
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
    fn(&mut AVHWDeviceContext, Option<*const c_void>, &mut AVHWFramesConstraints) -> i32;
/// C `int (*frames_init)(AVHWFramesContext *ctx)`.
pub type FramesInitFn = fn(&mut AVHWFramesContext) -> i32;
/// C `void (*frames_uninit)(AVHWFramesContext *ctx)`.
pub type FramesUninitFn = fn(&mut AVHWFramesContext);
/// C `int (*frames_get_buffer)(AVHWFramesContext *ctx, AVFrame *frame)`.
pub type FramesGetBufferFn = fn(&mut AVHWFramesContext, &mut AVFrame) -> i32;
/// C `AVBufferRef *(*transfer_buffer_alloc)(void *device_ref, size_t size)`.
pub type TransferBufferAllocFn = fn(*mut c_void, usize) -> Option<AVBufferRef>;
/// C `int (*transfer_get_formats)(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub type TransferGetFormatsFn =
    fn(&mut AVHWFramesContext, AVHWFrameTransferDirection, &mut Vec<i32>) -> i32;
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
/// fields except `device_create` are `None` for the OHCODEC backend, exactly
/// like the C designated initializer leaves them NULL.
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

/// `ff_hwcontext_type_oh` (hwcontext_oh.c): the OHCODEC backend descriptor.
///
/// Field-for-field the C designated initializer:
/// `type = AV_HWDEVICE_TYPE_OHCODEC`, `name = "ohcodec"`,
/// `device_hwctx_size = sizeof(AVOHCodecDeviceContext)`,
/// `device_create = oh_device_create`,
/// `pix_fmts = { AV_PIX_FMT_OHCODEC, AV_PIX_FMT_NONE }`.
pub static FF_HWCONTEXT_TYPE_OH: HWContextType = HWContextType {
    type_: AVHWDeviceType::AV_HWDEVICE_TYPE_OHCODEC,
    name: "ohcodec",
    pix_fmts: &[AV_PIX_FMT_OHCODEC, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<AVOHCodecDeviceContext>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: 0,
    device_create: Some(oh_device_create),
    device_derive: None,
    device_init: None,
    device_uninit: None,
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

/// `oh_device_create()` (hwcontext_oh.c): the OHCODEC `device_create`
/// callback.
///
/// OpenHarmony codec devices cannot be selected by name: any non-empty
/// `device` string is rejected with [`AVERROR_UNKNOWN`] after an
/// `AV_LOG_ERROR` log; `NULL` / empty selects the default device and
/// succeeds. `opts` and `flags` are ignored, exactly like in C.
pub fn oh_device_create(
    ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    let _ = (opts, flags); // C leaves both unused.
    if let Some(device) = device {
        if !device.is_empty() {
            av_log(
                Some(&ctx.opts),
                AV_LOG_ERROR,
                "Device selection unsupported.\n",
            );
            return AVERROR_UNKNOWN;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opt::{AVClass, OptObject};
    use std::mem::size_of;
    use std::sync::Arc;

    fn device_ctx() -> AVHWDeviceContext {
        AVHWDeviceContext {
            opts: OptObject::new(Arc::new(AVClass::new("AVHWDeviceContext"))),
            type_: AVHWDeviceType::AV_HWDEVICE_TYPE_OHCODEC,
            hwctx: std::ptr::null_mut(),
            free: None,
            user_opaque: std::ptr::null_mut(),
        }
    }

    #[test]
    fn oh_device_create_null_or_empty_succeeds() {
        let mut ctx = device_ctx();
        assert_eq!(oh_device_create(&mut ctx, None, None, 0), 0);
        assert_eq!(oh_device_create(&mut ctx, Some(""), None, 0), 0);
    }

    #[test]
    fn oh_device_create_rejects_selection() {
        let mut ctx = device_ctx();
        assert_eq!(
            oh_device_create(&mut ctx, Some("0"), None, 0),
            AVERROR_UNKNOWN
        );
        assert_eq!(
            oh_device_create(&mut ctx, Some("ohcodec"), None, 0),
            AVERROR_UNKNOWN
        );
    }

    #[test]
    fn descriptor_matches_c_initializer() {
        let t = &FF_HWCONTEXT_TYPE_OH;
        assert_eq!(t.type_, AVHWDeviceType::AV_HWDEVICE_TYPE_OHCODEC);
        assert_eq!(t.name, "ohcodec");
        assert_eq!(t.device_hwctx_size, size_of::<AVOHCodecDeviceContext>());
        assert_eq!(t.device_hwconfig_size, 0);
        assert_eq!(t.frames_hwctx_size, 0);
        assert_eq!(t.pix_fmts, &[AV_PIX_FMT_OHCODEC, AV_PIX_FMT_NONE]);
        assert!(t.device_create.is_some());
        assert!(t.device_derive.is_none());
        assert!(t.device_init.is_none());
        assert!(t.device_uninit.is_none());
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
        assert_eq!(
            size_of::<AVOHCodecDeviceContext>(),
            size_of::<*mut c_void>()
        );
        assert_eq!(AVHWDeviceType::AV_HWDEVICE_TYPE_NONE as i32, 0);
        assert_eq!(AVHWDeviceType::AV_HWDEVICE_TYPE_OHCODEC as i32, 14);
        assert_eq!(AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_FROM as i32, 0);
        assert_eq!(AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_TO as i32, 1);
        assert_eq!(AV_PIX_FMT_OHCODEC, 266);
        assert_eq!(AVERROR_UNKNOWN, -0x4E4B_4E55);
    }
}
