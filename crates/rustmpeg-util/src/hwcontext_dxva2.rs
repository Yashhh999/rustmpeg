//! `libavutil/hwcontext_dxva2.c` + `hwcontext_dxva2.h` (FFmpeg release/9.1,
//! upstream `6f15ff604593a812df10eb506960fe870557fc76`): the DXVA2 hardware
//! device backend (Direct3D9 + DXVA2 COD video services).
//!
//! The C translation unit implements the `AV_HWDEVICE_TYPE_DXVA2` backend:
//! the device context (`dxva2_device_create*` / `dxva2_device_free`, which
//! `dlopen`s `d3d9.dll` / `dxva2.dll` and builds a
//! `IDirect3DDeviceManager9`), the frames context (a fixed-size pool of
//! `IDirect3DSurface9` objects created through
//! `IDirectXVideoAccelerationService::CreateSurface`), and the software
//! <-> hardware transfer / mapping callbacks (`dxva2_map_frame`,
//! `dxva2_transfer_data_to/from`, `dxva2_map_from`).
//!
//! # C -> Rust mapping
//!
//! | C                                                        | Rust |
//! |----------------------------------------------------------|------|
//! | `HRESULT`, `FAILED(hr)`, `S_OK`, `E_FAIL`, ...           | [`HRESULT`] (`i32`), [`failed`], [`S_OK`], [`E_FAIL`], ... |
//! | `D3DFORMAT`, `D3DPOOL`, `DWORD`, `UINT`, `BOOL`, `HANDLE`| `u32` / `i32` / `usize` (the C typedefs; `HANDLE` is `usize`, `INVALID_HANDLE_VALUE` is `usize::MAX`) |
//! | `GUID` (dxva2api.h)                                      | [`GUID`] (`#[repr(C)]`, identical layout) |
//! | `IDirect3D9`, `IDirect3D9Ex`, `IDirect3DDevice9`, ...    | traits [`IDirect3D9`], [`IDirect3D9Ex`], [`IDirect3DDevice9`], [`IDirect3DDevice9Ex`], [`IDirect3DDeviceManager9`], [`IDirectXVideoAccelerationService`], [`IDirect3DSurface9`], [`IDirectXVideoDecoder`]; objects are `Arc<dyn Trait>` |
//! | `dlopen` / `dlsym` / `dlclose` (compat/w32dlfcn.h)       | [`LibraryLoader`] / [`Library`] / [`Symbol`] traits + thread-local injection ([`dxva2_set_library_loader`]) |
//! | `IDirect3DSurface9*` surface identity (`data[3]`)        | [`Surface`] handle: a `usize` registry key carried as the pool-buffer *content* + `data_offset[3]` mirror |
//! | `AVHWDeviceContext` / `AVHWFramesContext`                | [`AVHWDeviceContext`] / [`AVHWFramesContext`] shells (hwcontext.c is not ported, see below) |
//! | `ffhwframesctx(ctx)->pool_internal`                      | [`AVHWFramesContext::pool_internal`] |
//! | `HWMapDescriptor` (hwcontext_internal.h)                 | [`HWMapDescriptor`], stored in `AVFrame.opaque` |
//! | `DXVA2Mapping { uint32_t palette_dummy[256]; }`          | [`DXVA2Mapping`] (plus the locked-bits / surface handles Rust frames cannot alias) |
//! | `enum AVPixelFormat`                                     | `i32` (crate convention, `pixfmt.rs`) |
//!
//! # Safe-Rust adaptations (documented deviations)
//!
//! The crate is `#![forbid(unsafe_code)]`; every COM pointer, raw `HANDLE`
//! and `void *` of the C original is modelled with owned Rust state. The
//! observable behaviour (return codes, call sequences, pixel data, buffer
//! contents) is unchanged:
//!
//! 1. **COM objects are `Arc<dyn Trait>`.** C manipulates COM pointers with
//!    manual `Release()`; Rust shares `Arc<dyn Trait>` and the port calls
//!    `release()` explicitly at exactly the C call sites (the simulated
//!    refcount is a `Cell`/`Atomic` inside the mock; the `Arc` owns the
//!    lifetime). The traits carry `Send + Sync` supertraits because the
//!    buffer-pool opaque is `Box<dyn Any + Send + Sync>` (`buffer.rs`).
//! 2. **Surface handle encoding.** C stores the `IDirect3DSurface9*` *pointer
//!    value* as the pool buffer data (`av_buffer_create((uint8_t*)surface,
//!    sizeof(**hwctx->surfaces), ...)`, `sizeof` == 8 on 64-bit hosts —
//!    verified against the Windows SDK) and reads it back as
//!    `(IDirect3DSurface9*)frame->data[3]`. Safe Rust cannot manufacture a
//!    `Vec<u8>` whose data pointer is an arbitrary integer, so the surface
//!    identity is a `usize` registry key ([`register_surface`] /
//!    [`lookup_surface`]): the key is the *content* of `frame.buf[0]`
//!    (little-endian `usize` bytes) and `frame.data_offset[3]` holds the key
//!    itself (the numeric mirror of C's `data[3]` pointer). The registry
//!    holds `Weak` references; the strong references live in
//!    `DXVA2FramesContext.surfaces_internal`, exactly as C owns the surfaces
//!    through the frames context. A frame outliving its frames context reads
//!    a dangling key -> `lookup_surface` returns `None` (C: use-after-free).
//! 3. **Surface lifetime.** C's frame `buf[0]` is the pool `AVBufferRef`
//!    itself, so dropping the last frame reference returns the buffer to the
//!    pool. The crate's `AVFrame.buf[0]` is the simplified `frame::AVBuffer`
//!    (an `Arc<Vec<u8>>` with no free callback), so the owning
//!    [`crate::buffer::AVBufferRef`] is moved into `frame.opaque`
//!    (`AVOpaque::new(buf)`), the same model as the VDPAU backend.
//! 4. **Pool opaque snapshot.** C passes the `AVHWFramesContext *` itself as
//!    the `av_buffer_pool_init2` opaque and re-derives the surface array and
//!    the `nb_surfaces_used` counter through `ctx->hwctx` in
//!    [`dxva2_pool_alloc`]. Rust cannot store a non-owning reference to the
//!    context inside the pool (self-referential cycle), so
//!    [`dxva2_init_pool`] snapshots the shared state into
//!    [`DXVA2PoolOpaque`]: the `Arc<Mutex<Vec<Option<Surface>>>>` surface
//!    array and the `Arc<AtomicI32>` counter are shared with the
//!    `DXVA2FramesContext`, so the allocator observes the same live state C
//!    would. The C contract forbids mutating the frames context after init.
//! 5. **Mapped frames carry snapshots.** C's `dxva2_map_frame` points
//!    `dst->data[i]` into the locked surface memory (`LockedRect.pBits`) and
//!    stores the `HWMapDescriptor` in `dst->buf[0]` (released -> unmap). The
//!    crate's `AVFrame.data` is offset-based over `buf[0]`, so the mapped
//!    frame gets a *snapshot* of the locked bits as `buf[0]` and the
//!    descriptor rides in `dst->opaque` (the crate's `AVFrame.buf` has no
//!    release callback). The descriptor's `Drop` (and the explicit
//!    [`dxva2_unmap_frame`]) performs the `UnlockRect`, mirroring
//!    `ff_hwframe_unmap`. The transfer functions write *through* the live
//!    `D3DLOCKED_RECT.pBits` handle (an `Arc<Mutex<Vec<u8>>>` shared with the
//!    surface mock), so pixel uploads/downloads are observable on the
//!    surface exactly as in C. **Limit:** writes to a `dxva2_map_from`
//!    frame's planes after mapping do not reach the surface (C aliases; the
//!    port snapshots at map time).
//! 6. **`av_frame_copy_props` clobbers `opaque`.** The crate's
//!    `frame_copy_props` clones `src.opaque` over `dst.opaque`; C's
//!    `av_frame_copy_props` never touches `dst->buf[0]` (where the
//!    descriptor lives). [`dxva2_map_from`] therefore saves and restores
//!    `dst.opaque` around the call.
//! 7. **`dlopen`/`dlsym`.** Safe Rust cannot load DLLs. The backend takes a
//!    [`LibraryLoader`] through the thread-local
//!    [`dxva2_set_library_loader`] (or the explicit
//!    [`dxva2_device_create_with_loader`]); with no loader installed
//!    `dlopen` fails and `dxva2_device_create` returns
//!    `AVERROR_UNKNOWN` ("Failed to load D3D9 library"), the same code path
//!    as a machine without `d3d9.dll`. `dlsym` is modelled as the three
//!    typed lookups the backend performs ([`Symbol`]).
//! 8. **`GetDesktopWindow()`.** The HWND is opaque; the port passes the
//!    constant [`GET_DESKTOP_WINDOW`] (a non-zero sentinel). The exact value
//!    is not observable.
//! 9. **`atoi`.** C `atoi` overflow is UB; the port wraps like the MSVC CRT
//!    (`wrapping_mul` / `wrapping_add` / `wrapping_neg`). The `int` -> `UINT`
//!    adapter conversion is modulo 2^32, as in C.
//! 10. **Log context.** `av_log(ctx, ...)` is emitted as `av_log(None, ...)`:
//!     the `AVClass`-based item name / log-level offset of the
//!     hwdevice/hwframe contexts (defined in `hwcontext.c`, not ported) is
//!     not modelled. The message text, level and order are preserved.
//! 11. **Core lifecycle.** `libavutil/hwcontext.c` (PENDING upstream, marked
//!     not-feasible for the safe-Rust clean room) is not part of this file.
//!     The backend callbacks are exposed with their C names and take the
//!     context explicitly; [`dxva2_frames_ctx_adopt_pool`] is the one line of
//!     `av_hwframe_ctx_init` tail needed to adopt `pool_internal` as the
//!     public `pool`.
//! 12. **`av_image_fill_pointers` / `av_image_copy2` /
//!     `av_image_copy_uc_from`.** These `imgutils.c` helpers are not in the
//!     crate yet; the port includes literal versions ([`av_image_fill_pointers`]
//!     computes the plane offsets C would write into `data[4]`; the copy
//!     helpers operate on the live `pBits` handle, see deviation 5).
//!     `av_image_copy2` is a `static inline` wrapper around `av_image_copy`
//!     in C; `av_image_copy_uc_from`'s x86-asm path
//!     (`ff_image_copy_plane_uc_from_x86`) falls back to the plain
//!     `image_copy_plane` on non-x86-asm builds, which is the semantics
//!     ported here.
//! 13. **`av_mallocz` OOM paths.** The C metadata allocations
//!     (`DXVA2Mapping`, `DXVA2DevicePriv`, `HWMapDescriptor`, the surfaces
//!     array, the transfer format list) are modelled with the crate's
//!     `av_mallocz`/`av_calloc`/`av_malloc_array` so the process-wide
//!     `av_max_alloc` OOM injection behaves like C. The Rust struct sizes
//!     differ from the C ABI sizes; the OOM *threshold* therefore differs
//!     (documented per call site).
//!
//! # Upstream quirk preserved: `dxva2_transfer_data_to`
//!
//! The C original sets `map->format = dst->format` (the *hardware* frame's
//! format, `AV_PIX_FMT_DXVA2_VLD`) in [`dxva2_transfer_data_to`], not
//! `ctx->sw_format`. `av_pix_fmt_count_planes(AV_PIX_FMT_DXVA2_VLD)` is 0
//! (the descriptor has `nb_components == 0`), `av_image_fill_pointers`
//! rejects the HWACCEL format, and the subsequent `av_image_copy2` sees
//! NULL destination planes and copies nothing (`image_copy_plane` returns
//! early on a NULL pointer; the PAL8 `memcpy` would be UB in C and is
//! skipped here). The literal port therefore locks/unlocks the surface
//! (with `D3DLOCK_DISCARD`) but performs no pixel upload and returns 0.
//! This is dead code upstream (DXVA2 is decode-only; nothing in FFmpeg
//! uploads to DXVA2 surfaces), and the behaviour is reproduced bit-exactly.
//! The working pixel path is [`dxva2_map_from`] / [`dxva2_transfer_data_from`],
//! which map with `ctx->sw_format`.
//!
//! # Limits
//!
//! * No real D3D9/DXVA2 driver is linked: all entry points are
//!   caller-supplied (deviation 7). The oracle tests drive the code with a
//!   mock backend.
//! * `sizeof(AVDXVA2DeviceContext)` / `sizeof(DXVA2FramesContext)` in the
//!   descriptor are the Rust struct sizes, not the C ABI sizes.
//! * `D3DLOCKED_RECT.pBits` is an `Arc<Mutex<Vec<u8>>>` handle, not a raw
//!   pointer; the struct keeps the C size (16 bytes on 64-bit hosts).
//! * The `D3DDISPLAYMODE` read in [`dxva2_device_create9`] is zero-initialized
//!   when `GetAdapterDisplayMode` fails (C leaves it uninitialized on the
//!   stack).
//! * `av_frame_alloc()` is infallible in the crate; the C `ENOMEM` paths
//!   around it are unreachable.
//! * `av_frame_is_writable` on a DXVA2 frame reports the `buf[0]` Arc count;
//!   the C pool buffer (with its no-op free callback) lives in `opaque`.
//!
//! Oracle: `tests/oracle_util_hwcontext_dxva2.rs` — hex fixtures extracted
//! from the installed Windows SDK 10.0.26100.0 by an MSVC-compiled C
//! extractor (constants, struct layouts, GUID bytes, the `supported_formats`
//! table), behavioural tests against a mock D3D9/DXVA2 backend, and the real
//! FFmpeg 9.1 CLI (`-pix_fmts`, `-hwaccels`, `-hwaccel dxva2`).

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::buffer::{
    av_buffer_create, av_buffer_pool_get, av_buffer_pool_init2, AVBufferOpaque, AVBufferPool,
    AVBufferRef,
};
use crate::error::{averror, mktag, AvError, AvResult, AVERROR_UNKNOWN};
use crate::frame::{
    av_frame_alloc, av_frame_copy_props, av_frame_ref, AVBuffer, AVFrame, AVOpaque,
    AV_NUM_DATA_POINTERS,
};
use crate::imgutils::{av_image_fill_plane_sizes, av_image_get_linesize, ceil_rshift};
use crate::log::{av_log, AV_LOG_ERROR, AV_LOG_VERBOSE};
use crate::mem::{av_calloc, av_mallocz};
use crate::opt::{AVClass, AVDictionary};
use crate::pixdesc_data::av_pix_fmt_desc_get;
use crate::pixfmt::{
    av_pix_fmt_name, AV_PIX_FMT_BGRA, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_PAL8,
    AV_PIX_FMT_YUYV422,
};

// POSIX errno via AVERROR(e) = -(e) (errno.h). Kept local: error.rs only
// carries the FFERRTAG family.
/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOSYS)`.
pub const AVERROR_ENOSYS: i32 = averror(38);

// ======================================================================
// <windows.h> / <d3d9.h> / <dxva2api.h> — HRESULT
// ======================================================================

/// `typedef LONG HRESULT` (winnt.h): `i32`.
pub type HRESULT = i32;

/// `S_OK`.
pub const S_OK: HRESULT = 0;
/// `E_FAIL` (0x80004005).
pub const E_FAIL: HRESULT = -2147467259;
/// `E_POINTER` (0x80004003).
pub const E_POINTER: HRESULT = -2147467261;
/// `E_INVALIDARG` (0x80070057).
pub const E_INVALIDARG: HRESULT = -2147024809;
/// `E_OUTOFMEMORY` (0x8007000E).
pub const E_OUTOFMEMORY: HRESULT = -2147024882;

/// `FAILED(hr)` macro: `hr < 0`.
#[inline]
pub const fn failed(hr: HRESULT) -> bool {
    hr < 0
}

// ======================================================================
// <d3d9.h> / <d3d9types.h> / <dxva2api.h> — constants
// (all values extracted from the installed Windows SDK 10.0.26100.0 by
//  the MSVC-compiled oracle extractor; see the test fixtures)
// ======================================================================

/// `D3D_SDK_VERSION` (the C branch; `D3D_DEBUG_INFO` is not defined).
pub const D3D_SDK_VERSION: u32 = 32;
/// `D3DADAPTER_DEFAULT`.
pub const D3DADAPTER_DEFAULT: u32 = 0;
/// `D3DDEVTYPE_HAL`.
pub const D3DDEVTYPE_HAL: u32 = 1;
/// `D3DCREATE_SOFTWARE_VERTEXPROCESSING` (0x00000020).
pub const D3DCREATE_SOFTWARE_VERTEXPROCESSING: u32 = 0x0000_0020;
/// `D3DCREATE_MULTITHREADED` (0x00000004).
pub const D3DCREATE_MULTITHREADED: u32 = 0x0000_0004;
/// `D3DCREATE_FPU_PRESERVE` (0x00000002).
pub const D3DCREATE_FPU_PRESERVE: u32 = 0x0000_0002;
/// `FF_D3DCREATE_FLAGS` = SOFTWARE_VERTEXPROCESSING | MULTITHREADED |
/// FPU_PRESERVE = 0x00000026.
pub const FF_D3DCREATE_FLAGS: u32 = D3DCREATE_SOFTWARE_VERTEXPROCESSING
    | D3DCREATE_MULTITHREADED
    | D3DCREATE_FPU_PRESERVE;
/// `D3DSWAPEFFECT_DISCARD` (1).
pub const D3DSWAPEFFECT_DISCARD: u32 = 1;
/// `D3DPRESENTFLAG_VIDEO` (0x00000010).
pub const D3DPRESENTFLAG_VIDEO: u32 = 0x0000_0010;
/// `D3DPOOL_DEFAULT` (0).
pub const D3DPOOL_DEFAULT: u32 = 0;
/// `D3DLOCK_READONLY` (0x00000010).
pub const D3DLOCK_READONLY: u32 = 0x0000_0010;
/// `D3DLOCK_DISCARD` (0x00002000).
pub const D3DLOCK_DISCARD: u32 = 0x0000_2000;
/// `D3DFMT_P8` (41).
pub const D3DFMT_P8: u32 = 41;
/// `D3DFMT_A8R8G8B8` (21).
pub const D3DFMT_A8R8G8B8: u32 = 21;

/// `DXVA2_VideoProcessorRenderTarget` (1).
#[allow(non_upper_case_globals)] // the SDK constant name is the API
pub const DXVA2_VideoProcessorRenderTarget: u32 = 1;
/// `DXVA2_VideoDecoderRenderTarget` (0).
#[allow(non_upper_case_globals)] // the SDK constant name is the API
pub const DXVA2_VideoDecoderRenderTarget: u32 = 0;
/// `DXVA2_VideoSoftwareRenderTarget` (2).
#[allow(non_upper_case_globals)] // the SDK constant name is the API
pub const DXVA2_VideoSoftwareRenderTarget: u32 = 2;

/// `INVALID_HANDLE_VALUE` ((HANDLE)(LONG_PTR)-1).
pub const INVALID_HANDLE_VALUE: usize = usize::MAX;

/// Models `GetDesktopWindow()`: an opaque non-NULL HWND. The exact value is
/// not observable (deviation 8).
pub const GET_DESKTOP_WINDOW: usize = 0x0001_0000;

/// `AV_HWFRAME_MAP_READ` (hwcontext.h).
pub const AV_HWFRAME_MAP_READ: i32 = 1 << 0;
/// `AV_HWFRAME_MAP_WRITE` (hwcontext.h).
pub const AV_HWFRAME_MAP_WRITE: i32 = 1 << 1;
/// `AV_HWFRAME_MAP_OVERWRITE` (hwcontext.h).
pub const AV_HWFRAME_MAP_OVERWRITE: i32 = 1 << 2;
/// `AV_HWFRAME_MAP_DIRECT` (hwcontext.h).
pub const AV_HWFRAME_MAP_DIRECT: i32 = 1 << 3;

// ======================================================================
// <dxva2api.h> — GUID
// ======================================================================

/// `typedef struct _GUID` (guiddef.h): `#[repr(C)]`, identical layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct GUID {
    /// `DWORD Data1`.
    pub data1: u32,
    /// `WORD Data2`.
    pub data2: u16,
    /// `WORD Data3`.
    pub data3: u16,
    /// `BYTE Data4[8]`.
    pub data4: [u8; 8],
}

/// `DEFINE_GUID(video_decoder_service, ...)` (hwcontext_dxva2.c); the same
/// value as the SDK's `IID_IDirectXVideoDecoderService`
/// ("fc51a551-d5e7-11d9-af55-00054e43ff02").
pub const VIDEO_DECODER_SERVICE: GUID = GUID {
    data1: 0xfc51_a551,
    data2: 0xd5e7,
    data3: 0x11d9,
    data4: [0xaf, 0x55, 0x00, 0x05, 0x4e, 0x43, 0xff, 0x02],
};
/// `DEFINE_GUID(video_processor_service, ...)` (hwcontext_dxva2.c); the same
/// value as the SDK's `IID_IDirectXVideoProcessorService`
/// ("fc51a552-d5e7-11d9-af55-00054e43ff02").
pub const VIDEO_PROCESSOR_SERVICE: GUID = GUID {
    data1: 0xfc51_a552,
    data2: 0xd5e7,
    data3: 0x11d9,
    data4: [0xaf, 0x55, 0x00, 0x05, 0x4e, 0x43, 0xff, 0x02],
};

// ======================================================================
// <d3d9types.h> — structures (#[repr(C)] with the exact C field types)
// ======================================================================

/// `D3DDISPLAYMODE` (d3d9types.h): field order Width, Height, RefreshRate,
/// Format (verified against the SDK).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3DDISPLAYMODE {
    /// `UINT Width`.
    pub width: u32,
    /// `UINT Height`.
    pub height: u32,
    /// `UINT RefreshRate`.
    pub refresh_rate: u32,
    /// `D3DFORMAT Format`.
    pub format: u32,
}

/// `D3DDISPLAYMODEEX` (d3d9types.h): field order Size, Width, Height,
/// RefreshRate, Format, ScanLineOrdering (verified against the SDK).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3DDISPLAYMODEEX {
    /// `UINT Size`.
    pub size: u32,
    /// `UINT Width`.
    pub width: u32,
    /// `UINT Height`.
    pub height: u32,
    /// `UINT RefreshRate`.
    pub refresh_rate: u32,
    /// `D3DFORMAT Format`.
    pub format: u32,
    /// `D3DSCANLINEORDERING ScanLineOrdering`.
    pub scan_line_ordering: u32,
}

/// `D3DSURFACE_DESC` (d3d9types.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3DSURFACE_DESC {
    /// `D3DFORMAT Format`.
    pub format: u32,
    /// `D3DRESOURCETYPE Type`.
    pub type_: u32,
    /// `DWORD Usage`.
    pub usage: u32,
    /// `D3DPOOL Pool`.
    pub pool: u32,
    /// `D3DMULTISAMPLE_TYPE MultiSampleType`.
    pub multi_sample_type: u32,
    /// `DWORD MultiSampleQuality`.
    pub multi_sample_quality: u32,
    /// `UINT Width`.
    pub width: u32,
    /// `UINT Height`.
    pub height: u32,
}

/// `D3DLOCKED_RECT` (d3d9types.h): `INT Pitch; BYTE *pBits;`.
///
/// `pBits` is modelled as an `Arc<Mutex<Vec<u8>>>` handle shared with the
/// surface (deviation 5); the struct keeps the C size (16 bytes on 64-bit
/// hosts: i32 + 4 padding + 8-byte handle).
#[derive(Clone)]
#[repr(C)]
pub struct D3DLOCKED_RECT {
    /// `INT Pitch`.
    pub pitch: i32,
    /// `BYTE *pBits` — shared locked pixel memory.
    pub pbits: Arc<Mutex<Vec<u8>>>,
}

impl std::fmt::Debug for D3DLOCKED_RECT {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3DLOCKED_RECT")
            .field("pitch", &self.pitch)
            .field("pbits_len", &self.pbits.lock().expect("locked rect bits").len())
            .finish()
    }
}

/// `D3DPRESENT_PARAMETERS` (d3d9types.h): `#[repr(C)]` with the exact C
/// field types — identical layout to the C struct (64 bytes on 64-bit
/// hosts, verified against the SDK).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct D3DPRESENT_PARAMETERS {
    /// `UINT BackBufferWidth`.
    pub back_buffer_width: u32,
    /// `UINT BackBufferHeight`.
    pub back_buffer_height: u32,
    /// `D3DFORMAT BackBufferFormat`.
    pub back_buffer_format: u32,
    /// `UINT BackBufferCount`.
    pub back_buffer_count: u32,
    /// `D3DMULTISAMPLE_TYPE MultiSampleType`.
    pub multi_sample_type: u32,
    /// `DWORD MultiSampleQuality`.
    pub multi_sample_quality: u32,
    /// `D3DSWAPEFFECT SwapEffect`.
    pub swap_effect: u32,
    /// `HWND hDeviceWindow`.
    pub h_device_window: usize,
    /// `BOOL Windowed`.
    pub windowed: i32,
    /// `BOOL EnableAutoDepthStencil`.
    pub enable_auto_depth_stencil: i32,
    /// `D3DFORMAT AutoDepthStencilFormat`.
    pub auto_depth_stencil_format: u32,
    /// `DWORD Flags`.
    pub flags: u32,
    /// `UINT FullScreen_RefreshRateInHz`.
    pub full_screen_refresh_rate_in_hz: u32,
    /// `UINT PresentationInterval`.
    pub presentation_interval: u32,
}

impl Default for D3DPRESENT_PARAMETERS {
    /// Zero-initialized, like the C `{ 0 }` initializer.
    fn default() -> Self {
        Self {
            back_buffer_width: 0,
            back_buffer_height: 0,
            back_buffer_format: 0,
            back_buffer_count: 0,
            multi_sample_type: 0,
            multi_sample_quality: 0,
            swap_effect: 0,
            h_device_window: 0,
            windowed: 0,
            enable_auto_depth_stencil: 0,
            auto_depth_stencil_format: 0,
            flags: 0,
            full_screen_refresh_rate_in_hz: 0,
            presentation_interval: 0,
        }
    }
}

/// `static const D3DPRESENT_PARAMETERS dxva2_present_params`
/// (hwcontext_dxva2.c): the designated initializer, all other fields zero.
pub const DXVA2_PRESENT_PARAMS: D3DPRESENT_PARAMETERS = D3DPRESENT_PARAMETERS {
    back_buffer_width: 640,
    back_buffer_height: 480,
    back_buffer_format: 0,
    back_buffer_count: 0,
    multi_sample_type: 0,
    multi_sample_quality: 0,
    swap_effect: D3DSWAPEFFECT_DISCARD,
    h_device_window: 0,
    windowed: 1, // TRUE
    enable_auto_depth_stencil: 0,
    auto_depth_stencil_format: 0,
    flags: D3DPRESENTFLAG_VIDEO,
    full_screen_refresh_rate_in_hz: 0,
    presentation_interval: 0,
};

// ======================================================================
// libavutil/hwcontext.h — core type shells (provisional; hwcontext.c is
// PENDING upstream and not part of this port)
// ======================================================================

/// `enum AVHWDeviceType` (hwcontext.h), in declaration order.
///
/// `AV_HWDEVICE_TYPE_OHCODEC` is the last entry (14). There is no `_NB`
/// sentinel in this enum (unlike most FFmpeg enums).
#[allow(non_camel_case_types)] // the C names are the API
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum AVHWDeviceType {
    /// `AV_HWDEVICE_TYPE_NONE`.
    AV_HWDEVICE_TYPE_NONE = 0,
    /// `AV_HWDEVICE_TYPE_VDPAU`.
    AV_HWDEVICE_TYPE_VDPAU = 1,
    /// `AV_HWDEVICE_TYPE_CUDA`.
    AV_HWDEVICE_TYPE_CUDA = 2,
    /// `AV_HWDEVICE_TYPE_VAAPI`.
    AV_HWDEVICE_TYPE_VAAPI = 3,
    /// `AV_HWDEVICE_TYPE_DXVA2`.
    AV_HWDEVICE_TYPE_DXVA2 = 4,
    /// `AV_HWDEVICE_TYPE_QSV`.
    AV_HWDEVICE_TYPE_QSV = 5,
    /// `AV_HWDEVICE_TYPE_VIDEOTOOLBOX`.
    AV_HWDEVICE_TYPE_VIDEOTOOLBOX = 6,
    /// `AV_HWDEVICE_TYPE_D3D11VA`.
    AV_HWDEVICE_TYPE_D3D11VA = 7,
    /// `AV_HWDEVICE_TYPE_DRM`.
    AV_HWDEVICE_TYPE_DRM = 8,
    /// `AV_HWDEVICE_TYPE_OPENCL`.
    AV_HWDEVICE_TYPE_OPENCL = 9,
    /// `AV_HWDEVICE_TYPE_MEDIACODEC`.
    AV_HWDEVICE_TYPE_MEDIACODEC = 10,
    /// `AV_HWDEVICE_TYPE_VULKAN`.
    AV_HWDEVICE_TYPE_VULKAN = 11,
    /// `AV_HWDEVICE_TYPE_D3D12VA`.
    AV_HWDEVICE_TYPE_D3D12VA = 12,
    /// `AV_HWDEVICE_TYPE_AMF`.
    AV_HWDEVICE_TYPE_AMF = 13,
    /// `AV_HWDEVICE_TYPE_OHCODEC`.
    AV_HWDEVICE_TYPE_OHCODEC = 14,
}

/// `enum AVHWFrameTransferDirection` (hwcontext.h).
#[allow(non_camel_case_types)] // the C names are the API
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum AVHWFrameTransferDirection {
    /// `AV_HWFRAME_TRANSFER_DIRECTION_FROM` (hardware -> software).
    AV_HWFRAME_TRANSFER_DIRECTION_FROM = 0,
    /// `AV_HWFRAME_TRANSFER_DIRECTION_TO` (software -> hardware).
    AV_HWFRAME_TRANSFER_DIRECTION_TO = 1,
}

/// `AVHWDeviceContext` (hwcontext.h): aggregates all the hardware/vendor
/// specific "high-level" state, reference-counted with the AVBuffer mechanism
/// upstream.
///
/// `hwctx` / `user_opaque` are `Box<dyn Any + Send + Sync>` (the crate's
/// `void *` model, cf. the VDPAU backend); the dxva2 backend stores an
/// [`AVDXVA2DeviceContext`] / [`DXVA2DevicePriv`] in them.
#[derive(Debug)]
pub struct AVHWDeviceContext {
    /// `const AVClass *av_class` (set by `av_hwdevice_ctx_alloc`; `None`
    /// here, deviation 10).
    pub av_class: Option<Arc<AVClass>>,
    /// `enum AVHWDeviceType type` — set at allocation, never changed.
    pub type_: AVHWDeviceType,
    /// `void *hwctx` — the [`AVDXVA2DeviceContext`].
    pub hwctx: Option<Box<dyn Any + Send + Sync>>,
    /// `void (*free)(struct AVHWDeviceContext *ctx)` — set to
    /// [`dxva2_device_free`] by [`dxva2_device_create`].
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// `void *user_opaque` — the [`DXVA2DevicePriv`].
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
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

impl Default for AVHWDeviceContext {
    fn default() -> Self {
        Self::new(AVHWDeviceType::AV_HWDEVICE_TYPE_NONE)
    }
}

/// `AVHWFramesContext` (hwcontext.h) plus the `FFHWFramesContext` fields
/// that the C core keeps in the prefixed struct (`pool_internal`), exposed
/// here because hwcontext.c is not ported.
///
/// `device_ref` / `device_ctx` are the same shared device (C:
/// `device_ctx = &device_ref->data`); both are `Arc` clones of one
/// `AVHWDeviceContext`. `pool` / `pool_internal` are `Arc<AVBufferPool>`
/// because the crate's `AVBufferPool` is not `Clone` and C aliases one pool
/// through both fields.
#[derive(Debug)]
pub struct AVHWFramesContext {
    /// `const AVClass *av_class` (`None` here, deviation 10).
    pub av_class: Option<Arc<AVClass>>,
    /// `AVBufferRef *device_ref` (C reference to the device context).
    pub device_ref: Option<Arc<AVHWDeviceContext>>,
    /// `AVHWDeviceContext *device_ctx`.
    pub device_ctx: Option<Arc<AVHWDeviceContext>>,
    /// `void *hwctx` — the [`DXVA2FramesContext`].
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

/// `AVHWFramesConstraints` (hwcontext.h). The format lists are
/// `AV_PIX_FMT_NONE`-terminated `Vec<i32>`s (C: heap arrays owned by the
/// caller, released with `av_hwframe_constraints_free`).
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

// ----------------------------------------------------------------------
// HWContextType callback signatures (hwcontext_internal.h)
// ----------------------------------------------------------------------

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
pub type TransferBufferAllocFn = fn(Option<&mut (dyn Any + Send + Sync)>, usize) -> Option<AVBufferRef>;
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

/// `HWContextType` (hwcontext_internal.h): the backend descriptor.
///
/// `PartialEq` is intentionally not derived: comparing `fn` pointers with
/// `==` is meaningless in Rust (use `std::ptr::fn_addr_eq`).
#[derive(Debug, Clone, Copy)]
pub struct HWContextType {
    /// C `enum AVHWDeviceType type`.
    pub type_: AVHWDeviceType,
    /// C `const char *name`.
    pub name: &'static str,
    /// C `const enum AVPixelFormat *pix_fmts` — NULL-terminated array. The
    /// slice includes the `AV_PIX_FMT_NONE` terminator, like C.
    pub pix_fmts: &'static [i32],
    /// C `size_t device_hwctx_size`.
    pub device_hwctx_size: usize,
    /// C `size_t device_hwconfig_size`.
    pub device_hwconfig_size: usize,
    /// C `size_t frames_hwctx_size`.
    pub frames_hwctx_size: usize,
    /// C `int (*device_create)(...)`.
    pub device_create: Option<DeviceCreateFn>,
    /// C `int (*device_derive)(...)`.
    pub device_derive: Option<DeviceDeriveFn>,
    /// C `int (*device_init)(...)`.
    pub device_init: Option<DeviceInitFn>,
    /// C `void (*device_uninit)(...)`.
    pub device_uninit: Option<DeviceUninitFn>,
    /// C `int (*frames_get_constraints)(...)`.
    pub frames_get_constraints: Option<FramesGetConstraintsFn>,
    /// C `int (*frames_init)(...)`.
    pub frames_init: Option<FramesInitFn>,
    /// C `void (*frames_uninit)(...)`.
    pub frames_uninit: Option<FramesUninitFn>,
    /// C `int (*frames_get_buffer)(...)`.
    pub frames_get_buffer: Option<FramesGetBufferFn>,
    /// C `AVBufferRef *(*transfer_buffer_alloc)(...)`.
    pub transfer_buffer_alloc: Option<TransferBufferAllocFn>,
    /// C `int (*transfer_get_formats)(...)`.
    pub transfer_get_formats: Option<TransferGetFormatsFn>,
    /// C `int (*transfer_data_to)(...)`.
    pub transfer_data_to: Option<TransferDataToFn>,
    /// C `int (*transfer_data_from)(...)`.
    pub transfer_data_from: Option<TransferDataFromFn>,
    /// C `int (*map_to)(...)`.
    pub map_to: Option<MapToFn>,
    /// C `int (*map_from)(...)`.
    pub map_from: Option<MapFromFn>,
    /// C `int (*frames_derive_to)(...)`.
    pub frames_derive_to: Option<FramesDeriveToFn>,
    /// C `int (*frames_derive_from)(...)`.
    pub frames_derive_from: Option<FramesDeriveFromFn>,
}

// ======================================================================
// libavutil/hwcontext_dxva2.h — public contexts
// ======================================================================

/// `AVDXVA2DeviceContext` (hwcontext_dxva2.h): the public, user-filled
/// device context. `AVHWDeviceContext.hwctx` points at one of these.
pub struct AVDXVA2DeviceContext {
    /// `IDirect3DDeviceManager9 *devmgr`.
    pub devmgr: Option<Arc<dyn IDirect3DDeviceManager9>>,
}

impl std::fmt::Debug for AVDXVA2DeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVDXVA2DeviceContext")
            .field("devmgr", &self.devmgr.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for AVDXVA2DeviceContext {
    /// Zero-initialized, like `av_mallocz(sizeof(AVDXVA2DeviceContext))`.
    fn default() -> Self {
        Self { devmgr: None }
    }
}

/// `AVDXVA2FramesContext` (hwcontext_dxva2.h): the public part of the
/// frames context (first member of [`DXVA2FramesContext`], like C).
pub struct AVDXVA2FramesContext {
    /// `DWORD surface_type` (caller-set).
    pub surface_type: u32,
    /// `IDirect3DSurface9 **surfaces` — the surface pool. When an external
    /// pool is not provided, libavutil manages (allocates/fills/frees) this
    /// array; it aliases [`DXVA2FramesContext::surfaces_internal`].
    pub surfaces: Option<SurfaceArray>,
    /// `int nb_surfaces`.
    pub nb_surfaces: i32,
    /// `IDirectXVideoDecoder *decoder_to_release` — released just before the
    /// internal surface pool is freed.
    pub decoder_to_release: Option<Arc<dyn IDirectXVideoDecoder>>,
}

impl std::fmt::Debug for AVDXVA2FramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVDXVA2FramesContext")
            .field("surface_type", &self.surface_type)
            .field("nb_surfaces", &self.nb_surfaces)
            .field("surfaces", &self.surfaces.is_some())
            .field("decoder_to_release", &self.decoder_to_release.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for AVDXVA2FramesContext {
    fn default() -> Self {
        Self {
            surface_type: 0,
            surfaces: None,
            nb_surfaces: 0,
            decoder_to_release: None,
        }
    }
}

// ======================================================================
// libavutil/hwcontext_dxva2.c — private types (exposed for the oracle tests)
// ======================================================================

/// A surface handle: the `usize` registry key (deviation 2) plus the COM
/// object. The key is what C would store as the `IDirect3DSurface9*`
/// pointer value.
#[derive(Clone)]
pub struct Surface {
    /// The registry key (encoded into the pool buffer content and mirrored
    /// in `AVFrame.data_offset[3]`).
    pub handle: usize,
    /// The COM object (strong reference; the registry holds a `Weak`).
    pub object: Arc<dyn IDirect3DSurface9>,
}

impl std::fmt::Debug for Surface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Surface")
            .field("handle", &self.handle)
            .finish_non_exhaustive()
    }
}

/// `IDirect3DSurface9 **` (the calloc'd surface array): shared between the
/// public `AVDXVA2FramesContext.surfaces`, the internal
/// `DXVA2FramesContext.surfaces_internal` and the pool opaque.
pub type SurfaceArray = Arc<Mutex<Vec<Option<Surface>>>>;

/// `typedef struct DXVA2FramesContext` (hwcontext_dxva2.c).
pub struct DXVA2FramesContext {
    /// `AVDXVA2FramesContext p` (public part, first member in C).
    pub p: AVDXVA2FramesContext,
    /// `IDirect3DSurface9 **surfaces_internal` (calloc'd array; the same
    /// `Arc` as `p.surfaces` when internally managed).
    pub surfaces_internal: Option<SurfaceArray>,
    /// `int nb_surfaces_used` — shared with the pool opaque so the allocator
    /// can increment it (deviation 4).
    pub nb_surfaces_used: Arc<AtomicI32>,
    /// `HANDLE device_handle`.
    pub device_handle: usize,
    /// `IDirectXVideoAccelerationService *service`.
    pub service: Option<Arc<dyn IDirectXVideoAccelerationService>>,
    /// `D3DFORMAT format`.
    pub format: u32,
}

impl std::fmt::Debug for DXVA2FramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DXVA2FramesContext")
            .field("p", &self.p)
            .field("surfaces_internal", &self.surfaces_internal.is_some())
            .field("nb_surfaces_used", &self.nb_surfaces_used.load(Ordering::SeqCst))
            .field("device_handle", &self.device_handle)
            .field("service", &self.service.is_some())
            .field("format", &self.format)
            .finish_non_exhaustive()
    }
}

impl Default for DXVA2FramesContext {
    fn default() -> Self {
        Self::new()
    }
}

impl DXVA2FramesContext {
    /// `av_mallocz(sizeof(DXVA2FramesContext))` with the public part zeroed.
    #[must_use]
    pub fn new() -> Self {
        Self {
            p: AVDXVA2FramesContext {
                surface_type: 0,
                surfaces: None,
                nb_surfaces: 0,
                decoder_to_release: None,
            },
            surfaces_internal: None,
            nb_surfaces_used: Arc::new(AtomicI32::new(0)),
            device_handle: 0,
            service: None,
            format: 0,
        }
    }
}

/// `typedef struct DXVA2DevicePriv` (hwcontext_dxva2.c).
pub struct DXVA2DevicePriv {
    /// `HMODULE d3dlib` (d3d9.dll).
    pub d3dlib: Option<Arc<dyn Library>>,
    /// `HMODULE dxva2lib` (dxva2.dll).
    pub dxva2lib: Option<Arc<dyn Library>>,
    /// `HANDLE device_handle`.
    pub device_handle: usize,
    /// `IDirect3D9 *d3d9`.
    pub d3d9: Option<Arc<dyn IDirect3D9>>,
    /// `IDirect3DDevice9 *d3d9device`.
    pub d3d9device: Option<Arc<dyn IDirect3DDevice9>>,
}

impl std::fmt::Debug for DXVA2DevicePriv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DXVA2DevicePriv")
            .field("d3dlib", &self.d3dlib.is_some())
            .field("dxva2lib", &self.dxva2lib.is_some())
            .field("device_handle", &self.device_handle)
            .field("d3d9", &self.d3d9.is_some())
            .field("d3d9device", &self.d3d9device.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for DXVA2DevicePriv {
    fn default() -> Self {
        Self {
            d3dlib: None,
            dxva2lib: None,
            device_handle: 0,
            d3d9: None,
            d3d9device: None,
        }
    }
}

/// Pool allocator state shared with the pool opaque (deviation 4): the
/// fields [`dxva2_pool_alloc`] reads from the C `AVHWFramesContext *`
/// opaque through `ctx->hwctx`.
#[derive(Debug)]
pub struct DXVA2PoolOpaque {
    /// `frames_hwctx->nb_surfaces`.
    pub nb_surfaces: i32,
    /// `s->surfaces_internal` (shared live array).
    pub surfaces_internal: SurfaceArray,
    /// `s->nb_surfaces_used` (shared live counter).
    pub nb_surfaces_used: Arc<AtomicI32>,
}

/// `typedef struct DXVA2Mapping { uint32_t palette_dummy[256]; }`
/// (hwcontext_dxva2.c) — the `ff_hwframe_map_create` private data.
///
/// The two extra fields model the C pointers Rust frames cannot alias
/// (deviation 5): `pbits` is the locked surface memory (`map->data` in C)
/// and `surface` is the locked surface (C re-derives it from
/// `hwmap->source->data[3]` at unmap time).
pub struct DXVA2Mapping {
    /// `uint32_t palette_dummy[256]` — the PAL8 palette plane target
    /// (`dst->data[1]`).
    pub palette_dummy: [u32; 256],
    /// The locked surface bits (`D3DLOCKED_RECT.pBits`).
    pub pbits: Option<Arc<Mutex<Vec<u8>>>>,
    /// The locked surface.
    pub surface: Option<Arc<dyn IDirect3DSurface9>>,
}

impl std::fmt::Debug for DXVA2Mapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DXVA2Mapping")
            .field("palette_dummy", &"[u32; 256]")
            .field("pbits", &self.pbits.is_some())
            .field("surface", &self.surface.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for DXVA2Mapping {
    /// `av_mallocz(sizeof(DXVA2Mapping))`: the palette is zeroed, the
    /// pointer fields NULL.
    fn default() -> Self {
        Self {
            palette_dummy: [0; 256],
            pbits: None,
            surface: None,
        }
    }
}

/// `HWMapDescriptor` (hwcontext_internal.h): the mapping descriptor C
/// stores in `dst->buf[0]->data` with a release callback. The Rust port
/// stores it in `AVFrame.opaque` (deviation 5); its `Drop` runs the unmap
/// callback when the last frame reference releases it, mirroring
/// `ff_hwframe_unmap`.
pub struct HWMapDescriptor {
    /// `AVFrame *source` — a full reference to the mapped source
    /// (`av_frame_alloc` + `av_frame_ref(src)`).
    pub source: AVFrame,
    /// `AVBufferRef *hw_frames_ctx` — C keeps the frames context alive
    /// through this reference. The Rust port's lifetime contract replaces
    /// it (the frames context must outlive mapped frames, as in C); always
    /// `None` from the dxva2 backend.
    pub hw_frames_ctx: Option<Arc<AVHWFramesContext>>,
    /// `void *priv` — the [`DXVA2Mapping`].
    pub priv_: Option<Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for HWMapDescriptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HWMapDescriptor")
            .field("source_format", &self.source.format)
            .field("hw_frames_ctx", &self.hw_frames_ctx.is_some())
            .field("priv", &self.priv_.is_some())
            .finish_non_exhaustive()
    }
}

impl Drop for HWMapDescriptor {
    /// `ff_hwframe_unmap()` (hwcontext.c): when the last reference to the
    /// mapped frame releases the descriptor, invoke the unmap callback
    /// (`dxva2_unmap_frame`), then free the source reference and the
    /// descriptor. The `source` / `hw_frames_ctx` / `priv_` fields drop
    /// automatically after this returns.
    fn drop(&mut self) {
        // C: if (hwmap->unmap) hwmap->unmap(ctx, hwmap); — the dxva2 unmap
        // callback ignores ctx. Taking priv_ makes this idempotent with an
        // explicit dxva2_unmap_frame() call.
        if let Some(priv_) = self.priv_.take() {
            if let Some(map) = priv_.downcast_ref::<DXVA2Mapping>() {
                if let Some(surface) = &map.surface {
                    // IDirect3DSurface9_UnlockRect(surface); (return ignored)
                    let _ = surface.unlock_rect();
                }
            }
        }
    }
}

// ======================================================================
// <d3d9.h> / <dxva2api.h> — COM interface subsets (traits)
// ======================================================================
//
// Every trait carries `Send + Sync` supertraits: objects are `Arc<dyn Trait>`
// and the pool opaque is `Box<dyn Any + Send + Sync>` (deviation 1). Method
// signatures mirror the C vtable calls the backend makes (out-parameters are
// `&mut`, interface double-pointers are `&mut Option<Arc<dyn …>>`).

/// `IDirect3D9` (d3d9.h) — the subset the backend uses.
pub trait IDirect3D9: Send + Sync {
    /// `HRESULT IDirect3D9_GetAdapterDisplayMode(IDirect3D9 *, UINT, D3DDISPLAYMODE *)`.
    fn get_adapter_display_mode(&self, adapter: u32, mode: &mut D3DDISPLAYMODE) -> HRESULT;
    /// `HRESULT IDirect3D9_CreateDevice(IDirect3D9 *, UINT Adapter, D3DDEVTYPE, HWND, DWORD BehaviorFlags, D3DPRESENT_PARAMETERS *, IDirect3DDevice9 **)`.
    fn create_device(
        &self,
        adapter: u32,
        device_type: u32,
        focus_window: usize,
        behavior_flags: u32,
        present_params: &D3DPRESENT_PARAMETERS,
        device: &mut Option<Arc<dyn IDirect3DDevice9>>,
    ) -> HRESULT;
    /// `ULONG IDirect3D9_Release(IDirect3D9 *)`.
    fn release(&self) -> u32;
}

/// `IDirect3D9Ex` (d3d9.h): inherits `IDirect3D9` (the backend stores the
/// ex object through its base view, C `(IDirect3D9 *)d3d9ex`).
pub trait IDirect3D9Ex: IDirect3D9 {
    /// `HRESULT IDirect3D9Ex_GetAdapterDisplayModeEx(IDirect3D9Ex *, UINT, D3DDISPLAYMODEEX *, void *)`.
    fn get_adapter_display_mode_ex(&self, adapter: u32, mode: &mut D3DDISPLAYMODEEX) -> HRESULT;
    /// `HRESULT IDirect3D9Ex_CreateDeviceEx(IDirect3D9Ex *, UINT, D3DDEVTYPE, HWND, DWORD, D3DPRESENT_PARAMETERS *, void *, IDirect3DDevice9Ex **)`.
    ///
    /// The C call passes NULL for `pSharedHandles`; the parameter is omitted.
    fn create_device_ex(
        &self,
        adapter: u32,
        device_type: u32,
        focus_window: usize,
        behavior_flags: u32,
        present_params: &D3DPRESENT_PARAMETERS,
        exdev: &mut Option<Arc<dyn IDirect3DDevice9Ex>>,
    ) -> HRESULT;
}

/// `IDirect3DDevice9` (d3d9.h) — only `Release` is used by the backend.
pub trait IDirect3DDevice9: Send + Sync {
    /// `ULONG IDirect3DDevice9_Release(IDirect3DDevice9 *)`.
    fn release(&self) -> u32;
}

/// `IDirect3DDevice9Ex` (d3d9.h): inherits `IDirect3DDevice9` (the backend
/// stores the ex device through its base view, C `(IDirect3DDevice9 *)exdev`).
pub trait IDirect3DDevice9Ex: IDirect3DDevice9 {}

/// `IDirect3DDeviceManager9` (dxva2api.h).
pub trait IDirect3DDeviceManager9: Send + Sync {
    /// `HRESULT IDirect3DDeviceManager9_ResetDevice(IDirect3DDeviceManager9 *, IDirect3DDevice9 *, UINT)`.
    fn reset_device(&self, device: &Arc<dyn IDirect3DDevice9>, reset_token: u32) -> HRESULT;
    /// `HRESULT IDirect3DDeviceManager9_OpenDeviceHandle(IDirect3DDeviceManager9 *, HANDLE *)`.
    fn open_device_handle(&self, handle: &mut usize) -> HRESULT;
    /// `HRESULT IDirect3DDeviceManager9_CloseDeviceHandle(IDirect3DDeviceManager9 *, HANDLE)`.
    fn close_device_handle(&self, handle: usize) -> HRESULT;
    /// `HRESULT IDirect3DDeviceManager9_GetVideoService(IDirect3DDeviceManager9 *, HANDLE, REFGUID, void **)`.
    fn get_video_service(
        &self,
        handle: usize,
        riid: &GUID,
        service: &mut Option<Arc<dyn IDirectXVideoAccelerationService>>,
    ) -> HRESULT;
    /// `ULONG IDirect3DDeviceManager9_Release(IDirect3DDeviceManager9 *)`.
    fn release(&self) -> u32;
}

/// `IDirectXVideoAccelerationService` (dxva2api.h).
pub trait IDirectXVideoAccelerationService: Send + Sync {
    /// `HRESULT IDirectXVideoAccelerationService_CreateSurface(IDirectXVideoAccelerationService *, UINT Width, UINT Height, UINT NumSurfaces, D3DFORMAT, D3DPOOL, DWORD Usage, DXVA2_VideoRenderTarget, IDirect3DSurface9 **, HANDLE *)`.
    ///
    /// The C call passes NULL for `ppSharedHandles`; the parameter is
    /// omitted. `surfaces` is the calloc'd output array (C fills
    /// `initial_pool_size` entries).
    fn create_surface(
        &self,
        width: u32,
        height: u32,
        num_surfaces: u32,
        format: u32,
        pool: u32,
        usage: u32,
        surface_type: u32,
        surfaces: &mut [Option<Surface>],
    ) -> HRESULT;
    /// `ULONG IDirectXVideoAccelerationService_Release(IDirectXVideoAccelerationService *)`.
    fn release(&self) -> u32;
}

/// `IDirect3DSurface9` (d3d9.h).
pub trait IDirect3DSurface9: Send + Sync {
    /// `HRESULT IDirect3DSurface9_GetDesc(IDirect3DSurface9 *, D3DSURFACE_DESC *)`.
    fn get_desc(&self, desc: &mut D3DSURFACE_DESC) -> HRESULT;
    /// `HRESULT IDirect3DSurface9_LockRect(IDirect3DSurface9 *, D3DLOCKED_RECT *, const D3DRECT *, DWORD)`.
    ///
    /// The C call passes NULL for `pRect`; the parameter is omitted.
    fn lock_rect(&self, locked: &mut D3DLOCKED_RECT, flags: u32) -> HRESULT;
    /// `HRESULT IDirect3DSurface9_UnlockRect(IDirect3DSurface9 *)`.
    fn unlock_rect(&self) -> HRESULT;
    /// `ULONG IDirect3DSurface9_Release(IDirect3DSurface9 *)`.
    fn release(&self) -> u32;
}

/// `IDirectXVideoDecoder` (dxva2api.h) — only `Release` is used by the
/// backend (`decoder_to_release`).
pub trait IDirectXVideoDecoder: Send + Sync {
    /// `ULONG IDirectXVideoDecoder_Release(IDirectXVideoDecoder *)`.
    fn release(&self) -> u32;
}

// ----------------------------------------------------------------------
// COM base-interface adapters for the Ex objects (C casts)
// ----------------------------------------------------------------------

/// C `(IDirect3D9 *)d3d9ex`: the ex object viewed through its base
/// interface. Delegates every method (the backend only ever calls
/// `Release` through the base view, but the full delegation keeps the cast
/// honest).
struct D3D9ExAsD3D9(Arc<dyn IDirect3D9Ex>);

impl IDirect3D9 for D3D9ExAsD3D9 {
    fn get_adapter_display_mode(&self, adapter: u32, mode: &mut D3DDISPLAYMODE) -> HRESULT {
        self.0.get_adapter_display_mode(adapter, mode)
    }
    fn create_device(
        &self,
        adapter: u32,
        device_type: u32,
        focus_window: usize,
        behavior_flags: u32,
        present_params: &D3DPRESENT_PARAMETERS,
        device: &mut Option<Arc<dyn IDirect3DDevice9>>,
    ) -> HRESULT {
        self.0
            .create_device(adapter, device_type, focus_window, behavior_flags, present_params, device)
    }
    fn release(&self) -> u32 {
        self.0.release()
    }
}

/// C `(IDirect3DDevice9 *)exdev`.
struct D3DDevice9ExAsD3D9(Arc<dyn IDirect3DDevice9Ex>);

impl IDirect3DDevice9 for D3DDevice9ExAsD3D9 {
    fn release(&self) -> u32 {
        self.0.release()
    }
}

// ======================================================================
// compat/w32dlfcn.h — dlopen / dlsym / dlclose model (deviation 7)
// ======================================================================

/// `typedef IDirect3D9* WINAPI pDirect3DCreate9(UINT)`.
pub type PDirect3DCreate9 = fn(u32) -> Option<Arc<dyn IDirect3D9>>;
/// `typedef HRESULT WINAPI pDirect3DCreate9Ex(UINT, IDirect3D9Ex **)`.
pub type PDirect3DCreate9Ex = fn(u32, &mut Option<Arc<dyn IDirect3D9Ex>>) -> HRESULT;
/// `typedef HRESULT WINAPI pCreateDeviceManager9(UINT *, IDirect3DDeviceManager9 **)`.
pub type PCreateDeviceManager9 = fn(&mut u32, &mut Option<Arc<dyn IDirect3DDeviceManager9>>) -> HRESULT;

/// A resolved `dlsym` symbol: the three entry points the backend looks up,
/// typed (C retrieves `void *` and casts; a wrong-typed pointer would be UB
/// in C and is treated as a missing symbol here).
#[derive(Debug, Clone, Copy)]
pub enum Symbol {
    /// `dlsym(d3dlib, "Direct3DCreate9")`.
    Direct3DCreate9(PDirect3DCreate9),
    /// `dlsym(d3dlib, "Direct3DCreate9Ex")`.
    Direct3DCreate9Ex(PDirect3DCreate9Ex),
    /// `dlsym(dxva2lib, "DXVA2CreateDirect3DDeviceManager9")`.
    CreateDeviceManager9(PCreateDeviceManager9),
}

/// `HMODULE` (compat/w32dlfcn.h `void *`): a loaded library.
pub trait Library: Send + Sync {
    /// `dlsym(handle, name)`: look up a symbol by name (`None` = C NULL).
    fn dlsym(&self, name: &str) -> Option<Symbol>;
    /// `dlclose(handle)`.
    fn dlclose(&self);
}

/// `dlopen(name, 0)` (compat/w32dlfcn.h). Injectable for the oracle tests;
/// with no loader installed every `dlopen` fails, so `dxva2_device_create`
/// returns `AVERROR_UNKNOWN` exactly like a machine without `d3d9.dll`.
pub trait LibraryLoader: Send + Sync {
    /// `dlopen(name, 0)` (`None` = C NULL).
    fn dlopen(&self, name: &str) -> Option<Arc<dyn Library>>;
}

thread_local! {
    /// The process-wide `dlopen` backend (deviation 7). Tests install a mock
    /// loader with [`dxva2_set_library_loader`].
    static LIBRARY_LOADER: std::cell::RefCell<Option<Arc<dyn LibraryLoader>>> =
        const { std::cell::RefCell::new(None) };
}

/// Install the `dlopen` backend used by [`dxva2_device_create`]
/// (thread-local; `None` restores the always-failing default).
pub fn dxva2_set_library_loader(loader: Option<Arc<dyn LibraryLoader>>) {
    LIBRARY_LOADER.with(|l| *l.borrow_mut() = loader);
}

// ======================================================================
// Native-endian AVPixelFormat aliases (pixfmt.h AV_PIX_FMT_NE) resolved on
// this little-endian host. The crate's pixfmt module exports the ...LE
// constants; the native aliases used by the C source are defined here with
// their exact upstream values (cross-checked against av_pix_fmt_name by the
// oracle test):
//
// | constant            | value | upstream alias     |
// |---------------------|-------|--------------------|
// | AV_PIX_FMT_DXVA2_VLD| 51    | —                  |
// | AV_PIX_FMT_P010     | 158   | AV_PIX_FMT_P010LE  |
// | AV_PIX_FMT_VUYX     | 208   | —                  |
// | AV_PIX_FMT_Y210     | 192   | AV_PIX_FMT_Y210LE  |
// | AV_PIX_FMT_XV30     | 214   | AV_PIX_FMT_XV30LE  |
// | AV_PIX_FMT_P012     | 209   | AV_PIX_FMT_P012LE  |
// | AV_PIX_FMT_Y212     | 212   | AV_PIX_FMT_Y212LE  |
// | AV_PIX_FMT_Y216     | 240   | AV_PIX_FMT_Y216LE  |
// | AV_PIX_FMT_XV36     | 216   | AV_PIX_FMT_XV36LE  |
// | AV_PIX_FMT_XV48     | 242   | AV_PIX_FMT_XV48LE  |
// ======================================================================

/// `AV_PIX_FMT_DXVA2_VLD` (51): HW decoding through DXVA2,
/// `Picture.data[3]` contains a LPDIRECT3DSURFACE9 pointer.
pub const AV_PIX_FMT_DXVA2_VLD: i32 = 51;
/// `AV_PIX_FMT_P010` = `AV_PIX_FMT_P010LE` (158).
pub const AV_PIX_FMT_P010: i32 = 158;
/// `AV_PIX_FMT_VUYX` (208): packed VUYX 4:4:4:4, 32bpp.
pub const AV_PIX_FMT_VUYX: i32 = 208;
/// `AV_PIX_FMT_Y210` = `AV_PIX_FMT_Y210LE` (192).
pub const AV_PIX_FMT_Y210: i32 = 192;
/// `AV_PIX_FMT_XV30` = `AV_PIX_FMT_XV30LE` (214).
pub const AV_PIX_FMT_XV30: i32 = 214;
/// `AV_PIX_FMT_P012` = `AV_PIX_FMT_P012LE` (209).
pub const AV_PIX_FMT_P012: i32 = 209;
/// `AV_PIX_FMT_Y212` = `AV_PIX_FMT_Y212LE` (212).
pub const AV_PIX_FMT_Y212: i32 = 212;
/// `AV_PIX_FMT_Y216` = `AV_PIX_FMT_Y216LE` (240).
pub const AV_PIX_FMT_Y216: i32 = 240;
/// `AV_PIX_FMT_XV36` = `AV_PIX_FMT_XV36LE` (216).
pub const AV_PIX_FMT_XV36: i32 = 216;
/// `AV_PIX_FMT_XV48` = `AV_PIX_FMT_XV48LE` (242).
pub const AV_PIX_FMT_XV48: i32 = 242;

/// The anonymous `struct { D3DFORMAT d3d_format; enum AVPixelFormat pix_fmt; }`
/// element type of `supported_formats[]`.
#[derive(Debug, Clone, Copy)]
pub struct Dxva2FormatMap {
    /// `D3DFORMAT d3d_format`.
    pub d3d_format: u32,
    /// `enum AVPixelFormat pix_fmt`.
    pub pix_fmt: i32,
}

/// `static const struct { D3DFORMAT d3d_format; enum AVPixelFormat pix_fmt; } supported_formats[]`
/// (hwcontext_dxva2.c). The two 12-bit entries deliberately reuse the 16-bit
/// D3DFORMATs (Y216/Y416) — "There is no 12bit pixel format defined in
/// D3DFMT*, use 16bit to compatible with 12 bit AV_PIX_FMT* formats."
pub const SUPPORTED_FORMATS: &[Dxva2FormatMap] = &[
    Dxva2FormatMap { d3d_format: mktag(b'N', b'V', b'1', b'2') as u32, pix_fmt: AV_PIX_FMT_NV12 },
    Dxva2FormatMap { d3d_format: mktag(b'P', b'0', b'1', b'0') as u32, pix_fmt: AV_PIX_FMT_P010 },
    Dxva2FormatMap { d3d_format: mktag(b'A', b'Y', b'U', b'V') as u32, pix_fmt: AV_PIX_FMT_VUYX },
    Dxva2FormatMap { d3d_format: mktag(b'Y', b'U', b'Y', b'2') as u32, pix_fmt: AV_PIX_FMT_YUYV422 },
    Dxva2FormatMap { d3d_format: mktag(b'Y', b'2', b'1', b'0') as u32, pix_fmt: AV_PIX_FMT_Y210 },
    Dxva2FormatMap { d3d_format: mktag(b'Y', b'4', b'1', b'0') as u32, pix_fmt: AV_PIX_FMT_XV30 },
    Dxva2FormatMap { d3d_format: mktag(b'P', b'0', b'1', b'6') as u32, pix_fmt: AV_PIX_FMT_P012 },
    Dxva2FormatMap { d3d_format: mktag(b'Y', b'2', b'1', b'6') as u32, pix_fmt: AV_PIX_FMT_Y216 },
    Dxva2FormatMap { d3d_format: mktag(b'Y', b'4', b'1', b'6') as u32, pix_fmt: AV_PIX_FMT_XV48 },
    Dxva2FormatMap { d3d_format: mktag(b'Y', b'2', b'1', b'6') as u32, pix_fmt: AV_PIX_FMT_Y212 },
    Dxva2FormatMap { d3d_format: mktag(b'Y', b'4', b'1', b'6') as u32, pix_fmt: AV_PIX_FMT_XV36 },
    Dxva2FormatMap { d3d_format: D3DFMT_P8, pix_fmt: AV_PIX_FMT_PAL8 },
    Dxva2FormatMap { d3d_format: D3DFMT_A8R8G8B8, pix_fmt: AV_PIX_FMT_BGRA },
];

// ======================================================================
// Surface handle registry (deviation 2)
// ======================================================================

static SURFACE_REGISTRY: OnceLock<Mutex<HashMap<usize, std::sync::Weak<dyn IDirect3DSurface9>>>> =
    OnceLock::new();
static NEXT_SURFACE_HANDLE: AtomicUsize = AtomicUsize::new(1);

fn surface_registry() -> &'static Mutex<HashMap<usize, std::sync::Weak<dyn IDirect3DSurface9>>> {
    SURFACE_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Register a surface object and return its handle (C: the object address).
/// The registry stores a `Weak`; the strong references live in
/// `DXVA2FramesContext.surfaces_internal` (C owns the surfaces through the
/// frames context).
#[must_use]
pub fn register_surface(object: Arc<dyn IDirect3DSurface9>) -> Surface {
    let handle = NEXT_SURFACE_HANDLE.fetch_add(1, Ordering::SeqCst);
    surface_registry()
        .lock()
        .expect("surface registry")
        .insert(handle, Arc::downgrade(&object));
    Surface { handle, object }
}

/// Look up a surface by handle (C: the `IDirect3DSurface9*` pointer value
/// read back from `frame->data[3]`). `None` when the surface has been
/// released (C: dangling pointer).
#[must_use]
pub fn lookup_surface(handle: usize) -> Option<Arc<dyn IDirect3DSurface9>> {
    let weak = surface_registry()
        .lock()
        .expect("surface registry")
        .get(&handle)?
        .clone();
    weak.upgrade()
}

/// Encode a surface handle as the pool-buffer content (C: the pointer value
/// is the buffer data; `usize::to_le_bytes` is the native-endian byte image
/// of the pointer on a little-endian host).
#[must_use]
pub fn surface_handle_bytes(handle: usize) -> Vec<u8> {
    handle.to_le_bytes().to_vec()
}

/// Decode a surface handle from pool-buffer content (C: `(IDirect3DSurface9*)frame->data[3]`).
#[must_use]
pub fn decode_surface_handle(data: &[u8]) -> Option<usize> {
    let bytes = data.get(..core::mem::size_of::<usize>())?;
    Some(usize::from_le_bytes(bytes.try_into().ok()?))
}

/// Read the surface handle of a DXVA2 frame (C: `(IDirect3DSurface9*)src->data[3]`).
///
/// Returns `None` when the frame has no `buf[0]` (C would read a garbage
/// pointer).
#[must_use]
pub fn dxva2_frame_surface(frame: &AVFrame) -> Option<usize> {
    if frame.buf[0].is_none() {
        return None;
    }
    Some(frame.data_offset[3])
}

// ======================================================================
// Small helpers
// ======================================================================

/// Downcast helpers for the `void *hwctx` / `user_opaque` fields (C casts
/// without checking; a mismatch is UB there and a panic here).
fn device_priv(ctx: &AVHWDeviceContext) -> &AVDXVA2DeviceContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_ref::<AVDXVA2DeviceContext>()
        .expect("hwctx must be an AVDXVA2DeviceContext")
}

fn device_priv_mut(ctx: &mut AVHWDeviceContext) -> &mut AVDXVA2DeviceContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_mut::<AVDXVA2DeviceContext>()
        .expect("hwctx must be an AVDXVA2DeviceContext")
}

fn device_priv_raw(ctx: &mut AVHWDeviceContext) -> &mut DXVA2DevicePriv {
    ctx.user_opaque
        .as_mut()
        .expect("AVHWDeviceContext.user_opaque must be set")
        .downcast_mut::<DXVA2DevicePriv>()
        .expect("user_opaque must be a DXVA2DevicePriv")
}

fn frames_priv(ctx: &AVHWFramesContext) -> &DXVA2FramesContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_ref::<DXVA2FramesContext>()
        .expect("hwctx must be a DXVA2FramesContext")
}

fn frames_priv_mut(ctx: &mut AVHWFramesContext) -> &mut DXVA2FramesContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_mut::<DXVA2FramesContext>()
        .expect("hwctx must be a DXVA2FramesContext")
}

/// `av_get_pix_fmt_name()` returning NULL for unknown formats; C's
/// `printf("%s", NULL)` prints `(null)` (glibc and MSVC), reproduced here.
fn pix_fmt_name_or_null(fmt: i32) -> &'static str {
    av_pix_fmt_name(fmt).unwrap_or("(null)")
}

/// C `atoi()` (stdlib.h): skip leading whitespace, optional sign, digits
/// until the first non-digit; no digits -> 0. Overflow is UB in C; the port
/// wraps like the MSVC CRT (deviation 9).
fn atoi(s: &str) -> i32 {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] as char).is_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut val: i32 = 0;
    let mut any = false;
    while i < b.len() && b[i].is_ascii_digit() {
        any = true;
        val = val
            .wrapping_mul(10)
            .wrapping_add(i32::from(b[i] - b'0'));
        i += 1;
    }
    if !any {
        return 0;
    }
    if neg {
        val.wrapping_neg()
    } else {
        val
    }
}

/// `av_malloc_array(nmemb, sizeof(enum AVPixelFormat))` for a typed
/// `Vec<i32>`: the `av_size_mult` overflow check, the process-wide
/// `av_max_alloc` gate and OOM -> `None` are reproduced exactly (the crate
/// `av_malloc` zeroes; every caller overwrites all elements).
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

/// `av_image_fill_pointers()` (imgutils.c) for the crate's offset-based
/// `AVFrame.data` model: computes the plane offsets C would write into
/// `data[4]` (`data[i] - ptr`) and returns them together with the total size
/// in bytes (the C return value). The caller installs the snapshot buffer
/// as `buf[0]` (deviation 5).
///
/// C semantics ported literally: `data[0] = ptr`, `data[i] = data[i-1] +
/// sizes[i-1]` while `sizes[i] != 0`; the `INT_MAX` overflow check on the
/// cumulative size; `av_image_fill_plane_sizes` rejects HWACCEL formats.
pub fn av_image_fill_pointers(
    pix_fmt: i32,
    height: i32,
    linesizes: &[i32; 4],
) -> AvResult<([usize; 4], i32)> {
    // C: ptrdiff_t linesizes1[4]; linesizes1[i] = linesizes[i];
    // av_image_fill_plane_sizes(sizes, pix_fmt, height, linesizes1)
    let sizes = av_image_fill_plane_sizes(pix_fmt, height, linesizes)
        .map_err(|e| AvError::new(e.0))?;
    let mut ret: i64 = 0;
    for &s in sizes.iter() {
        if s > i32::MAX as i64 - ret {
            return Err(AvError::from_errno(22));
        }
        ret += s;
    }
    // C: data[0] = ptr; for (i = 1; i < 4 && sizes[i]; i++) data[i] = data[i-1] + sizes[i-1];
    let mut offsets = [0usize; 4];
    let mut cum: i64 = 0;
    for i in 1..4 {
        if sizes[i] == 0 {
            break;
        }
        cum += sizes[i - 1];
        offsets[i] = cum as usize;
    }
    Ok((offsets, ret as i32))
}

/// `image_copy_plane()` (imgutils.c): copy `height` rows of `bytewidth`
/// bytes with arbitrary (possibly negative) linesizes.
///
/// C asserts `FFABS(linesize) >= bytewidth` (debug_assert here) and walks
/// the rows by pointer arithmetic; rows that would leave the slice are
/// skipped (C undefined behaviour; the crate's `frame.rs` copy_plane does
/// the same).
fn image_copy_plane(
    dst: &mut [u8],
    dst_linesize: isize,
    src: &[u8],
    src_linesize: isize,
    bytewidth: usize,
    height: i32,
) {
    debug_assert!(src_linesize.unsigned_abs() >= bytewidth);
    debug_assert!(dst_linesize.unsigned_abs() >= bytewidth);
    for y in 0..height.max(0) {
        let d = y as isize * dst_linesize;
        let s = y as isize * src_linesize;
        if d < 0 || s < 0 {
            continue;
        }
        let (d, s) = (d as usize, s as usize);
        if d + bytewidth <= dst.len() && s + bytewidth <= src.len() {
            dst[d..d + bytewidth].copy_from_slice(&src[s..s + bytewidth]);
        }
    }
}

/// The plane loop of `image_copy()` (imgutils.c), shared by
/// `av_image_copy()` / `av_image_copy2()` / `av_image_copy_uc_from()`.
///
/// Returns the `(plane, height, bytewidth)` triples the C loop visits, or
/// `None` for the palette branch / HWACCEL / invalid formats (the caller
/// handles those separately, exactly like C).
fn image_copy_planes(
    pix_fmt: i32,
    width: i32,
    height: i32,
) -> Option<Vec<(usize, i32, usize)>> {
    let desc = av_pix_fmt_desc_get(pix_fmt)?;
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return None;
    }
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_PALETTE != 0 {
        return None;
    }
    let mut planes_nb = 0i32;
    for i in 0..desc.nb_components.max(0) as usize {
        planes_nb = planes_nb.max(desc.comp[i].plane + 1);
    }
    let mut out = Vec::new();
    for i in 0..planes_nb.max(0) as usize {
        let bwidth = match av_image_get_linesize(pix_fmt, width, i) {
            Ok(b) => b,
            Err(_) => {
                av_log(None, AV_LOG_ERROR, "av_image_get_linesize failed\n");
                return None;
            }
        };
        if bwidth < 0 {
            av_log(None, AV_LOG_ERROR, "av_image_get_linesize failed\n");
            return None;
        }
        let h = if i == 1 || i == 2 {
            ceil_rshift(height as i64, desc.log2_chroma_h) as i32
        } else {
            height
        };
        out.push((i, h, bwidth as usize));
    }
    Some(out)
}

/// `av_image_copy2()` / `av_image_copy()` (imgutils.c) — the slice-based
/// plane copy. `dst_data[i]` / `src_data[i]` are the plane slices (C:
/// `uint8_t *data[4]`); the palette branch copies the 1024-byte palette.
///
/// This is the plain `image_copy_plane` fallback semantics of
/// `av_image_copy_uc_from` (the x86-asm path is not ported, deviation 12).
#[allow(clippy::too_many_arguments)]
pub fn av_image_copy2(
    dst_data: [&mut [u8]; 4],
    dst_linesizes: [i32; 4],
    src_data: [&[u8]; 4],
    src_linesizes: [i32; 4],
    pix_fmt: i32,
    width: i32,
    height: i32,
) {
    let Some(desc) = av_pix_fmt_desc_get(pix_fmt) else {
        return;
    };
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return;
    }
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_PALETTE != 0 {
        // copy_plane(dst_data[0], dst_linesizes[0], src_data[0], src_linesizes[0], width, height);
        image_copy_plane(
            dst_data[0],
            dst_linesizes[0] as isize,
            src_data[0],
            src_linesizes[0] as isize,
            width.max(0) as usize,
            height,
        );
        // memcpy(dst_data[1], src_data[1], 4*256); — C does not NULL-check
        // here (UB on NULL); the port skips (deviation: C UB -> no-op).
        if src_data[1].len() >= 4 * 256 && dst_data[1].len() >= 4 * 256 {
            dst_data[1][..4 * 256].copy_from_slice(&src_data[1][..4 * 256]);
        }
    } else {
        let Some(planes) = image_copy_planes(pix_fmt, width, height) else {
            return;
        };
        for (i, h, bwidth) in planes {
            image_copy_plane(
                dst_data[i],
                dst_linesizes[i] as isize,
                src_data[i],
                src_linesizes[i] as isize,
                bwidth,
                h,
            );
        }
    }
}

// ======================================================================
// libavutil/hwcontext_dxva2.c — functions
// ======================================================================

/// `static void dxva2_frames_uninit(AVHWFramesContext *ctx)`.
pub fn dxva2_frames_uninit(ctx: &mut AVHWFramesContext) {
    // AVDXVA2DeviceContext *device_hwctx = ctx->device_ctx->hwctx;
    let devmgr = ctx
        .device_ctx
        .as_ref()
        .expect("device_ctx must be set")
        .hwctx
        .as_ref()
        .expect("device hwctx must be set")
        .downcast_ref::<AVDXVA2DeviceContext>()
        .expect("device hwctx must be an AVDXVA2DeviceContext")
        .devmgr
        .clone();

    let s = frames_priv_mut(ctx);

    // if (frames_hwctx->decoder_to_release) IDirectXVideoDecoder_Release(...);
    if let Some(decoder) = s.p.decoder_to_release.take() {
        decoder.release();
    }

    // if (s->surfaces_internal) { for (i = 0; i < nb_surfaces; i++) if (surfaces_internal[i]) Release(...); }
    // av_freep(&s->surfaces_internal);
    if let Some(surfaces) = s.surfaces_internal.take() {
        let nb_surfaces = s.p.nb_surfaces;
        let mut guard = surfaces.lock().expect("surfaces_internal");
        for i in 0..nb_surfaces.max(0) as usize {
            if let Some(surface) = guard.get_mut(i).and_then(Option::take) {
                surface.object.release();
            }
        }
        drop(guard);
        // The public p.surfaces alias is cleared too (C leaves it dangling;
        // the Arc keeps the array alive for any external holder, strictly
        // safer).
        s.p.surfaces = None;
    }

    // if (s->service) { IDirectXVideoAccelerationService_Release(s->service); s->service = NULL; }
    if let Some(service) = s.service.take() {
        service.release();
    }

    // if (s->device_handle != INVALID_HANDLE_VALUE) { CloseDeviceHandle(device_hwctx->devmgr, s->device_handle); s->device_handle = INVALID_HANDLE_VALUE; }
    if s.device_handle != INVALID_HANDLE_VALUE {
        let devmgr = devmgr.expect("devmgr must be set when a device handle is open (C would NULL-deref)");
        // C ignores the HRESULT.
        let _ = devmgr.close_device_handle(s.device_handle);
        s.device_handle = INVALID_HANDLE_VALUE;
    }
}

/// `static void dxva2_pool_release_dummy(void *opaque, uint8_t *data)`.
///
/// C: "important not to free anything here — data is a surface object
/// associated with the call to CreateSurface(), and these surfaces are
/// released in dxva2_frames_uninit()".
pub fn dxva2_pool_release_dummy(_opaque: Option<&mut (dyn Any + Send + Sync)>, _data: Vec<u8>) {}

/// `static AVBufferRef *dxva2_pool_alloc(void *opaque, size_t size)`.
pub fn dxva2_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    _size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let o = opaque.downcast_ref::<DXVA2PoolOpaque>()?;

    // C: if (s->nb_surfaces_used < hwctx->nb_surfaces) { s->nb_surfaces_used++;
    //    return av_buffer_create((uint8_t*)s->surfaces_internal[s->nb_surfaces_used - 1],
    //                            sizeof(**hwctx->surfaces), dxva2_pool_release_dummy, 0, 0); }
    let used = o.nb_surfaces_used.load(Ordering::SeqCst);
    if used < o.nb_surfaces {
        o.nb_surfaces_used.store(used + 1, Ordering::SeqCst);
        let surfaces = o.surfaces_internal.lock().expect("surfaces_internal");
        // C: sizeof(**hwctx->surfaces) == sizeof(IDirect3DSurface9) ==
        // sizeof(void*) (COM objects are vtable-pointer-only; verified
        // against the SDK). The surface handle is the buffer content
        // (deviation 2).
        let surface = surfaces.get(used.max(0) as usize)?.as_ref()?;
        let data = surface_handle_bytes(surface.handle);
        av_buffer_create(data, Some(dxva2_pool_release_dummy), None, 0)
    } else {
        None
    }
}

/// `static int dxva2_init_pool(AVHWFramesContext *ctx)`.
pub fn dxva2_init_pool(ctx: &mut AVHWFramesContext) -> i32 {
    let device = ctx
        .device_ctx
        .clone()
        .expect("device_ctx must be set");
    let devmgr = device
        .hwctx
        .as_ref()
        .expect("device hwctx must be set")
        .downcast_ref::<AVDXVA2DeviceContext>()
        .expect("device hwctx must be an AVDXVA2DeviceContext")
        .devmgr
        .clone()
        .expect("devmgr must be set (device_create not run; C would NULL-deref)");

    let sw_format = ctx.sw_format;
    let width = ctx.width;
    let height = ctx.height;
    let initial_pool_size = ctx.initial_pool_size;
    let surface_type = frames_priv(ctx).p.surface_type;
    let decode = surface_type == DXVA2_VideoDecoderRenderTarget;

    // if (ctx->initial_pool_size <= 0) return 0;
    if initial_pool_size <= 0 {
        return 0;
    }

    let s = frames_priv_mut(ctx);

    // hr = IDirect3DDeviceManager9_OpenDeviceHandle(device_hwctx->devmgr, &s->device_handle);
    let hr = devmgr.open_device_handle(&mut s.device_handle);
    if failed(hr) {
        av_log(None, AV_LOG_ERROR, "Failed to open device handle\n");
        return AVERROR_UNKNOWN;
    }

    // hr = IDirect3DDeviceManager9_GetVideoService(device_hwctx->devmgr, s->device_handle,
    //                                              decode ? &video_decoder_service : &video_processor_service,
    //                                              (void **)&s->service);
    let riid = if decode {
        &VIDEO_DECODER_SERVICE
    } else {
        &VIDEO_PROCESSOR_SERVICE
    };
    let hr = devmgr.get_video_service(s.device_handle, riid, &mut s.service);
    if failed(hr) {
        av_log(None, AV_LOG_ERROR, "Failed to create the video service\n");
        return AVERROR_UNKNOWN;
    }

    // for (i = 0; i < FF_ARRAY_ELEMS(supported_formats); i++)
    //     if (ctx->sw_format == supported_formats[i].pix_fmt) { s->format = ...; break; }
    let mut format = None;
    for entry in SUPPORTED_FORMATS {
        if sw_format == entry.pix_fmt {
            format = Some(entry.d3d_format);
            break;
        }
    }
    let Some(format) = format else {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Unsupported pixel format: {}\n", pix_fmt_name_or_null(sw_format)),
        );
        return AVERROR_EINVAL;
    };
    s.format = format;

    // s->surfaces_internal = av_calloc(ctx->initial_pool_size, sizeof(*s->surfaces_internal));
    // C: sizeof(*s->surfaces_internal) == sizeof(IDirect3DSurface9*) == sizeof(void*).
    let n = initial_pool_size as usize;
    if av_calloc(n, core::mem::size_of::<usize>()).is_none() {
        return AVERROR_ENOMEM;
    }
    let mut slots: Vec<Option<Surface>> = Vec::new();
    if slots.try_reserve_exact(n).is_err() {
        return AVERROR_ENOMEM;
    }
    slots.resize(n, None);
    let surfaces: SurfaceArray = Arc::new(Mutex::new(slots));
    s.surfaces_internal = Some(surfaces.clone());

    // hr = IDirectXVideoAccelerationService_CreateSurface(s->service, ctx->width, ctx->height,
    //                                                     ctx->initial_pool_size - 1, s->format,
    //                                                     D3DPOOL_DEFAULT, 0, frames_hwctx->surface_type,
    //                                                     s->surfaces_internal, NULL);
    let service = s
        .service
        .as_ref()
        .expect("service must be set (GetVideoService succeeded)");
    let mut slots = surfaces.lock().expect("surfaces_internal");
    let hr = service.create_surface(
        width as u32,
        height as u32,
        (initial_pool_size - 1) as u32,
        format,
        D3DPOOL_DEFAULT,
        0,
        surface_type,
        &mut slots,
    );
    drop(slots);
    if failed(hr) {
        av_log(None, AV_LOG_ERROR, "Could not create the surfaces\n");
        return AVERROR_UNKNOWN;
    }

    // ffhwframesctx(ctx)->pool_internal =
    //     av_buffer_pool_init2(sizeof(*s->surfaces_internal), ctx, dxva2_pool_alloc, NULL);
    let opaque = DXVA2PoolOpaque {
        nb_surfaces: initial_pool_size,
        surfaces_internal: surfaces.clone(),
        nb_surfaces_used: s.nb_surfaces_used.clone(),
    };
    let pool = match av_buffer_pool_init2(
        core::mem::size_of::<usize>(),
        Some(Box::new(opaque) as AVBufferOpaque),
        dxva2_pool_alloc,
        None,
    ) {
        Some(p) => p,
        None => return AVERROR_ENOMEM,
    };
    ctx.pool_internal = Some(Arc::new(pool));

    // frames_hwctx->surfaces    = s->surfaces_internal;
    // frames_hwctx->nb_surfaces = ctx->initial_pool_size;
    let s = frames_priv_mut(ctx);
    s.p.surfaces = Some(surfaces);
    s.p.nb_surfaces = initial_pool_size;

    0
}

/// `static int dxva2_frames_init(AVHWFramesContext *ctx)`.
pub fn dxva2_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    let surface_type = frames_priv(ctx).p.surface_type;

    // if (hwctx->surface_type != DXVA2_VideoDecoderRenderTarget &&
    //     hwctx->surface_type != DXVA2_VideoProcessorRenderTarget) { ... }
    if surface_type != DXVA2_VideoDecoderRenderTarget
        && surface_type != DXVA2_VideoProcessorRenderTarget
    {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Unknown surface type: {}\n", surface_type),
        );
        return AVERROR_EINVAL;
    }

    // s->device_handle = INVALID_HANDLE_VALUE;
    frames_priv_mut(ctx).device_handle = INVALID_HANDLE_VALUE;

    // /* init the frame pool if the caller didn't provide one */
    // if (!ctx->pool) { ret = dxva2_init_pool(ctx); ... }
    if ctx.pool.is_none() {
        let ret = dxva2_init_pool(ctx);
        if ret < 0 {
            av_log(None, AV_LOG_ERROR, "Error creating an internal frame pool\n");
            return ret;
        }
    }

    0
}

/// Core glue (hwcontext.c `av_hwframe_ctx_init()` tail, provisional):
/// `if (ctxi->pool_internal && !ctx->pool) ctx->pool = ctxi->pool_internal;`.
///
/// The DXVA2 backend's [`dxva2_frames_init`] only fills `pool_internal`
/// (exactly like C); the core adopts it as the public `pool`. Callers drive
/// the two-step flow explicitly: `dxva2_frames_init(ctx)` then
/// `dxva2_frames_ctx_adopt_pool(ctx)`.
pub fn dxva2_frames_ctx_adopt_pool(ctx: &mut AVHWFramesContext) {
    if ctx.pool.is_none() {
        ctx.pool = ctx.pool_internal.clone();
    }
}

/// `static int dxva2_get_buffer(AVHWFramesContext *ctx, AVFrame *frame)`.
pub fn dxva2_get_buffer(ctx: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    // C: av_buffer_pool_get(ctx->pool) — the core guarantees ctx->pool != NULL
    // (av_hwframe_get_buffer checks it); a NULL pool would crash in C.
    let pool = match &ctx.pool {
        Some(p) => p.clone(),
        None => return AVERROR_ENOMEM,
    };
    let Some(buf) = av_buffer_pool_get(&pool) else {
        return AVERROR_ENOMEM;
    };

    // C: frame->data[3] = frame->buf[0]->data — the surface pointer value IS
    // the data pointer. Deviation 2: the handle is the buffer content +
    // the data_offset[3] mirror; deviation 3: the owning AVBufferRef rides
    // in frame.opaque.
    let handle = decode_surface_handle(buf.data())
        .expect("pool buffer must carry a surface handle");
    frame.buf[0] = Some(AVBuffer::from_bytes(buf.data()));
    frame.data_offset[3] = handle;
    frame.opaque = AVOpaque::new(buf);
    frame.format = AV_PIX_FMT_DXVA2_VLD;
    frame.width = ctx.width;
    frame.height = ctx.height;
    0
}

/// `static int dxva2_transfer_get_formats(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub fn dxva2_transfer_get_formats(
    ctx: &mut AVHWFramesContext,
    _dir: AVHWFrameTransferDirection,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    let sw_format = ctx.sw_format;

    // fmts = av_malloc_array(2, sizeof(*fmts));
    let mut fmts = match av_malloc_array_i32(2) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };
    // fmts[0] = ctx->sw_format; fmts[1] = AV_PIX_FMT_NONE;
    fmts[0] = sw_format;
    fmts[1] = AV_PIX_FMT_NONE;

    *formats = Some(fmts);
    0
}

/// `static void dxva2_unmap_frame(AVHWFramesContext *ctx, HWMapDescriptor *hwmap)`.
///
/// C re-derives the surface from `hwmap->source->data[3]`; the port carries
/// it in the [`DXVA2Mapping`] private data (deviation 5). Taking `priv_`
/// makes this idempotent with the descriptor's `Drop`.
pub fn dxva2_unmap_frame(_ctx: &AVHWFramesContext, hwmap: &mut HWMapDescriptor) {
    // IDirect3DSurface9 *surface = (IDirect3DSurface9*)hwmap->source->data[3];
    // IDirect3DSurface9_UnlockRect(surface);
    // av_freep(&hwmap->priv);
    if let Some(priv_) = hwmap.priv_.take() {
        if let Some(map) = priv_.downcast_ref::<DXVA2Mapping>() {
            if let Some(surface) = &map.surface {
                // C ignores the HRESULT.
                let _ = surface.unlock_rect();
            }
        }
    }
}

/// `static int dxva2_map_frame(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn dxva2_map_frame(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    // IDirect3DSurface9 *surface = (IDirect3DSurface9*)src->data[3];
    let handle = match dxva2_frame_surface(src) {
        Some(h) => h,
        // C dereferences src->data[3] unconditionally (UB on NULL); the port
        // returns an error instead.
        None => return AVERROR_EINVAL,
    };
    let surface = match lookup_surface(handle) {
        Some(s) => s,
        None => return AVERROR_EINVAL,
    };

    // nb_planes = av_pix_fmt_count_planes(dst->format);
    let nb_planes = crate::imgutils::av_pix_fmt_count_planes(dst.format).unwrap_or(0).max(0) as usize;

    // hr = IDirect3DSurface9_GetDesc(surface, &surfaceDesc);
    let mut surface_desc = D3DSURFACE_DESC::default();
    let hr = surface.get_desc(&mut surface_desc);
    if failed(hr) {
        av_log(None, AV_LOG_ERROR, "Error getting a surface description\n");
        return AVERROR_UNKNOWN;
    }

    // if (!(flags & AV_HWFRAME_MAP_WRITE)) lock_flags |= D3DLOCK_READONLY;
    // if (flags & AV_HWFRAME_MAP_OVERWRITE) lock_flags |= D3DLOCK_DISCARD;
    let mut lock_flags = 0u32;
    if flags & AV_HWFRAME_MAP_WRITE == 0 {
        lock_flags |= D3DLOCK_READONLY;
    }
    if flags & AV_HWFRAME_MAP_OVERWRITE != 0 {
        lock_flags |= D3DLOCK_DISCARD;
    }

    // hr = IDirect3DSurface9_LockRect(surface, &LockedRect, NULL, lock_flags);
    let mut locked = D3DLOCKED_RECT {
        pitch: 0,
        pbits: Arc::new(Mutex::new(Vec::new())),
    };
    let hr = surface.lock_rect(&mut locked, lock_flags);
    if failed(hr) {
        av_log(None, AV_LOG_ERROR, "Unable to lock DXVA2 surface\n");
        return AVERROR_UNKNOWN;
    }

    // map = av_mallocz(sizeof(*map));
    // C: sizeof(DXVA2Mapping) == 256 * 4 == 1024 (the palette_dummy array).
    if av_mallocz(256 * 4).is_none() {
        // err = AVERROR(ENOMEM); goto fail;
        // C ignores the HRESULT of UnlockRect here.
        let _ = surface.unlock_rect();
        return AVERROR_ENOMEM;
    }

    // err = ff_hwframe_map_create(src->hw_frames_ctx, dst, src, dxva2_unmap_frame, map);
    let map = DXVA2Mapping {
        palette_dummy: [0; 256],
        pbits: Some(locked.pbits.clone()),
        surface: Some(surface.clone()),
    };
    // The PAL8 palette snapshot (C: data[1] = map->palette_dummy, zeroed by
    // av_mallocz). Computed before `map` moves into the descriptor.
    let palette_bytes: Vec<u8> = map
        .palette_dummy
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let err = ff_hwframe_map_create(ctx, dst, src, map);
    if err < 0 {
        // av_freep(&map); goto fail;
        let _ = surface.unlock_rect();
        return err;
    }

    // for (i = 0; i < nb_planes; i++) dst->linesize[i] = LockedRect.Pitch;
    for i in 0..nb_planes.min(AV_NUM_DATA_POINTERS) {
        dst.linesize[i] = locked.pitch;
    }

    // av_image_fill_pointers(dst->data, dst->format, surfaceDesc.Height,
    //                        (uint8_t*)LockedRect.pBits, dst->linesize);
    // (the C return value is ignored; the data pointers are the snapshot
    // offsets, deviation 5)
    let linesizes: [i32; 4] = dst.linesize[..4].try_into().expect("4 linesizes");
    let (offsets, _total) = match av_image_fill_pointers(dst.format, surface_desc.height as i32, &linesizes) {
        Ok(v) => v,
        // C: the return value is ignored, data stays zeroed (the initial
        // memset(data, 0, ...) of av_image_fill_pointers).
        Err(_) => ([0usize; 4], 0),
    };
    let bits = locked.pbits.lock().expect("locked rect bits");
    dst.buf[0] = Some(AVBuffer::from_bytes(&bits[..]));
    drop(bits);
    dst.data_offset = {
        let mut off = [0usize; AV_NUM_DATA_POINTERS];
        off[..4].copy_from_slice(&offsets);
        off
    };

    // if (dst->format == AV_PIX_FMT_PAL8) dst->data[1] = (uint8_t*)map->palette_dummy;
    if dst.format == AV_PIX_FMT_PAL8 {
        dst.buf[1] = Some(AVBuffer::from_bytes(&palette_bytes));
        dst.data_offset[1] = 0;
    }

    0
}

/// `ff_hwframe_map_create()` (hwcontext.c) — the dxva2-specialized port.
///
/// C allocates the `HWMapDescriptor`, refs the source frame, refs the
/// frames context and stores the descriptor in `dst->buf[0]` with the
/// `ff_hwframe_unmap` release callback. The Rust port stores the descriptor
/// in `dst->opaque` (the crate's `AVFrame.buf` has no release callback;
/// deviation 5) and models the frames-context keep-alive reference with the
/// documented lifetime contract (always `None`, deviation 5). The
/// `av_frame_ref` failure path is preserved.
fn ff_hwframe_map_create(
    ctx: &AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    priv_: DXVA2Mapping,
) -> i32 {
    // hwmap = av_mallocz(sizeof(*hwmap));
    if av_mallocz(core::mem::size_of::<HWMapDescriptor>()).is_none() {
        return AVERROR_ENOMEM;
    }

    // hwmap->source = av_frame_alloc(); ret = av_frame_ref(hwmap->source, src);
    let mut hwmap = HWMapDescriptor {
        source: av_frame_alloc(),
        hw_frames_ctx: None,
        priv_: Some(Box::new(priv_) as Box<dyn Any + Send + Sync>),
    };
    let ret = av_frame_ref(&mut hwmap.source, src);
    if ret < 0 {
        // goto fail: av_buffer_unref(&hwmap->hw_frames_ctx); av_frame_free(&hwmap->source); av_free(hwmap);
        return ret;
    }

    // hwmap->hw_frames_ctx = av_buffer_ref(hwframe_ref); — always None here
    // (deviation 5); hwmap->unmap = dxva2_unmap_frame; hwmap->priv = map.
    // dst->buf[0] = av_buffer_create((uint8_t*)hwmap, sizeof(*hwmap), &ff_hwframe_unmap, ctx, 0);
    // — the descriptor rides in dst->opaque instead.
    let _ = ctx;
    dst.opaque = AVOpaque::new(hwmap);
    0
}

/// `static int dxva2_transfer_data_to(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
///
/// See the module docs: the C original maps with `map->format = dst->format`
/// (the HW format), so the pixel copy is a no-op upstream; the literal port
/// preserves that behaviour including the `D3DLOCK_DISCARD` lock.
pub fn dxva2_transfer_data_to(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    // if (src->format != ctx->sw_format) return AVERROR(ENOSYS);
    if src.format != ctx.sw_format {
        return AVERROR_ENOSYS;
    }

    // map = av_frame_alloc(); (infallible in the crate, deviation: C ENOMEM
    // path unreachable)
    let mut map = AVFrame::new();
    // map->format = dst->format;
    map.format = dst.format;

    // ret = dxva2_map_frame(ctx, map, dst, AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE);
    let ret = dxva2_map_frame(
        ctx,
        &mut map,
        dst,
        AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE,
    );
    if ret < 0 {
        // goto fail: av_frame_free(&map); return ret;
        return ret;
    }

    // av_image_copy2(map->data, map->linesize, src->data, src->linesize,
    //                ctx->sw_format, src->width, src->height);
    //
    // The mapped frame's planes are the snapshot offsets; C's map->data
    // aliases the locked surface memory. Write through the live pBits handle
    // (deviation 5). With map->format == AV_PIX_FMT_DXVA2_VLD the offsets
    // are all zero and the C copy no-ops (image_copy_plane returns early on
    // NULL dst; the PAL8 memcpy would be UB in C and is skipped) — see the
    // module docs.
    transfer_copy_to_surface(ctx, &map, src);

    // fail: av_frame_free(&map); return ret;
    // (dropping map runs the descriptor Drop -> UnlockRect, C's
    // ff_hwframe_unmap)
    drop(map);
    ret
}

/// The `av_image_copy2(map->data, ..., src->data, ..., ctx->sw_format, ...)`
/// step of [`dxva2_transfer_data_to`], writing through the live locked
/// surface memory (deviation 5).
///
/// C's `map->data[i]` is NULL whenever `av_image_fill_pointers(map->format,
/// ...)` failed (HWACCEL / invalid format — the `dxva2_transfer_data_to`
/// quirk path, see the module docs), and `image_copy_plane` returns early
/// on a NULL destination. The guard below models that no-op exactly.
fn transfer_copy_to_surface(ctx: &AVHWFramesContext, map: &AVFrame, src: &AVFrame) {
    let Some(descriptor) = map.opaque.get::<HWMapDescriptor>() else {
        return;
    };
    let Some(priv_) = &descriptor.priv_ else {
        return;
    };
    let Some(map_priv) = priv_.downcast_ref::<DXVA2Mapping>() else {
        return;
    };
    let Some(pbits) = &map_priv.pbits else {
        return;
    };

    // C: map->data is NULL when av_image_fill_pointers(map->format, ...)
    // rejected the format (HWACCEL flag or invalid descriptor).
    match av_pix_fmt_desc_get(map.format) {
        Some(desc) if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_HWACCEL == 0 => {}
        _ => return,
    }

    let sw_format = ctx.sw_format;
    let width = src.width;
    let height = src.height;
    let pitch = map.linesize[0] as isize;

    let Some(desc) = av_pix_fmt_desc_get(sw_format) else {
        return;
    };
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return;
    }
    let mut bits = pbits.lock().expect("locked rect bits");
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_PALETTE != 0 {
        // copy_plane(dst_data[0], dst_linesizes[0], src_data[0], src_linesizes[0], width, height);
        let src_plane = src.plane(0);
        image_copy_plane(
            &mut bits[..],
            pitch,
            src_plane,
            src.linesize[0] as isize,
            width.max(0) as usize,
            height,
        );
        // memcpy(dst_data[1], src_data[1], 4*256); — the palette target is
        // the palette_dummy snapshot (unobservable, as in C).
        if let Some(pal) = map.buf[1].as_ref() {
            let src_pal = src.plane(1);
            if src_pal.len() >= 4 * 256 {
                let mut pal = pal.clone();
                let pal = pal.make_mut();
                if pal.len() >= 4 * 256 {
                    pal[..4 * 256].copy_from_slice(&src_pal[..4 * 256]);
                }
            }
        }
    } else {
        let Some(planes) = image_copy_planes(sw_format, width, height) else {
            return;
        };
        for (i, h, bwidth) in planes {
            let off = map.data_offset[i];
            let src_plane = src.plane(i);
            if off <= bits.len() {
                image_copy_plane(
                    &mut bits[off..],
                    pitch,
                    src_plane,
                    src.linesize[i] as isize,
                    bwidth,
                    h,
                );
            }
        }
    }
}

/// `static int dxva2_transfer_data_from(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub fn dxva2_transfer_data_from(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    // if (dst->format != ctx->sw_format) return AVERROR(ENOSYS);
    if dst.format != ctx.sw_format {
        return AVERROR_ENOSYS;
    }

    // map = av_frame_alloc(); (infallible in the crate)
    let mut map = AVFrame::new();
    // map->format = dst->format;
    map.format = dst.format;

    // ret = dxva2_map_frame(ctx, map, src, AV_HWFRAME_MAP_READ);
    let ret = dxva2_map_frame(ctx, &mut map, src, AV_HWFRAME_MAP_READ);
    if ret < 0 {
        // goto fail: av_frame_free(&map); return ret;
        return ret;
    }

    // for (i = 0; i < 4; i++) { dst_linesize[i] = dst->linesize[i]; src_linesize[i] = map->linesize[i]; }
    // av_image_copy_uc_from(dst->data, dst_linesize, (const uint8_t **)map->data, src_linesize,
    //                       ctx->sw_format, src->width, src->height);
    transfer_copy_from_surface(ctx, &map, dst, src);

    // fail: av_frame_free(&map); return ret;
    drop(map);
    ret
}

/// The `av_image_copy_uc_from(dst->data, ..., map->data, ...)` step of
/// [`dxva2_transfer_data_from`], reading through the live locked surface
/// memory (deviation 5).
fn transfer_copy_from_surface(
    ctx: &AVHWFramesContext,
    map: &AVFrame,
    dst: &mut AVFrame,
    src: &AVFrame,
) {
    let Some(descriptor) = map.opaque.get::<HWMapDescriptor>() else {
        return;
    };
    let Some(priv_) = &descriptor.priv_ else {
        return;
    };
    let Some(map_priv) = priv_.downcast_ref::<DXVA2Mapping>() else {
        return;
    };
    let Some(pbits) = &map_priv.pbits else {
        return;
    };

    // C: map->data is NULL when av_image_fill_pointers(map->format, ...)
    // rejected the format; image_copy_plane returns early on NULL src.
    match av_pix_fmt_desc_get(map.format) {
        Some(desc) if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_HWACCEL == 0 => {}
        _ => return,
    }

    let sw_format = ctx.sw_format;
    let width = src.width;
    let height = src.height;
    let pitch = map.linesize[0] as isize;

    let Some(desc) = av_pix_fmt_desc_get(sw_format) else {
        return;
    };
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return;
    }
    let bits = pbits.lock().expect("locked rect bits");
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_PALETTE != 0 {
        // copy_plane(dst_data[0], dst_linesizes[0], src_data[0], src_linesizes[0], width, height);
        let src_plane: &[u8] = &bits[..];
        let dst_linesize = dst.linesize[0] as isize;
        let dst_plane = dst.plane_mut(0);
        image_copy_plane(
            dst_plane,
            dst_linesize,
            src_plane,
            pitch,
            width.max(0) as usize,
            height,
        );
        // memcpy(dst_data[1], src_data[1], 4*256); — src_data[1] is the
        // palette_dummy snapshot (map_frame set data[1] = palette_dummy).
        let src_pal: &[u8] = match &map.buf[1] {
            Some(b) => b.as_slice(),
            None => &[],
        };
        let dst_pal = dst.plane_mut(1);
        if src_pal.len() >= 4 * 256 && dst_pal.len() >= 4 * 256 {
            dst_pal[..4 * 256].copy_from_slice(&src_pal[..4 * 256]);
        }
    } else {
        let Some(planes) = image_copy_planes(sw_format, width, height) else {
            return;
        };
        for (i, h, bwidth) in planes {
            let off = map.data_offset[i];
            let src_plane: &[u8] = if off <= bits.len() {
                &bits[off..]
            } else {
                &[]
            };
            let dst_linesize = dst.linesize[i] as isize;
            let dst_plane = dst.plane_mut(i);
            image_copy_plane(
                dst_plane,
                dst_linesize,
                src_plane,
                pitch,
                bwidth,
                h,
            );
        }
    }
}

/// `static int dxva2_map_from(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn dxva2_map_from(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    // if (dst->format != AV_PIX_FMT_NONE && dst->format != ctx->sw_format)
    //     return AVERROR(ENOSYS);
    if dst.format != AV_PIX_FMT_NONE && dst.format != ctx.sw_format {
        return AVERROR_ENOSYS;
    }
    // dst->format = ctx->sw_format;
    dst.format = ctx.sw_format;

    // err = dxva2_map_frame(ctx, dst, src, flags);
    let err = dxva2_map_frame(ctx, dst, src, flags);
    if err < 0 {
        return err;
    }

    // err = av_frame_copy_props(dst, src);
    // Deviation 6: the crate's frame_copy_props clones src.opaque over
    // dst.opaque; C's av_frame_copy_props never touches dst->buf[0] (the
    // descriptor). Save and restore the descriptor around the call.
    let descriptor = dst.opaque.clone();
    let err = av_frame_copy_props(dst, src);
    dst.opaque = descriptor;
    if err < 0 {
        return err;
    }

    0
}

/// `static void dxva2_device_free(AVHWDeviceContext *ctx)`.
pub fn dxva2_device_free(ctx: &mut AVHWDeviceContext) {
    let hwctx = device_priv(ctx);
    let devmgr = hwctx.devmgr.clone();
    let priv_ = ctx
        .user_opaque
        .take()
        .expect("user_opaque must be set")
        .downcast::<DXVA2DevicePriv>()
        .expect("user_opaque must be a DXVA2DevicePriv");
    let priv_ = &*priv_;

    // if (hwctx->devmgr && priv->device_handle != INVALID_HANDLE_VALUE)
    //     IDirect3DDeviceManager9_CloseDeviceHandle(hwctx->devmgr, priv->device_handle);
    if let Some(devmgr) = &devmgr {
        if priv_.device_handle != INVALID_HANDLE_VALUE {
            // C ignores the HRESULT.
            let _ = devmgr.close_device_handle(priv_.device_handle);
        }
    }

    // if (hwctx->devmgr) IDirect3DDeviceManager9_Release(hwctx->devmgr);
    if let Some(devmgr) = &devmgr {
        devmgr.release();
    }

    // if (priv->d3d9device) IDirect3DDevice9_Release(priv->d3d9device);
    if let Some(d3d9device) = &priv_.d3d9device {
        d3d9device.release();
    }

    // if (priv->d3d9) IDirect3D9_Release(priv->d3d9);
    if let Some(d3d9) = &priv_.d3d9 {
        d3d9.release();
    }

    // if (priv->d3dlib) dlclose(priv->d3dlib);
    if let Some(d3dlib) = &priv_.d3dlib {
        d3dlib.dlclose();
    }

    // if (priv->dxva2lib) dlclose(priv->dxva2lib);
    if let Some(dxva2lib) = &priv_.dxva2lib {
        dxva2lib.dlclose();
    }

    // av_freep(&ctx->user_opaque); — already taken above.
}

/// `static int dxva2_device_create9(AVHWDeviceContext *ctx, UINT adapter)`.
pub fn dxva2_device_create9(ctx: &mut AVHWDeviceContext, adapter: u32) -> i32 {
    // DXVA2DevicePriv *priv = ctx->user_opaque;
    // D3DPRESENT_PARAMETERS d3dpp = dxva2_present_params;
    let mut d3dpp = DXVA2_PRESENT_PARAMS;
    // D3DDISPLAYMODE d3ddm; — C leaves it uninitialized when the call below
    // fails; the port zero-initializes (documented limit).
    let mut d3ddm = D3DDISPLAYMODE::default();

    // pDirect3DCreate9 *createD3D = (pDirect3DCreate9 *)dlsym(priv->d3dlib, "Direct3DCreate9");
    let create_d3d = {
        let priv_ = device_priv_raw(ctx);
        let d3dlib = priv_
            .d3dlib
            .as_ref()
            .expect("d3dlib must be set (device_create loaded it)");
        match d3dlib.dlsym("Direct3DCreate9") {
            Some(Symbol::Direct3DCreate9(f)) => f,
            // C stores NULL/a wrong-typed pointer and crashes when called;
            // the port fails like a missing symbol.
            _ => {
                av_log(None, AV_LOG_ERROR, "Failed to locate Direct3DCreate9\n");
                return AVERROR_UNKNOWN;
            }
        }
    };

    // priv->d3d9 = createD3D(D3D_SDK_VERSION);
    let d3d9 = {
        let priv_ = device_priv_raw(ctx);
        match create_d3d(D3D_SDK_VERSION) {
            Some(d3d9) => {
                priv_.d3d9 = Some(d3d9);
                priv_.d3d9.clone().expect("d3d9 just set")
            }
            None => {
                av_log(None, AV_LOG_ERROR, "Failed to create IDirect3D object\n");
                return AVERROR_UNKNOWN;
            }
        }
    };

    // IDirect3D9_GetAdapterDisplayMode(priv->d3d9, adapter, &d3ddm);
    // (the HRESULT is ignored in C)
    let _ = d3d9.get_adapter_display_mode(adapter, &mut d3ddm);

    // d3dpp.BackBufferFormat = d3ddm.Format;
    d3dpp.back_buffer_format = d3ddm.format;

    // hr = IDirect3D9_CreateDevice(priv->d3d9, adapter, D3DDEVTYPE_HAL, GetDesktopWindow(),
    //                              FF_D3DCREATE_FLAGS, &d3dpp, &priv->d3d9device);
    let hr = {
        let priv_ = device_priv_raw(ctx);
        let mut device = None;
        let hr = d3d9.create_device(
            adapter,
            D3DDEVTYPE_HAL,
            GET_DESKTOP_WINDOW,
            FF_D3DCREATE_FLAGS,
            &d3dpp,
            &mut device,
        );
        if !failed(hr) {
            priv_.d3d9device = device;
        }
        hr
    };
    if failed(hr) {
        av_log(None, AV_LOG_ERROR, "Failed to create Direct3D device\n");
        return AVERROR_UNKNOWN;
    }

    0
}

/// `static int dxva2_device_create9ex(AVHWDeviceContext *ctx, UINT adapter)`.
pub fn dxva2_device_create9ex(ctx: &mut AVHWDeviceContext, adapter: u32) -> i32 {
    // DXVA2DevicePriv *priv = ctx->user_opaque;
    // D3DPRESENT_PARAMETERS d3dpp = dxva2_present_params;
    let mut d3dpp = DXVA2_PRESENT_PARAMS;
    // D3DDISPLAYMODEEX modeex = {0};
    let mut modeex = D3DDISPLAYMODEEX::default();
    // IDirect3D9Ex *d3d9ex = NULL; IDirect3DDevice9Ex *exdev = NULL;

    // pDirect3DCreate9Ex *createD3DEx = (pDirect3DCreate9Ex *)dlsym(priv->d3dlib, "Direct3DCreate9Ex");
    let create_d3d_ex = {
        let priv_ = device_priv_raw(ctx);
        let d3dlib = priv_
            .d3dlib
            .as_ref()
            .expect("d3dlib must be set (device_create loaded it)");
        match d3dlib.dlsym("Direct3DCreate9Ex") {
            Some(Symbol::Direct3DCreate9Ex(f)) => f,
            None => return AVERROR_ENOSYS,
            // C stores a wrong-typed pointer and crashes when called.
            Some(_) => return AVERROR_ENOSYS,
        }
    };

    // hr = createD3DEx(D3D_SDK_VERSION, &d3d9ex);
    let mut d3d9ex: Option<Arc<dyn IDirect3D9Ex>> = None;
    let hr = create_d3d_ex(D3D_SDK_VERSION, &mut d3d9ex);
    if failed(hr) {
        return AVERROR_UNKNOWN;
    }
    let d3d9ex = match d3d9ex {
        Some(d) => d,
        // C would crash on a NULL d3d9ex with S_OK; the port fails.
        None => return AVERROR_UNKNOWN,
    };

    // modeex.Size = sizeof(D3DDISPLAYMODEEX);
    modeex.size = core::mem::size_of::<D3DDISPLAYMODEEX>() as u32;
    // hr = IDirect3D9Ex_GetAdapterDisplayModeEx(d3d9ex, adapter, &modeex, NULL);
    let hr = d3d9ex.get_adapter_display_mode_ex(adapter, &mut modeex);
    if failed(hr) {
        // IDirect3D9Ex_Release(d3d9ex);
        d3d9ex.release();
        return AVERROR_UNKNOWN;
    }

    // d3dpp.BackBufferFormat = modeex.Format;
    d3dpp.back_buffer_format = modeex.format;

    // hr = IDirect3D9Ex_CreateDeviceEx(d3d9ex, adapter, D3DDEVTYPE_HAL, GetDesktopWindow(),
    //                                 FF_D3DCREATE_FLAGS, &d3dpp, NULL, &exdev);
    let mut exdev: Option<Arc<dyn IDirect3DDevice9Ex>> = None;
    let hr = d3d9ex.create_device_ex(
        adapter,
        D3DDEVTYPE_HAL,
        GET_DESKTOP_WINDOW,
        FF_D3DCREATE_FLAGS,
        &d3dpp,
        &mut exdev,
    );
    if failed(hr) {
        // IDirect3D9Ex_Release(d3d9ex);
        d3d9ex.release();
        return AVERROR_UNKNOWN;
    }
    let exdev = match exdev {
        Some(d) => d,
        None => {
            d3d9ex.release();
            return AVERROR_UNKNOWN;
        }
    };

    // av_log(ctx, AV_LOG_VERBOSE, "Using D3D9Ex device.\n");
    av_log(None, AV_LOG_VERBOSE, "Using D3D9Ex device.\n");
    // priv->d3d9 = (IDirect3D9 *)d3d9ex;
    // priv->d3d9device = (IDirect3DDevice9 *)exdev;
    {
        let priv_ = device_priv_raw(ctx);
        priv_.d3d9 = Some(Arc::new(D3D9ExAsD3D9(d3d9ex)));
        priv_.d3d9device = Some(Arc::new(D3DDevice9ExAsD3D9(exdev)));
    }
    0
}

/// `static int dxva2_device_create(AVHWDeviceContext *ctx, const char *device, AVDictionary *opts, int flags)`.
///
/// Uses the thread-local [`LibraryLoader`] (see [`dxva2_set_library_loader`]).
pub fn dxva2_device_create(
    ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    LIBRARY_LOADER.with(|l| {
        let loader = l.borrow().clone();
        dxva2_device_create_with_loader(ctx, device, opts, flags, loader.as_ref())
    })
}

/// [`dxva2_device_create`] with an explicit [`LibraryLoader`] (the
/// injectable form used by the oracle tests).
pub fn dxva2_device_create_with_loader(
    ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    _opts: Option<&AVDictionary>,
    _flags: i32,
    loader: Option<&Arc<dyn LibraryLoader>>,
) -> i32 {
    // AVDXVA2DeviceContext *hwctx = ctx->hwctx;
    // C: the core allocates hwctx before device_create; a NULL hwctx would
    // crash there.
    let _ = device_priv_mut(ctx);

    // pCreateDeviceManager9 *createDeviceManager = NULL;
    // unsigned resetToken = 0;
    let mut reset_token: u32 = 0;
    // UINT adapter = D3DADAPTER_DEFAULT;
    let mut adapter = D3DADAPTER_DEFAULT;

    // if (device) adapter = atoi(device);
    if let Some(device) = device {
        adapter = atoi(device) as u32;
    }

    // priv = av_mallocz(sizeof(*priv));
    // C: sizeof(DXVA2DevicePriv) == 5 pointers == 40 bytes on 64-bit hosts.
    if av_mallocz(5 * core::mem::size_of::<usize>()).is_none() {
        return AVERROR_ENOMEM;
    }

    // ctx->user_opaque = priv;
    // ctx->free        = dxva2_device_free;
    ctx.user_opaque = Some(Box::new(DXVA2DevicePriv {
        d3dlib: None,
        dxva2lib: None,
        device_handle: INVALID_HANDLE_VALUE,
        d3d9: None,
        d3d9device: None,
    }));
    ctx.free = Some(dxva2_device_free);

    // priv->device_handle = INVALID_HANDLE_VALUE;
    device_priv_raw(ctx).device_handle = INVALID_HANDLE_VALUE;

    // priv->d3dlib = dlopen("d3d9.dll", 0);
    let d3dlib = loader.and_then(|l| l.dlopen("d3d9.dll"));
    if d3dlib.is_none() {
        av_log(None, AV_LOG_ERROR, "Failed to load D3D9 library\n");
        return AVERROR_UNKNOWN;
    }
    device_priv_raw(ctx).d3dlib = d3dlib;

    // priv->dxva2lib = dlopen("dxva2.dll", 0);
    let dxva2lib = loader.and_then(|l| l.dlopen("dxva2.dll"));
    if dxva2lib.is_none() {
        av_log(None, AV_LOG_ERROR, "Failed to load DXVA2 library\n");
        return AVERROR_UNKNOWN;
    }
    device_priv_raw(ctx).dxva2lib = dxva2lib;

    // createDeviceManager = (pCreateDeviceManager9 *)dlsym(priv->dxva2lib, "DXVA2CreateDirect3DDeviceManager9");
    let create_device_manager = {
        let priv_ = device_priv_raw(ctx);
        let dxva2lib = priv_
            .dxva2lib
            .as_ref()
            .expect("dxva2lib just set");
        match dxva2lib.dlsym("DXVA2CreateDirect3DDeviceManager9") {
            Some(Symbol::CreateDeviceManager9(f)) => f,
            _ => {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    "Failed to locate DXVA2CreateDirect3DDeviceManager9\n",
                );
                return AVERROR_UNKNOWN;
            }
        }
    };

    // if (dxva2_device_create9ex(ctx, adapter) < 0) {
    //     // Retry with "classic" d3d9
    //     err = dxva2_device_create9(ctx, adapter);
    //     if (err < 0) return err;
    // }
    if dxva2_device_create9ex(ctx, adapter) < 0 {
        let err = dxva2_device_create9(ctx, adapter);
        if err < 0 {
            return err;
        }
    }

    // hr = createDeviceManager(&resetToken, &hwctx->devmgr);
    let mut devmgr: Option<Arc<dyn IDirect3DDeviceManager9>> = None;
    let hr = create_device_manager(&mut reset_token, &mut devmgr);
    if failed(hr) {
        av_log(None, AV_LOG_ERROR, "Failed to create Direct3D device manager\n");
        return AVERROR_UNKNOWN;
    }
    let devmgr = match devmgr {
        Some(d) => d,
        None => {
            av_log(None, AV_LOG_ERROR, "Failed to create Direct3D device manager\n");
            return AVERROR_UNKNOWN;
        }
    };
    device_priv_mut(ctx).devmgr = Some(devmgr.clone());

    // hr = IDirect3DDeviceManager9_ResetDevice(hwctx->devmgr, priv->d3d9device, resetToken);
    let d3d9device = device_priv_raw(ctx)
        .d3d9device
        .clone()
        .expect("d3d9device must be set (device creation succeeded; C would NULL-deref)");
    let hr = devmgr.reset_device(&d3d9device, reset_token);
    if failed(hr) {
        av_log(
            None,
            AV_LOG_ERROR,
            "Failed to bind Direct3D device to device manager\n",
        );
        return AVERROR_UNKNOWN;
    }

    // hr = IDirect3DDeviceManager9_OpenDeviceHandle(hwctx->devmgr, &priv->device_handle);
    let hr = {
        let priv_ = device_priv_raw(ctx);
        devmgr.open_device_handle(&mut priv_.device_handle)
    };
    if failed(hr) {
        av_log(None, AV_LOG_ERROR, "Failed to open device handle\n");
        return AVERROR_UNKNOWN;
    }

    0
}

/// `const HWContextType ff_hwcontext_type_dxva2` (hwcontext_dxva2.c).
///
/// Field-for-field the C designated initializer. `.pix_fmts` is the C
/// compound literal `(const enum AVPixelFormat[]){ AV_PIX_FMT_DXVA2_VLD,
/// AV_PIX_FMT_NONE }`.
pub const FF_HWCONTEXT_TYPE_DXVA2: HWContextType = HWContextType {
    type_: AVHWDeviceType::AV_HWDEVICE_TYPE_DXVA2,
    name: "DXVA2",
    pix_fmts: &[AV_PIX_FMT_DXVA2_VLD, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<AVDXVA2DeviceContext>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: core::mem::size_of::<DXVA2FramesContext>(),
    device_create: Some(dxva2_device_create),
    device_derive: None,
    device_init: None,
    device_uninit: None,
    frames_get_constraints: None,
    frames_init: Some(dxva2_frames_init),
    frames_uninit: Some(dxva2_frames_uninit),
    frames_get_buffer: Some(dxva2_get_buffer),
    transfer_buffer_alloc: None,
    transfer_get_formats: Some(dxva2_transfer_get_formats),
    transfer_data_to: Some(dxva2_transfer_data_to),
    transfer_data_from: Some(dxva2_transfer_data_from),
    map_to: None,
    map_from: Some(dxva2_map_from),
    frames_derive_to: None,
    frames_derive_from: None,
};

// ======================================================================
// Unit tests (the full oracle suite lives in
// tests/oracle_util_hwcontext_dxva2.rs)
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_fields_match_c_designated_initializer() {
        let t = &FF_HWCONTEXT_TYPE_DXVA2;
        assert_eq!(t.type_, AVHWDeviceType::AV_HWDEVICE_TYPE_DXVA2);
        assert_eq!(t.name, "DXVA2");
        assert_eq!(t.pix_fmts, &[AV_PIX_FMT_DXVA2_VLD, AV_PIX_FMT_NONE]);
        assert_eq!(t.device_hwctx_size, core::mem::size_of::<AVDXVA2DeviceContext>());
        assert_eq!(t.frames_hwctx_size, core::mem::size_of::<DXVA2FramesContext>());
        assert_eq!(t.device_hwconfig_size, 0);
        assert!(t.device_create.is_some());
        assert!(t.device_derive.is_none());
        assert!(t.device_init.is_none());
        assert!(t.device_uninit.is_none());
        assert!(t.frames_get_constraints.is_none());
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
    fn constants_match_sdk_oracle() {
        // Values extracted from Windows SDK 10.0.26100.0 by the MSVC oracle.
        assert_eq!(D3D_SDK_VERSION, 32);
        assert_eq!(D3DADAPTER_DEFAULT, 0);
        assert_eq!(D3DDEVTYPE_HAL, 1);
        assert_eq!(D3DCREATE_SOFTWARE_VERTEXPROCESSING, 0x20);
        assert_eq!(D3DCREATE_MULTITHREADED, 0x04);
        assert_eq!(D3DCREATE_FPU_PRESERVE, 0x02);
        assert_eq!(FF_D3DCREATE_FLAGS, 0x26);
        assert_eq!(D3DSWAPEFFECT_DISCARD, 1);
        assert_eq!(D3DPRESENTFLAG_VIDEO, 0x10);
        assert_eq!(D3DPOOL_DEFAULT, 0);
        assert_eq!(D3DLOCK_READONLY, 0x10);
        assert_eq!(D3DLOCK_DISCARD, 0x2000);
        assert_eq!(D3DFMT_P8, 41);
        assert_eq!(D3DFMT_A8R8G8B8, 21);
        assert_eq!(DXVA2_VideoProcessorRenderTarget, 1);
        assert_eq!(DXVA2_VideoDecoderRenderTarget, 0);
        assert_eq!(DXVA2_VideoSoftwareRenderTarget, 2);
        assert_eq!(E_FAIL, 0x8000_4005u32 as i32);
        assert_eq!(E_POINTER, 0x8000_4003u32 as i32);
        assert_eq!(E_INVALIDARG, 0x8007_0057u32 as i32);
        assert_eq!(E_OUTOFMEMORY, 0x8007_000Eu32 as i32);
        assert!(!failed(S_OK));
        assert!(failed(E_FAIL));
        assert_eq!(INVALID_HANDLE_VALUE, usize::MAX);
    }

    #[test]
    fn guid_bytes_match_sdk_oracle() {
        // 51a551fce7d5d911af5500054e43ff02 (little-endian GUID image).
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&VIDEO_DECODER_SERVICE.data1.to_le_bytes());
        bytes.extend_from_slice(&VIDEO_DECODER_SERVICE.data2.to_le_bytes());
        bytes.extend_from_slice(&VIDEO_DECODER_SERVICE.data3.to_le_bytes());
        bytes.extend_from_slice(&VIDEO_DECODER_SERVICE.data4);
        assert_eq!(
            bytes,
            [
                0x51, 0xa5, 0x51, 0xfc, 0xe7, 0xd5, 0xd9, 0x11, 0xaf, 0x55, 0x00, 0x05, 0x4e,
                0x43, 0xff, 0x02
            ]
        );
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&VIDEO_PROCESSOR_SERVICE.data1.to_le_bytes());
        bytes.extend_from_slice(&VIDEO_PROCESSOR_SERVICE.data2.to_le_bytes());
        bytes.extend_from_slice(&VIDEO_PROCESSOR_SERVICE.data3.to_le_bytes());
        bytes.extend_from_slice(&VIDEO_PROCESSOR_SERVICE.data4);
        assert_eq!(
            bytes,
            [
                0x52, 0xa5, 0x51, 0xfc, 0xe7, 0xd5, 0xd9, 0x11, 0xaf, 0x55, 0x00, 0x05, 0x4e,
                0x43, 0xff, 0x02
            ]
        );
    }

    #[test]
    fn d3d_struct_layouts_match_sdk_oracle() {
        use std::mem::{align_of, size_of};
        // D3DPRESENT_PARAMETERS: 64 bytes, hDeviceWindow at 32, Windowed at 40,
        // Flags at 52 (SDK offsetof table).
        assert_eq!(size_of::<D3DPRESENT_PARAMETERS>(), 64);
        assert_eq!(align_of::<D3DPRESENT_PARAMETERS>(), 8);
        // D3DDISPLAYMODE: 16 bytes.
        assert_eq!(size_of::<D3DDISPLAYMODE>(), 16);
        // D3DDISPLAYMODEEX: 24 bytes (Size, Width, Height, RefreshRate, Format,
        // ScanLineOrdering — Format at 16!).
        assert_eq!(size_of::<D3DDISPLAYMODEEX>(), 24);
        // D3DSURFACE_DESC: 32 bytes.
        assert_eq!(size_of::<D3DSURFACE_DESC>(), 32);
        // D3DLOCKED_RECT: 16 bytes (i32 + padding + pointer-sized handle).
        assert_eq!(size_of::<D3DLOCKED_RECT>(), 16);
        // GUID: 16 bytes.
        assert_eq!(size_of::<GUID>(), 16);
    }

    #[test]
    fn present_params_initializer_matches_c_memory_image() {
        let p = DXVA2_PRESENT_PARAMS;
        assert_eq!(p.windowed, 1);
        assert_eq!(p.back_buffer_width, 640);
        assert_eq!(p.back_buffer_height, 480);
        assert_eq!(p.back_buffer_format, 0);
        assert_eq!(p.back_buffer_count, 0);
        assert_eq!(p.swap_effect, D3DSWAPEFFECT_DISCARD);
        assert_eq!(p.flags, D3DPRESENTFLAG_VIDEO);
        assert_eq!(p.h_device_window, 0);
        assert_eq!(p.enable_auto_depth_stencil, 0);
        assert_eq!(p.auto_depth_stencil_format, 0);
        assert_eq!(p.full_screen_refresh_rate_in_hz, 0);
        assert_eq!(p.presentation_interval, 0);
        // The C image (64 bytes) reconstructed field-by-field in declaration
        // order matches the SDK offsetof table (the struct is #[repr(C)];
        // 4 bytes of padding sit between SwapEffect at 24 and the
        // pointer-aligned hDeviceWindow at 32).
        let mut bytes = Vec::new();
        for v in [
            p.back_buffer_width.to_le_bytes().to_vec(),
            p.back_buffer_height.to_le_bytes().to_vec(),
            p.back_buffer_format.to_le_bytes().to_vec(),
            p.back_buffer_count.to_le_bytes().to_vec(),
            p.multi_sample_type.to_le_bytes().to_vec(),
            p.multi_sample_quality.to_le_bytes().to_vec(),
            p.swap_effect.to_le_bytes().to_vec(),
            vec![0u8; 4], // struct padding (offset 28..32)
            p.h_device_window.to_le_bytes().to_vec(),
            p.windowed.to_le_bytes().to_vec(),
            p.enable_auto_depth_stencil.to_le_bytes().to_vec(),
            p.auto_depth_stencil_format.to_le_bytes().to_vec(),
            p.flags.to_le_bytes().to_vec(),
            p.full_screen_refresh_rate_in_hz.to_le_bytes().to_vec(),
            p.presentation_interval.to_le_bytes().to_vec(),
        ] {
            bytes.extend_from_slice(&v);
        }
        assert_eq!(bytes.len(), 64);
        assert_eq!(
            bytes,
            [
                0x80, 0x02, 0x00, 0x00, // 640
                0xe0, 0x01, 0x00, 0x00, // 480
                0, 0, 0, 0, // BackBufferFormat
                0, 0, 0, 0, // BackBufferCount
                0, 0, 0, 0, // MultiSampleType
                0, 0, 0, 0, // MultiSampleQuality
                1, 0, 0, 0, // D3DSWAPEFFECT_DISCARD
                0, 0, 0, 0, // padding
                0, 0, 0, 0, 0, 0, 0, 0, // hDeviceWindow
                1, 0, 0, 0, // Windowed
                0, 0, 0, 0, // EnableAutoDepthStencil
                0, 0, 0, 0, // AutoDepthStencilFormat
                0x10, 0, 0, 0, // D3DPRESENTFLAG_VIDEO
                0, 0, 0, 0, // FullScreen_RefreshRateInHz
                0, 0, 0, 0, // PresentationInterval
            ]
        );
    }

    #[test]
    fn supported_formats_table_matches_c() {
        assert_eq!(SUPPORTED_FORMATS.len(), 13);
        let fourccs = [
            "NV12", "P010", "AYUV", "YUY2", "Y210", "Y410", "P016", "Y216", "Y416", "Y216",
            "Y416",
        ];
        for (i, entry) in SUPPORTED_FORMATS.iter().enumerate() {
            if i < 11 {
                let f = fourccs[i].as_bytes();
                let expected = mktag(f[0], f[1], f[2], f[3]) as u32;
                assert_eq!(entry.d3d_format, expected, "entry {i}");
            }
        }
        assert_eq!(SUPPORTED_FORMATS[11].d3d_format, D3DFMT_P8);
        assert_eq!(SUPPORTED_FORMATS[12].d3d_format, D3DFMT_A8R8G8B8);
        // The deliberate 16-bit D3DFORMAT reuse for the 12-bit formats.
        assert_eq!(SUPPORTED_FORMATS[7].d3d_format, SUPPORTED_FORMATS[9].d3d_format);
        assert_eq!(SUPPORTED_FORMATS[8].d3d_format, SUPPORTED_FORMATS[10].d3d_format);
        // Every pix_fmt resolves to the expected upstream name.
        let names = [
            "nv12", "p010le", "vuyx", "yuyv422", "y210le", "xv30le", "p012le", "y216le",
            "xv48le", "y212le", "xv36le", "pal8", "bgra",
        ];
        for (entry, name) in SUPPORTED_FORMATS.iter().zip(names) {
            assert_eq!(av_pix_fmt_name(entry.pix_fmt), Some(name));
        }
    }

    #[test]
    fn atoi_matches_c_semantics() {
        assert_eq!(atoi("0"), 0);
        assert_eq!(atoi("1"), 1);
        assert_eq!(atoi("12abc"), 12);
        assert_eq!(atoi("abc"), 0);
        assert_eq!(atoi("  -3"), -3);
        assert_eq!(atoi("+7"), 7);
        assert_eq!(atoi(""), 0);
        assert_eq!(atoi("   "), 0);
        assert_eq!(atoi("-2147483648"), i32::MIN);
        // MSVC-CRT-like wrapping overflow (C UB).
        assert_eq!(atoi("4294967296"), 0);
    }

    #[test]
    fn surface_handle_roundtrip() {
        let h = 0x1234_5678_9abc_def0usize;
        let bytes = surface_handle_bytes(h);
        assert_eq!(bytes.len(), core::mem::size_of::<usize>());
        assert_eq!(decode_surface_handle(&bytes), Some(h));
        assert_eq!(decode_surface_handle(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode_surface_handle(&[]), None);
    }

    #[test]
    fn image_fill_pointers_offsets() {
        // yuv420p 64x48, linesizes [64, 32, 32, 0]:
        // sizes [3072, 768, 768, 0] -> offsets [0, 3072, 3840, 0], total 4608.
        let (offsets, total) = av_image_fill_pointers(
            crate::pixfmt::AV_PIX_FMT_YUV420P,
            48,
            &[64, 32, 32, 0],
        )
        .expect("yuv420p");
        assert_eq!(offsets, [0, 3072, 3840, 0]);
        assert_eq!(total, 4608);
        // pal8: sizes [w*h, 1024, 0, 0] -> offsets [0, w*h, 0, 0].
        let (offsets, total) =
            av_image_fill_pointers(AV_PIX_FMT_PAL8, 2, &[4, 0, 0, 0]).expect("pal8");
        assert_eq!(offsets, [0, 8, 0, 0]);
        assert_eq!(total, 8 + 1024);
        // HWACCEL formats are rejected (C returns AVERROR(EINVAL)).
        assert!(av_image_fill_pointers(AV_PIX_FMT_DXVA2_VLD, 48, &[64, 0, 0, 0]).is_err());
        // Invalid format.
        assert!(av_image_fill_pointers(9999, 48, &[64, 0, 0, 0]).is_err());
    }

    #[test]
    fn image_copy2_plane_copy() {
        // 2x2 rgb24: dst 8-byte linesize, src 6-byte linesize.
        let src = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut dst = vec![0u8; 16];
        let mut empty_dst = vec![0u8; 0];
        let empty_src = vec![0u8; 0];
        {
            let mut dst_data: [&mut [u8]; 4] =
                [&mut dst, &mut empty_dst, &mut [], &mut []];
            let src_data: [&[u8]; 4] = [&src, &empty_src, &[], &[]];
            av_image_copy2(
                dst_data,
                [8, 0, 0, 0],
                src_data,
                [6, 0, 0, 0],
                crate::pixfmt::AV_PIX_FMT_RGB24,
                2,
                2,
            );
        }
        assert_eq!(dst[..6], [1, 2, 3, 4, 5, 6]);
        assert_eq!(dst[8..14], [7, 8, 9, 10, 11, 12]);
        // Palette branch: 1024-byte palette copy.
        let mut dst_pal = vec![0u8; 4];
        let mut dst_palette = vec![0u8; 1024];
        let src_luma = vec![0u8; 4];
        let src_pal = vec![7u8; 1024];
        {
            let mut dst_data: [&mut [u8]; 4] =
                [&mut dst_pal, &mut dst_palette, &mut [], &mut []];
            let src_data: [&[u8]; 4] = [&src_luma, &src_pal, &[], &[]];
            av_image_copy2(
                dst_data,
                [4, 0, 0, 0],
                src_data,
                [4, 0, 0, 0],
                AV_PIX_FMT_PAL8,
                4,
                1,
            );
        }
        assert_eq!(dst_palette[..], src_pal[..]);
    }

    #[test]
    fn frames_ctx_default_and_adopt_pool() {
        let ctx = AVHWFramesContext::default();
        assert_eq!(ctx.format, AV_PIX_FMT_NONE);
        assert_eq!(ctx.sw_format, AV_PIX_FMT_NONE);
        assert!(ctx.pool.is_none());
        assert!(ctx.pool_internal.is_none());
    }
}
