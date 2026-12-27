//! Oracle test for `rustmpeg_util::hwcontext_d3d12va` — the port of
//! `libavutil/hwcontext_d3d12va.c` (FFmpeg release/9.1).
//!
//! # Fixtures
//!
//! The embedded fixture (`fixtures/d3d12va_oracle.hex`) holds raw video
//! frames generated at dev time by the system **ffmpeg 9.1** differential
//! oracle (Gyan full build, `--enable-d3d12va`):
//!
//! ```text
//! ffmpeg -f lavfi -i 'testsrc=size=64x48:rate=1' -frames:v 1 -pix_fmt nv12  -f rawvideo
//! ffmpeg -f lavfi -i 'testsrc=size=66x50:rate=1' -frames:v 1 -pix_fmt nv12  -f rawvideo
//! ffmpeg -f lavfi -i 'testsrc=size=64x48:rate=1' -frames:v 1 -pix_fmt p010le -f rawvideo
//! ffmpeg -f lavfi -i 'testsrc=size=64x48:rate=1' -frames:v 1 -pix_fmt p012le -f rawvideo
//! ```
//!
//! Each fixture is round-tripped through the software D3D12 model
//! (software frame -> `d3d12va_transfer_data` upload -> hardware frame ->
//! `d3d12va_transfer_data` download -> software frame).  The D3D12 staging
//! path is a pure copy, so the downloaded bytes must equal the ffmpeg-produced
//! input exactly.  A second test inspects the staging buffer layout directly
//! (Y plane at offset 0, UV plane at `luma_component_size`, both at the
//! 256-byte `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` pitch).
//!
//! # CLI oracle
//!
//! System `ffmpeg -pix_fmts` (the `d3d12`/`nv12`/`p010le`/`p012le` entries
//! and their flags) and `ffmpeg -hwaccels` (the `d3d12va` method) are checked
//! when a system ffmpeg is found on `PATH`.  Cargo prepends the workspace
//! `target/debug` to `PATH`, so candidates whose `-version` mentions
//! "rustmpeg" are skipped.  The CLI checks skip themselves when no system
//! ffmpeg is present.
//!
//! # Numeric constants
//!
//! The `DXGI_FORMAT_*` / `D3D12_*` / `AV_PIX_FMT_*` values are verified
//! against the Windows SDK 10.0.16299.0 headers and FFmpeg release/9.1
//! `pixfmt.h` / `hwcontext.h` (the enum order is dense; the crate's
//! `pixfmt` oracle test independently verifies the `AV_PIX_FMT_*` ids).

use std::any::Any;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use rustmpeg_util::error::averror;
use rustmpeg_util::frame::{AVBuffer, AVFrame};
use rustmpeg_util::hwcontext_d3d12va::d3d12va_frame_flags;
use rustmpeg_util::hwcontext_d3d12va::hwdevice_type;
use rustmpeg_util::hwcontext_d3d12va::hwframe_transfer_direction;
use rustmpeg_util::hwcontext_d3d12va::software::SoftwareResource;
use rustmpeg_util::hwcontext_d3d12va::software::{
    full_format_support, software_fn_table, SoftwareDevice, SoftwareFence, SoftwareCommandQueue,
};
use rustmpeg_util::hwcontext_d3d12va::{
    d3d12va_default_lock, d3d12va_default_unlock, d3d12va_device_create, d3d12va_device_init,
    d3d12va_device_uninit, d3d12va_fence_completion, d3d12va_frames_ctx_wire_pool,
    d3d12va_frames_get_constraints, d3d12va_frames_init, d3d12va_frames_uninit, d3d12va_get_buffer,
    d3d12va_transfer_data, d3d12va_transfer_get_formats, d3d12va_wait_queue_idle,
    AVHWDeviceContext, AVHWFramesConstraints, AVHWFramesContext, AVD3D12VAFrameRef,
    AVD3D12VASyncContext, D3D12Event, D3D12VALockCtx, FF_HWCONTEXT_TYPE_D3D12VA, ID3D12CommandQueue,
    ID3D12Fence, SUPPORTED_FORMATS, AV_PIX_FMT_D3D12, AV_PIX_FMT_P012,
};
use rustmpeg_util::opt::{av_dict_set, AVDictionary};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_P010LE, AV_PIX_FMT_YUV444P,
};

/// `AVERROR(ENOMEM)`.
const ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
const EINVAL: i32 = averror(22);
/// `AVERROR_UNKNOWN`.
const AVERROR_UNKNOWN: i32 = averror(0x534E554E_u32 as i32);

// ---------------------------------------------------------------------------
// Embedded ffmpeg-9.1 fixtures
// ---------------------------------------------------------------------------

/// The ffmpeg-9.1-generated raw frames, hex-encoded
/// (`fixtures/d3d12va_oracle.hex`).
const ORACLE: &str = include_str!("fixtures/d3d12va_oracle.hex");

#[derive(Debug, Clone)]
struct Fixture {
    name: String,
    width: u32,
    height: u32,
    pix_fmt: String,
    bytes: Vec<u8>,
}

fn hex_decode(hex: &str) -> Vec<u8> {
    assert!(hex.len() % 2 == 0, "odd hex length");
    (0..hex.len() / 2)
        .map(|i| {
            u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)
                .unwrap_or_else(|_| panic!("bad hex at {i}: {}", &hex[2 * i..2 * i + 2]))
        })
        .collect()
}

fn fixtures() -> Vec<Fixture> {
    ORACLE
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut it = l.split_whitespace();
            let name = it.next().unwrap().to_string();
            let dim = it.next().unwrap();
            let (w, h) = dim.split_once('x').unwrap();
            let pix_fmt = it.next().unwrap().to_string();
            let hex = it.next().unwrap();
            assert!(it.next().is_none(), "malformed fixture line: {l}");
            Fixture {
                name,
                width: w.parse().unwrap(),
                height: h.parse().unwrap(),
                pix_fmt,
                bytes: hex_decode(hex),
            }
        })
        .collect()
}

fn fixture_pix_fmt(f: &Fixture) -> i32 {
    match f.pix_fmt.as_str() {
        "nv12" => AV_PIX_FMT_NV12,
        "p010le" => AV_PIX_FMT_P010LE,
        "p012le" => AV_PIX_FMT_P012,
        other => panic!("unknown fixture pix_fmt {other}"),
    }
}

/// Bytes per pixel row of the fixture's software layout.
fn fixture_linesize(f: &Fixture) -> i32 {
    let bpp = if fixture_pix_fmt(f) == AV_PIX_FMT_NV12 {
        1
    } else {
        2
    };
    f.width as i32 * bpp
}

// ---------------------------------------------------------------------------
// Model helpers
// ---------------------------------------------------------------------------

/// A fully-initialized software device context (device + lock + QI).
fn make_device() -> Arc<AVHWDeviceContext> {
    let device = SoftwareDevice::new(full_format_support());
    let mut ctx = AVHWDeviceContext::default();
    ctx.hwctx.device = Some(device);
    ctx.hwctx.lock_ctx = Some(Box::new(D3D12VALockCtx::new()));
    ctx.hwctx.lock = Some(d3d12va_default_lock);
    ctx.hwctx.unlock = Some(d3d12va_default_unlock);
    Arc::new(ctx)
}

/// A frames context over `device` for `sw_format` at `w`x`h`.
fn make_frames(
    device: &Arc<AVHWDeviceContext>,
    sw_format: i32,
    w: i32,
    h: i32,
    pool_size: i32,
) -> AVHWFramesContext {
    let mut ctx = AVHWFramesContext::default();
    ctx.device_ctx = Some(device.clone());
    ctx.format = AV_PIX_FMT_D3D12;
    ctx.sw_format = sw_format;
    ctx.width = w;
    ctx.height = h;
    ctx.initial_pool_size = pool_size;
    ctx
}

/// A software frame wrapping `bytes` (tight layout, one buffer).
fn sw_frame(pix_fmt: i32, w: u32, h: u32, linesize0: i32, bytes: &[u8]) -> AVFrame {
    let mut frame = AVFrame::new();
    frame.format = pix_fmt;
    frame.width = w as i32;
    frame.height = h as i32;
    frame.buf[0] = Some(AVBuffer::from_bytes(bytes));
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
    frame
}

/// A zeroed software frame of the same geometry.  The buffer is exactly the
/// 4:2:0 plane size (Y + UV), matching the fixture length.
fn zero_frame(pix_fmt: i32, w: u32, h: u32, linesize0: i32) -> AVFrame {
    let ls = linesize0 as usize;
    let size = ls
        .saturating_mul(h as usize)
        .saturating_add(ls.saturating_mul((h as usize + 1) / 2));
    sw_frame(pix_fmt, w, h, linesize0, &vec![0u8; size])
}

/// Upload `src` into a fresh hardware frame and download it back.
fn roundtrip(ctx: &mut AVHWFramesContext, src: &AVFrame) -> AVFrame {
    let mut hw_frame = AVFrame::new();
    assert_eq!(d3d12va_get_buffer(ctx, &mut hw_frame), 0, "get_buffer");
    assert_eq!(
        d3d12va_transfer_data(ctx, &mut hw_frame, src),
        0,
        "upload failed"
    );
    let mut dst = zero_frame(src.format, src.width as u32, src.height as u32, src.linesize[0]);
    assert_eq!(
        d3d12va_transfer_data(ctx, &mut dst, &hw_frame),
        0,
        "download failed"
    );
    dst
}

// ---------------------------------------------------------------------------
// Constants / tables
// ---------------------------------------------------------------------------

#[test]
fn constants_match_windows_sdk() {
    use rustmpeg_util::hwcontext_d3d12va as d;

    // dxgiformat.h (Windows SDK 10.0.16299.0)
    assert_eq!(d::DXGI_FORMAT_UNKNOWN, 0);
    assert_eq!(d::DXGI_FORMAT_R16G16_UNORM, 0x23);
    assert_eq!(d::DXGI_FORMAT_R8G8_UNORM, 0x31);
    assert_eq!(d::DXGI_FORMAT_R16_UNORM, 0x38);
    assert_eq!(d::DXGI_FORMAT_R8_UNORM, 0x3D);
    assert_eq!(d::DXGI_FORMAT_NV12, 103);
    assert_eq!(d::DXGI_FORMAT_P010, 104);
    assert_eq!(d::DXGI_FORMAT_P016, 105);
    // d3d12.h
    assert_eq!(d::D3D12_HEAP_TYPE_DEFAULT, 1);
    assert_eq!(d::D3D12_HEAP_TYPE_UPLOAD, 2);
    assert_eq!(d::D3D12_HEAP_TYPE_READBACK, 3);
    assert_eq!(d::D3D12_HEAP_TYPE_CUSTOM, 4);
    assert_eq!(d::D3D12_HEAP_FLAG_NONE, 0);
    assert_eq!(d::D3D12_HEAP_FLAG_SHARED, 0x1);
    assert_eq!(d::D3D12_RESOURCE_FLAG_NONE, 0);
    assert_eq!(d::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 0x1);
    assert_eq!(d::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 0x4);
    assert_eq!(d::D3D12_RESOURCE_DIMENSION_UNKNOWN, 0);
    assert_eq!(d::D3D12_RESOURCE_DIMENSION_BUFFER, 1);
    assert_eq!(d::D3D12_RESOURCE_DIMENSION_TEXTURE2D, 3);
    assert_eq!(d::D3D12_TEXTURE_LAYOUT_UNKNOWN, 0);
    assert_eq!(d::D3D12_TEXTURE_LAYOUT_ROW_MAJOR, 1);
    assert_eq!(d::D3D12_RESOURCE_STATE_COMMON, 0);
    assert_eq!(d::D3D12_RESOURCE_STATE_COPY_DEST, 0x400);
    assert_eq!(d::D3D12_RESOURCE_STATE_COPY_SOURCE, 0x800);
    assert_eq!(d::D3D12_RESOURCE_STATE_GENERIC_READ, 0xAC3);
    assert_eq!(d::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, 0);
    assert_eq!(d::D3D12_RESOURCE_BARRIER_FLAG_NONE, 0);
    assert_eq!(d::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0xFFFF_FFFF);
    assert_eq!(d::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, 0);
    assert_eq!(d::D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, 1);
    assert_eq!(d::D3D12_COMMAND_LIST_TYPE_DIRECT, 0);
    assert_eq!(d::D3D12_COMMAND_LIST_TYPE_BUNDLE, 1);
    assert_eq!(d::D3D12_COMMAND_LIST_TYPE_COMPUTE, 2);
    assert_eq!(d::D3D12_COMMAND_LIST_TYPE_COPY, 3);
    assert_eq!(d::D3D12_COMMAND_QUEUE_FLAG_NONE, 0);
    assert_eq!(d::D3D12_FENCE_FLAG_NONE, 0);
    assert_eq!(d::D3D12_FEATURE_D3D12_OPTIONS, 0);
    assert_eq!(d::D3D12_FEATURE_FORMAT_SUPPORT, 3);
    assert_eq!(d::D3D12_FORMAT_SUPPORT1_TEXTURE2D, 0x20);
    assert_eq!(d::D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, 256);
    assert_eq!(d::D3D_FEATURE_LEVEL_12_0, 0xC000);
    assert_eq!(d::DXGI_CREATE_FACTORY_DEBUG, 0x1);
    // HRESULT helpers
    assert!(d::succeeded(0));
    assert!(d::succeeded(1));
    assert!(!d::succeeded(-1));
    assert!(d::failed(-1));
    assert!(!d::failed(0));
    assert_eq!(d::S_OK, 0);
    assert_eq!(d::E_FAIL, 0x8000_4005u32 as i32);
    assert_eq!(d::E_POINTER, 0x8000_4003u32 as i32);
    assert_eq!(d::E_OUTOFMEMORY, 0x8007_000Eu32 as i32);
    assert_eq!(d::E_INVALIDARG, 0x8007_0057u32 as i32);
    assert_eq!(d::DXGI_ERROR_NOT_FOUND, 0x887A_0002u32 as i32);
}

#[test]
fn supported_formats_table() {
    // The exact upstream table (3 entries, order matters).
    let expected: &[(u32, i32)] = &[
        (103, AV_PIX_FMT_NV12),
        (104, AV_PIX_FMT_P010LE),
        (105, AV_PIX_FMT_P012),
    ];
    assert_eq!(SUPPORTED_FORMATS, expected);
}

#[test]
fn pix_fmt_values_match_pixfmt_h() {
    // pixfmt.h enum order (release/9.1); the crate's pixfmt oracle test
    // independently verifies these ids against av_pix_fmt_descriptors[].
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

// ---------------------------------------------------------------------------
// Constraints / frames_init / get_buffer
// ---------------------------------------------------------------------------

#[test]
fn frames_get_constraints_full_support() {
    let mut device = AVHWDeviceContext::default();
    device.hwctx.device = Some(SoftwareDevice::new(full_format_support()));
    let mut constraints = AVHWFramesConstraints::default();
    let ret = d3d12va_frames_get_constraints(&mut device, None, &mut constraints);
    assert_eq!(ret, 0);
    let sw = constraints.valid_sw_formats.as_ref().unwrap();
    assert_eq!(sw.len(), SUPPORTED_FORMATS.len() + 1);
    for (i, &(_, pix)) in SUPPORTED_FORMATS.iter().enumerate() {
        assert_eq!(sw[i], pix);
    }
    assert_eq!(sw[SUPPORTED_FORMATS.len()], AV_PIX_FMT_NONE);
    let hw = constraints.valid_hw_formats.as_ref().unwrap();
    assert_eq!(hw, &[AV_PIX_FMT_D3D12, AV_PIX_FMT_NONE]);
    // The C struct is zero-initialized by the generic layer; D3D12VA does
    // not set the min/max dimensions.
    assert_eq!(constraints.min_width, 0);
    assert_eq!(constraints.max_width, 0);
}

#[test]
fn frames_get_constraints_partial_support() {
    let mut device = AVHWDeviceContext::default();
    device.hwctx.device = Some(SoftwareDevice::new(Default::default()));
    let mut constraints = AVHWFramesConstraints::default();
    let ret = d3d12va_frames_get_constraints(&mut device, None, &mut constraints);
    assert_eq!(ret, 0);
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
fn frames_init_format_selection() {
    let device = make_device();
    for (sw, d3d) in [
        (AV_PIX_FMT_NV12, 103u32),
        (AV_PIX_FMT_P010LE, 104),
        (AV_PIX_FMT_P012, 105),
    ] {
        let mut ctx = make_frames(&device, sw, 64, 48, 0);
        assert_eq!(d3d12va_frames_init(&mut ctx), 0, "sw_format {sw}");
        let hwctx = ctx.hwctx.lock().unwrap();
        assert_eq!(hwctx.p.format, d3d, "sw_format {sw}");
        assert_eq!(hwctx.p.resource_flags, 0);
        assert_eq!(hwctx.p.heap_flags, 0);
    }
    // Unsupported format.
    let mut ctx = make_frames(&device, AV_PIX_FMT_YUV444P, 64, 48, 0);
    assert_eq!(d3d12va_frames_init(&mut ctx), EINVAL);
}

#[test]
fn frames_init_incompatible_user_format_overridden() {
    let device = make_device();
    let mut ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 0);
    {
        let mut hwctx = ctx.hwctx.lock().unwrap();
        hwctx.p.format = 104; // user-provided DXGI_FORMAT_P010, incompatible
    }
    assert_eq!(d3d12va_frames_init(&mut ctx), 0);
    let hwctx = ctx.hwctx.lock().unwrap();
    assert_eq!(hwctx.p.format, 103);
}

#[test]
fn frames_init_resource_heap_flags_merge() {
    let device = make_device();
    let mut ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 0);
    {
        let mut device = AVHWDeviceContext::default();
        device.hwctx.device = Some(SoftwareDevice::new(full_format_support()));
        device.hwctx.resource_flags = 0x4; // ALLOW_UNORDERED_ACCESS
        device.hwctx.heap_flags = 0x1; // SHARED
        let mut c = make_frames(&Arc::new(device), AV_PIX_FMT_NV12, 64, 48, 0);
        assert_eq!(d3d12va_frames_init(&mut c), 0);
        let hwctx = c.hwctx.lock().unwrap();
        assert_eq!(hwctx.p.resource_flags, 0x4);
        assert_eq!(hwctx.p.heap_flags, 0x1);
    }
    let _ = &mut ctx;
}

#[test]
fn frames_init_texture_array() {
    let device = make_device();
    let mut ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 4);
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
    assert_eq!(desc.format, 103);
    assert_eq!(desc.width, 64);
    assert_eq!(desc.height, 48);
    // 2 planes x 4 slices = 8 subresources (D3D12CalcSubresource order).
    assert_eq!(tex.plane_count(), 8);
}

#[test]
fn frames_uninit_releases() {
    let device = make_device();
    let mut ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 2);
    {
        let mut hwctx = ctx.hwctx.lock().unwrap();
        hwctx.p.flags = d3d12va_frame_flags::TEXTURE_ARRAY;
    }
    assert_eq!(d3d12va_frames_init(&mut ctx), 0);
    d3d12va_frames_ctx_wire_pool(&mut ctx);
    let mut frame = AVFrame::new();
    assert_eq!(d3d12va_get_buffer(&mut ctx, &mut frame), 0);
    // Force helper-object creation (staging buffer + command queue).
    let src = sw_frame(AV_PIX_FMT_NV12, 64, 48, 64, &vec![0x5A; 64 * 48 * 3 / 2]);
    assert_eq!(d3d12va_transfer_data(&mut ctx, &mut frame, &src), 0);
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
fn get_buffer_fields() {
    let device = make_device();
    let mut ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 0);
    assert_eq!(d3d12va_frames_init(&mut ctx), 0);
    d3d12va_frames_ctx_wire_pool(&mut ctx);
    assert!(ctx.pool.is_some());

    let mut frame = AVFrame::new();
    assert_eq!(d3d12va_get_buffer(&mut ctx, &mut frame), 0);
    assert_eq!(frame.format, AV_PIX_FMT_D3D12);
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);
    assert!(frame.buf[0].is_some());
    // linesize = FFALIGN(64, 256) = 256 for both planes (NV12).
    assert_eq!(frame.linesize[0], 256);
    assert_eq!(frame.linesize[1], 256);
    assert_eq!(frame.data_offset, [0; 8]);
    {
        let desc = &frame.opaque.get::<AVD3D12VAFrameRef>().expect("frame").desc;
        assert!(desc.texture.is_some());
        assert_eq!(desc.subresource_index, 0);
        assert_eq!(desc.flags, d3d12va_frame_flags::NONE);
        assert!(desc.sync_ctx.fence.is_some());
        assert!(desc.sync_ctx.event.is_some());
        assert_eq!(desc.sync_ctx.fence_value, 0);
    }
    // hw_frames_ctx carries the context id (C pointer identity).
    {
        let b = frame.hw_frames_ctx.as_ref().unwrap();
        let mut a = [0u8; 8];
        a.copy_from_slice(&b.as_slice()[..8]);
        assert_eq!(u64::from_le_bytes(a), ctx.id);
    }
    {
        // Upstream only increments nb_surfaces_used in texture-array mode.
        let hwctx = ctx.hwctx.lock().unwrap();
        assert_eq!(hwctx.nb_surfaces_used, 0);
    }

    // P010: linesize = FFALIGN(128, 256) = 256.
    let mut ctx = make_frames(&device, AV_PIX_FMT_P010LE, 64, 48, 0);
    assert_eq!(d3d12va_frames_init(&mut ctx), 0);
    d3d12va_frames_ctx_wire_pool(&mut ctx);
    let mut frame = AVFrame::new();
    assert_eq!(d3d12va_get_buffer(&mut ctx, &mut frame), 0);
    assert_eq!(frame.linesize[0], 256);
}

#[test]
fn static_pool_exhaustion() {
    let device = make_device();
    let mut ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 2);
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
    let device = make_device();
    let mut ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 0);
    assert_eq!(d3d12va_frames_init(&mut ctx), 0);
    let mut formats = None;
    assert_eq!(
        d3d12va_transfer_get_formats(
            &mut ctx,
            hwframe_transfer_direction::FROM,
            &mut formats
        ),
        0
    );
    assert_eq!(
        formats.as_deref(),
        Some(&[AV_PIX_FMT_NV12, AV_PIX_FMT_NONE][..])
    );

    let mut ctx = make_frames(&device, AV_PIX_FMT_P012, 64, 48, 0);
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

// ---------------------------------------------------------------------------
// Transfer round trips against the ffmpeg-9.1 fixtures
// ---------------------------------------------------------------------------

#[test]
fn transfer_data_roundtrip_fixtures() {
    let fixtures = fixtures();
    assert_eq!(fixtures.len(), 4, "one fixture per generated raw frame");
    let device = make_device();
    for f in &fixtures {
        let pix_fmt = fixture_pix_fmt(f);
        let ls = fixture_linesize(f);
        let ctx = &mut make_frames(&device, pix_fmt, f.width as i32, f.height as i32, 2);
        assert_eq!(d3d12va_frames_init(ctx), 0, "{}", f.name);
        d3d12va_frames_ctx_wire_pool(ctx);

        let src = sw_frame(pix_fmt, f.width, f.height, ls, &f.bytes);
        let dst = roundtrip(ctx, &src);
        assert_eq!(
            dst.buf[0].as_ref().unwrap().as_slice(),
            f.bytes,
            "round trip of {} ({}x{} {})",
            f.name,
            f.width,
            f.height,
            f.pix_fmt
        );
    }
}

#[test]
fn transfer_data_staging_layout() {
    // Inspect the staging buffer directly after a download: the Y plane lives
    // at offset 0 and the UV plane at luma_component_size, both at the
    // 256-byte D3D12_TEXTURE_DATA_PITCH_ALIGNMENT pitch.
    let f = fixtures()
        .into_iter()
        .find(|f| f.name == "nv12_64x48")
        .unwrap();
    let device = make_device();
    let mut ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 2);
    assert_eq!(d3d12va_frames_init(&mut ctx), 0);
    d3d12va_frames_ctx_wire_pool(&mut ctx);

    let src = sw_frame(AV_PIX_FMT_NV12, 64, 48, 64, &f.bytes);
    let mut hw_frame = AVFrame::new();
    assert_eq!(d3d12va_get_buffer(&mut ctx, &mut hw_frame), 0);
    assert_eq!(d3d12va_transfer_data(&mut ctx, &mut hw_frame, &src), 0);
    let mut dst = zero_frame(AV_PIX_FMT_NV12, 64, 48, 64);
    assert_eq!(d3d12va_transfer_data(&mut ctx, &mut dst, &hw_frame), 0);

    let hwctx = ctx.hwctx.lock().unwrap();
    // luma_component_size = FFALIGN(64, 256) * 48 = 256 * 48.
    assert_eq!(hwctx.luma_component_size, 256 * 48);
    let staging = hwctx.staging_download_buffer.as_ref().unwrap();
    let res = staging
        .as_any()
        .downcast_ref::<SoftwareResource>()
        .unwrap();
    let desc = res.desc();
    assert_eq!(desc.dimension, 1); // D3D12_RESOURCE_DIMENSION_BUFFER
    assert_eq!(desc.format, 0); // DXGI_FORMAT_UNKNOWN
    assert_eq!(desc.width as usize, 256 * 48 + 256 * 24);
    let buf = res.buffer().unwrap();
    let data = buf.lock().unwrap();
    assert_eq!(data.len(), 256 * 48 + 256 * 24);
    // Y plane: 48 rows at pitch 256, 64 meaningful bytes each.
    for y in 0..48 {
        let row = &data[y * 256..y * 256 + 64];
        assert_eq!(row, &f.bytes[y * 64..(y + 1) * 64], "Y row {y}");
        assert!(
            data[y * 256 + 64..(y + 1) * 256].iter().all(|&b| b == 0),
            "Y row {y} padding"
        );
    }
    // UV plane: 24 rows at pitch 256 starting at luma_component_size.
    for y in 0..24 {
        let row = &data[256 * 48 + y * 256..256 * 48 + y * 256 + 64];
        assert_eq!(
            row,
            &f.bytes[64 * 48 + y * 64..64 * 48 + (y + 1) * 64],
            "UV row {y}"
        );
    }
}

#[test]
fn transfer_data_wrong_context_or_format() {
    let device = make_device();
    let mut ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 2);
    assert_eq!(d3d12va_frames_init(&mut ctx), 0);
    d3d12va_frames_ctx_wire_pool(&mut ctx);
    let mut hw_frame = AVFrame::new();
    assert_eq!(d3d12va_get_buffer(&mut ctx, &mut hw_frame), 0);

    // other->format != ctx->sw_format
    let mut bad = sw_frame(AV_PIX_FMT_NV12, 64, 48, 64, &vec![0u8; 64 * 48 * 3 / 2]);
    bad.format = AV_PIX_FMT_YUV444P;
    let mut dst = AVFrame::new();
    assert_eq!(d3d12va_transfer_data(&mut ctx, &mut dst, &bad), EINVAL);

    // frame->hw_frames_ctx mismatch (a frame from another context)
    let mut other_ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 2);
    assert_eq!(d3d12va_frames_init(&mut other_ctx), 0);
    d3d12va_frames_ctx_wire_pool(&mut other_ctx);
    let mut other_frame = AVFrame::new();
    assert_eq!(d3d12va_get_buffer(&mut other_ctx, &mut other_frame), 0);
    let mut dst = AVFrame::new();
    assert_eq!(
        d3d12va_transfer_data(&mut ctx, &mut dst, &other_frame),
        EINVAL
    );
}

// ---------------------------------------------------------------------------
// Device lifecycle
// ---------------------------------------------------------------------------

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

/// The function-table statics are process-global; serialize the tests that
/// install them.
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn install_software_functions() {
    let _ = rustmpeg_util::hwcontext_d3d12va::set_d3d12_functions(software_fn_table(
        full_format_support(),
    ));
}

#[test]
fn device_create_options() {
    let _g = lock();
    install_software_functions();

    let mut ctx = AVHWDeviceContext::default();
    let mut opts: Option<AVDictionary> = None;
    av_dict_set(&mut opts, Some("UAV"), Some("1"), 0);
    av_dict_set(&mut opts, Some("RTV"), Some("1"), 0);
    av_dict_set(&mut opts, Some("SHARED"), Some("1"), 0);
    let ret = d3d12va_device_create(&mut ctx, None, opts.as_ref(), 0);
    assert_eq!(ret, 0);
    assert!(ctx.hwctx.device.is_some());
    assert_eq!(
        ctx.hwctx.resource_flags,
        0x4 | 0x1, // ALLOW_UNORDERED_ACCESS | ALLOW_RENDER_TARGET
    );
    assert_eq!(ctx.hwctx.heap_flags, 0x1); // SHARED
    assert!(ctx.free.is_some());
}

#[test]
fn device_create_debug_flag() {
    let _g = lock();
    install_software_functions();

    let mut ctx = AVHWDeviceContext::default();
    let mut opts: Option<AVDictionary> = None;
    av_dict_set(&mut opts, Some("debug"), Some("1"), 0);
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
    // The FnTable is process-global and installed by the other tests; run the
    // "not loaded" check in a fresh subprocess so it is deterministic.
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(exe)
        .args([
            "--exact",
            "device_create_no_functions_subprocess",
            "--nocapture",
        ])
        .env("RUSTMPEG_D3D12VA_SUBPROCESS", "1")
        .output()
        .expect("spawn self");
    assert!(
        out.status.success(),
        "subprocess failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn device_create_no_functions_subprocess() {
    if std::env::var_os("RUSTMPEG_D3D12VA_SUBPROCESS").is_none() {
        eprintln!("skipping: subprocess-only test");
        return;
    }
    // Fresh process: no FnTable installed -> the C "Failed to load D3D12
    // library or its functions" path.
    let mut ctx = AVHWDeviceContext::default();
    assert_eq!(d3d12va_device_create(&mut ctx, None, None, 0), AVERROR_UNKNOWN);
    assert!(ctx.hwctx.device.is_none());
}

// ---------------------------------------------------------------------------
// Fence / event sync
// ---------------------------------------------------------------------------

#[test]
fn fence_completion_up_to_date() {
    let fence = Arc::new(SoftwareFence::new(5));
    let event = Arc::new(D3D12Event::new());
    let sync = AVD3D12VASyncContext {
        fence: Some(fence),
        event: Some(event.clone()),
        fence_value: 5,
    };
    assert_eq!(d3d12va_fence_completion(&sync), 0);
    // The fence is already at the value: no wait.
    assert!(!event.was_waited());
}

#[test]
fn fence_completion_waits_when_behind() {
    // A fence whose completed value is behind the sync value takes the
    // SetEventOnCompletion + WaitForSingleObjectEx path.
    struct LazyFence {
        completed: u64,
        set_calls: std::sync::atomic::AtomicU64,
    }
    impl rustmpeg_util::hwcontext_d3d12va::ID3D12Fence for LazyFence {
        fn get_completed_value(&self) -> u64 {
            self.completed
        }
        fn set_event_on_completion(
            &self,
            _value: u64,
            event: &Arc<D3D12Event>,
        ) -> Result<(), i32> {
            self.set_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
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
        set_calls: std::sync::atomic::AtomicU64::new(0),
    });
    let sync = AVD3D12VASyncContext {
        fence: Some(fence.clone()),
        event: Some(event.clone()),
        fence_value: 7,
    };
    assert_eq!(d3d12va_fence_completion(&sync), 0);
    assert!(event.was_waited());
    assert_eq!(fence.set_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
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

// ---------------------------------------------------------------------------
// imgutils helpers (exercised through the public transfer path)
// ---------------------------------------------------------------------------

#[test]
fn transfer_data_uses_frame_width_for_staging() {
    // The C code computes the staging linesizes from frame->width (the
    // hardware frame), not ctx->width; luma_component_size uses ctx->width.
    let device = make_device();
    let mut ctx = make_frames(&device, AV_PIX_FMT_NV12, 64, 48, 0);
    assert_eq!(d3d12va_frames_init(&mut ctx), 0);
    d3d12va_frames_ctx_wire_pool(&mut ctx);
    let mut hw_frame = AVFrame::new();
    assert_eq!(d3d12va_get_buffer(&mut ctx, &mut hw_frame), 0);
    let src = sw_frame(AV_PIX_FMT_NV12, 64, 48, 64, &vec![0x33; 64 * 48 * 3 / 2]);
    assert_eq!(d3d12va_transfer_data(&mut ctx, &mut hw_frame, &src), 0);
    // luma_component_size = FFALIGN(ctx->width, 256) * ctx->height (set by
    // the lazily-created helper objects).
    let hwctx = ctx.hwctx.lock().unwrap();
    assert_eq!(hwctx.luma_component_size, 256 * 48);
    // The staging pitch is FFALIGN(frame->width, 256) = 256.
    let staging = hwctx.staging_upload_buffer.as_ref().unwrap();
    let res = staging.as_any().downcast_ref::<SoftwareResource>().unwrap();
    assert_eq!(res.desc().width as usize, 256 * 48 + 256 * 24);
}

// ---------------------------------------------------------------------------
// System ffmpeg CLI oracle (skipped when no system ffmpeg is on PATH)
// ---------------------------------------------------------------------------

fn version_text(bin: &PathBuf) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.contains("version").then_some(text)
}

/// Locate a system FFmpeg tool.  Cargo prepends the workspace `target/debug`
/// to `PATH`, so candidates whose `-version` mentions "rustmpeg" are skipped.
fn system_bin(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in [format!("{name}.exe"), name.to_string()] {
            let candidate = dir.join(&filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate)
                && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

#[test]
fn ffmpeg_pix_fmts_oracle() {
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let out = Command::new(&ffmpeg)
        .args(["-hide_banner", "-pix_fmts"])
        .output()
        .expect("spawn ffmpeg -pix_fmts");
    let text = String::from_utf8_lossy(&out.stdout);
    // Lines look like: "IO... nv12                   3             12      8-8-8"
    // and "..H.. d3d12                  0              0      0".
    let mut seen = std::collections::HashMap::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(flags) = it.next() else { continue };
        let Some(name) = it.next() else { continue };
        if flags.len() != 5 || !flags.chars().all(|c| ".IOH".contains(c)) {
            continue;
        }
        let rest: Vec<&str> = it.collect();
        seen.insert(name.to_string(), (flags.to_string(), rest));
    }
    let d3d12 = seen.get("d3d12").expect("d3d12 in ffmpeg -pix_fmts");
    assert_eq!(d3d12.0, "..H..", "d3d12 is a hardware-accelerated format");
    let nv12 = seen.get("nv12").expect("nv12 in ffmpeg -pix_fmts");
    assert_eq!(nv12.0, "IO...", "nv12 is input+output");
    let p010 = seen.get("p010le").expect("p010le in ffmpeg -pix_fmts");
    assert_eq!(p010.0, "IO...");
    let p012 = seen.get("p012le").expect("p012le in ffmpeg -pix_fmts");
    assert_eq!(p012.0, "IO...");
    // The software formats the D3D12 backend maps to are the native-endian
    // LE variants (AV_PIX_FMT_NE on this host).
    assert!(
        seen.contains_key("p010be") && seen.contains_key("p012be"),
        "BE variants exist upstream; the backend uses the LE aliases"
    );
    eprintln!("ffmpeg -pix_fmts: d3d12={:?} nv12={:?} p010le={:?} p012le={:?}", d3d12.0, nv12.0, p010.0, p012.0);
}

#[test]
fn ffmpeg_hwaccels_oracle() {
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let out = Command::new(&ffmpeg)
        .args(["-hide_banner", "-hwaccels"])
        .output()
        .expect("spawn ffmpeg -hwaccels");
    let text = String::from_utf8_lossy(&out.stdout);
    let methods: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("Hardware acceleration"))
        .collect();
    assert!(!methods.is_empty(), "ffmpeg -hwaccels listed nothing");
    assert!(
        methods.contains(&"d3d12va"),
        "d3d12va must be a compiled-in hwaccel: {methods:?}"
    );
    // The enum discriminant is dense declaration order (hwcontext.h).
    assert_eq!(hwdevice_type::D3D12VA, 12);
    eprintln!("ffmpeg -hwaccels: {methods:?}");
}
