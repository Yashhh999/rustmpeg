//! Oracle test for `hwcontext_d3d11va` (the `libavutil/hwcontext_d3d11va.c`
//! port, FFmpeg release/9.1).
//!
//! # Vectors
//!
//! * **Embedded fixture** (`fixtures/d3d11va_nv12_64x64.hex`): a 64x64 NV12
//!   frame captured from real `ffmpeg 9.1` (Gyan full build, `--enable-d3d11va`)
//!   running `testsrc -> format=nv12 -> hwupload -> hwdownload` on the host's
//!   D3D11 device (WARP).  The software reference device in the port replays
//!   the same upload/download round-trip and must reproduce the fixture
//!   byte-for-byte (the transfer path is a lossless copy).
//! * **Embedded table** (`fixtures/d3d11va_supported_formats.txt`): the
//!   `supported_formats[]` table, cross-checked against the C source and the
//!   Windows SDK `dxgiformat.h` values.
//! * **Live ffmpeg differential** (when `ffmpeg` is on `PATH` and is not a
//!   rustmpeg build): the NV12 round-trip through `-init_hw_device d3d11va`
//!   must be byte-identical to the direct `format=nv12` path, and the
//!   `hwupload` format probe must accept exactly the table's formats.
//!
//! The live-ffmpeg tests skip themselves when no suitable binary is found
//! (the embedded-fixture tests always run).

use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use rustmpeg_util::frame::{AVBuffer as FrameBuffer, AVFrame};
use rustmpeg_util::hwcontext_d3d11va::software::{self, SoftwareDevice};
use rustmpeg_util::hwcontext_d3d11va::{
    d3d11va_default_lock, d3d11va_default_unlock, d3d11va_device_create, d3d11va_device_init,
    d3d11va_device_uninit, d3d11va_frames_ctx_wire_pool, d3d11va_frames_get_constraints,
    d3d11va_frames_init, d3d11va_get_buffer, d3d11va_transfer_data, d3d11va_transfer_get_formats,
    D3D11VALockCtx, AVHWDeviceContext, AVHWFramesConstraints, AVHWFramesContext, AV_PIX_FMT_D3D11,
    AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P, D3D11_BIND_RENDER_TARGET,
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_RESOURCE_MISC_SHARED,
    DXGI_FORMAT_420_OPAQUE, SUPPORTED_FORMATS,
};
use rustmpeg_util::opt::AVDictionary;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// The 64x64 NV12 round-trip fixture (6144 bytes) as hex.
const NV12_FIXTURE_HEX: &str = include_str!("fixtures/d3d11va_nv12_64x64.hex");
/// The supported_formats[] table fixture.
const TABLE_FIXTURE: &str = include_str!("fixtures/d3d11va_supported_formats.txt");

fn hex_decode(s: &str) -> Vec<u8> {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(s.len() % 2, 0, "hex fixture has odd length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex digit"))
        .collect()
}

fn nv12_fixture() -> Vec<u8> {
    let v = hex_decode(NV12_FIXTURE_HEX);
    assert_eq!(v.len(), 64 * 64 + 32 * 32 * 2, "NV12 64x64 fixture size");
    v
}

// ---------------------------------------------------------------------------
// Live ffmpeg discovery (walk PATH, skip rustmpeg builds)
// ---------------------------------------------------------------------------

/// Walk `PATH` for `name` (with the platform extensions), skipping any
/// binary whose `-version` mentions "rustmpeg".
fn find_tool(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let exts: &[&str] = if cfg!(windows) {
        &[".exe", ".bat", ".cmd", ""]
    } else {
        &[""]
    };
    for dir in std::env::split_paths(&path_var) {
        for ext in exts {
            let candidate = dir.join(format!("{name}{ext}"));
            if !candidate.is_file() {
                continue;
            }
            if let Ok(out) = Command::new(&candidate).arg("-version").output() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                let all = format!("{stdout}{stderr}").to_lowercase();
                if !all.contains("rustmpeg") {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn ffmpeg() -> Option<PathBuf> {
    find_tool("ffmpeg")
}

/// Run a command, returning (status, stdout, stderr).
fn run(cmd: &mut Command) -> (bool, String, String) {
    match cmd.output() {
        Ok(out) => (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ),
        Err(e) => (false, String::new(), format!("failed to spawn: {e}")),
    }
}

// ---------------------------------------------------------------------------
// Oracle: the supported_formats[] table
// ---------------------------------------------------------------------------

#[test]
fn supported_formats_table_oracle() {
    // The fixture is the C table: dxgi_format(hex) av_pix_fmt(dec) name.
    let rows: Vec<(u32, i32, &str)> = TABLE_FIXTURE
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut it = l.split_whitespace();
            let dxgi = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
            let pix: i32 = it.next().unwrap().parse().unwrap();
            let name = it.next().unwrap();
            (dxgi, pix, name)
        })
        .collect();
    assert_eq!(rows.len(), 16, "upstream table has 16 entries");
    assert_eq!(rows.len(), SUPPORTED_FORMATS.len());
    for (i, (dxgi, pix, name)) in rows.iter().enumerate() {
        let (d, p) = SUPPORTED_FORMATS[i];
        assert_eq!(d, *dxgi, "row {i} DXGI format");
        assert_eq!(p, *pix, "row {i} AV_PIX_FMT");
        // The AV pixel format name must match the fixture (crate pixfmt table).
        assert_eq!(
            rustmpeg_util::pixfmt::av_pix_fmt_name(p),
            Some(*name),
            "row {i} pixel format name"
        );
    }
    // The 12-bit AV formats reuse the 16-bit DXGI formats (upstream comment).
    assert_eq!(SUPPORTED_FORMATS[12].0, SUPPORTED_FORMATS[9].0);
    assert_eq!(SUPPORTED_FORMATS[13].0, SUPPORTED_FORMATS[10].0);
    assert_eq!(SUPPORTED_FORMATS[14].0, SUPPORTED_FORMATS[11].0);
    // The opaque format is the YUV420P placeholder.
    assert_eq!(SUPPORTED_FORMATS[15], (DXGI_FORMAT_420_OPAQUE, AV_PIX_FMT_YUV420P));
}

#[test]
fn dxgi_and_d3d11_constants_oracle() {
    // Values verified against the Windows SDK 10.0.26100.0 headers
    // (dxgiformat.h, d3d11.h, d3dcommon.h, dxgitype.h, winerror.h).
    use rustmpeg_util::hwcontext_d3d11va::*;
    assert_eq!(DXGI_FORMAT_R16G16B16A16_FLOAT, 10);
    assert_eq!(DXGI_FORMAT_R10G10B10A2_UNORM, 24);
    assert_eq!(DXGI_FORMAT_B8G8R8A8_UNORM, 87);
    assert_eq!(DXGI_FORMAT_AYUV, 100);
    assert_eq!(DXGI_FORMAT_Y410, 101);
    assert_eq!(DXGI_FORMAT_Y416, 102);
    assert_eq!(DXGI_FORMAT_NV12, 103);
    assert_eq!(DXGI_FORMAT_P010, 104);
    assert_eq!(DXGI_FORMAT_P016, 105);
    assert_eq!(DXGI_FORMAT_420_OPAQUE, 106);
    assert_eq!(DXGI_FORMAT_YUY2, 107);
    assert_eq!(DXGI_FORMAT_Y210, 108);
    assert_eq!(DXGI_FORMAT_Y216, 109);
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
    assert!(succeeded(0) && !succeeded(-1) && failed(-1) && !failed(0));
}

// ---------------------------------------------------------------------------
// Oracle: the software-device transfer round-trip vs the embedded fixture
// ---------------------------------------------------------------------------

/// Build a fully-initialized software device context + frames context for
/// `sw_format` at `w`x`h`.
fn software_frames_ctx(
    sw_format: i32,
    w: i32,
    h: i32,
    pool: i32,
) -> (AVHWFramesContext, Arc<AVHWDeviceContext>) {
    let (device, context) = SoftwareDevice::new(software::full_format_support(), 4);
    let mut dev_ctx = AVHWDeviceContext::default();
    dev_ctx.hwctx.device = Some(device);
    dev_ctx.hwctx.device_context = Some(context);
    // d3d11va_device_init would create the lock; wire it explicitly so the
    // transfer path exercises the default lock/unlock callbacks.
    dev_ctx.hwctx.lock_ctx = Some(Box::new(D3D11VALockCtx::new()));
    dev_ctx.hwctx.lock = Some(d3d11va_default_lock);
    dev_ctx.hwctx.unlock = Some(d3d11va_default_unlock);
    let dev_ctx = Arc::new(dev_ctx);

    let mut frames = AVHWFramesContext::default();
    frames.device_ctx = Some(dev_ctx.clone());
    frames.format = AV_PIX_FMT_D3D11;
    frames.sw_format = sw_format;
    frames.width = w;
    frames.height = h;
    frames.initial_pool_size = pool;
    assert_eq!(d3d11va_frames_init(&mut frames), 0);
    d3d11va_frames_ctx_wire_pool(&mut frames);
    (frames, dev_ctx)
}

fn nv12_frame(bytes: &[u8], w: i32, h: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_PIX_FMT_NV12;
    f.width = w;
    f.height = h;
    f.buf[0] = Some(FrameBuffer::from_bytes(bytes));
    f.linesize = [w, w, 0, 0, 0, 0, 0, 0];
    f.data_offset = [0, (w * h) as usize, 0, 0, 0, 0, 0, 0];
    f
}

#[test]
fn software_transfer_roundtrip_matches_fixture() {
    let fixture = nv12_fixture();
    let (mut frames, _dev) = software_frames_ctx(AV_PIX_FMT_NV12, 64, 64, 2);

    // Upload: software -> hardware.
    let src = nv12_frame(&fixture, 64, 64);
    let mut hw_frame = AVFrame::new();
    assert_eq!(d3d11va_get_buffer(&mut frames, &mut hw_frame), 0);
    assert_eq!(d3d11va_transfer_data(&mut frames, &mut hw_frame, &src), 0);

    // Download: hardware -> software, must reproduce the fixture exactly.
    let mut dst = AVFrame::new();
    dst.format = AV_PIX_FMT_NV12;
    dst.width = 64;
    dst.height = 64;
    dst.buf[0] = Some(FrameBuffer::new(fixture.len()));
    dst.linesize = [64, 64, 0, 0, 0, 0, 0, 0];
    dst.data_offset = [0, 64 * 64, 0, 0, 0, 0, 0, 0];
    assert_eq!(d3d11va_transfer_data(&mut frames, &mut dst, &hw_frame), 0);
    assert_eq!(dst.buf[0].as_ref().unwrap().as_slice(), &fixture[..]);

    // The fixture is the ffmpeg 9.1 d3d11va round-trip output; its MD5 is
    // 58C90F44351C0EDF712DE2129AEEBF66 (see the test docs).
    let md5 = rustmpeg_util::hashes::av_md5_digest(&fixture);
    assert_eq!(
        md5.iter().map(|b| format!("{b:02X}")).collect::<String>(),
        "58C90F44351C0EDF712DE2129AEEBF66"
    );
}

#[test]
fn software_transfer_p010_roundtrip() {
    // P010 (16-bit) round-trip: 64x64, Y 2 bytes/px + UV 2 bytes/px.
    let w = 64;
    let h = 64;
    let size = w * h * 2 + w * (h / 2) * 2;
    let src_bytes: Vec<u8> = (0..size as usize).map(|i| (i % 251) as u8).collect();
    let (mut frames, _dev) =
        software_frames_ctx(rustmpeg_util::hwcontext_d3d11va::AV_PIX_FMT_P010, w, h, 2);

    let mut src = AVFrame::new();
    src.format = rustmpeg_util::hwcontext_d3d11va::AV_PIX_FMT_P010;
    src.width = w;
    src.height = h;
    src.buf[0] = Some(FrameBuffer::from_bytes(&src_bytes));
    src.linesize = [w * 2, w * 2, 0, 0, 0, 0, 0, 0];
    src.data_offset = [0, (w * h * 2) as usize, 0, 0, 0, 0, 0, 0];

    let mut hw_frame = AVFrame::new();
    assert_eq!(d3d11va_get_buffer(&mut frames, &mut hw_frame), 0);
    assert_eq!(d3d11va_transfer_data(&mut frames, &mut hw_frame, &src), 0);

    let mut dst = AVFrame::new();
    dst.format = rustmpeg_util::hwcontext_d3d11va::AV_PIX_FMT_P010;
    dst.width = w;
    dst.height = h;
    dst.buf[0] = Some(FrameBuffer::new(size as usize));
    dst.linesize = [w * 2, w * 2, 0, 0, 0, 0, 0, 0];
    dst.data_offset = [0, (w * h * 2) as usize, 0, 0, 0, 0, 0, 0];
    assert_eq!(d3d11va_transfer_data(&mut frames, &mut dst, &hw_frame), 0);
    assert_eq!(dst.buf[0].as_ref().unwrap().as_slice(), &src_bytes[..]);
}

// ---------------------------------------------------------------------------
// Oracle: constraints / transfer formats / device creation
// ---------------------------------------------------------------------------

#[test]
fn frames_get_constraints_oracle() {
    let (device, _context) = SoftwareDevice::new(software::full_format_support(), 4);
    let mut dev_ctx = AVHWDeviceContext::default();
    dev_ctx.hwctx.device = Some(device);
    let mut constraints = AVHWFramesConstraints::default();
    assert_eq!(d3d11va_frames_get_constraints(&mut dev_ctx, None, &mut constraints), 0);
    let sw = constraints.valid_sw_formats.as_ref().unwrap();
    assert_eq!(sw.len(), SUPPORTED_FORMATS.len() + 1);
    for (i, &(_, pix)) in SUPPORTED_FORMATS.iter().enumerate() {
        assert_eq!(sw[i], pix);
    }
    assert_eq!(sw[SUPPORTED_FORMATS.len()], AV_PIX_FMT_NONE);
    assert_eq!(
        constraints.valid_hw_formats.as_deref(),
        Some(&[AV_PIX_FMT_D3D11, AV_PIX_FMT_NONE][..])
    );
}

#[test]
fn transfer_get_formats_oracle() {
    let (mut frames, _dev) = software_frames_ctx(AV_PIX_FMT_NV12, 64, 64, 2);
    let mut formats = None;
    assert_eq!(
        d3d11va_transfer_get_formats(&mut frames, 0, &mut formats),
        0
    );
    assert_eq!(formats.as_deref(), Some(&[AV_PIX_FMT_NV12, AV_PIX_FMT_NONE][..]));

    // Opaque formats signal no transfer support.
    let (device, _context) = SoftwareDevice::new(software::full_format_support(), 4);
    let mut dev_ctx = AVHWDeviceContext::default();
    dev_ctx.hwctx.device = Some(device);
    let mut opaque = AVHWFramesContext::default();
    opaque.device_ctx = Some(Arc::new(dev_ctx));
    opaque.format = AV_PIX_FMT_D3D11;
    opaque.sw_format = AV_PIX_FMT_YUV420P;
    opaque.width = 64;
    opaque.height = 64;
    assert_eq!(d3d11va_frames_init(&mut opaque), 0);
    let mut formats = None;
    assert_eq!(d3d11va_transfer_get_formats(&mut opaque, 1, &mut formats), 0);
    assert_eq!(
        formats.as_deref(),
        Some(&[AV_PIX_FMT_NONE, AV_PIX_FMT_NONE][..])
    );
}

#[test]
fn device_create_options_oracle() {
    // The function table is process-global; install the software one once.
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        let _ = rustmpeg_util::hwcontext_d3d11va::set_d3d11_functions(
            software::software_fn_table(software::full_format_support(), 4),
        );
    });

    let mut opts: Option<AVDictionary> = None;
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("SHADER"), Some("1"), 0);
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("UAV"), Some("1"), 0);
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("RTV"), Some("1"), 0);
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("SHARED"), Some("1"), 0);
    let mut dev_ctx = AVHWDeviceContext::default();
    assert_eq!(
        d3d11va_device_create(&mut dev_ctx, None, opts.as_ref(), 0),
        0
    );
    assert_eq!(
        dev_ctx.hwctx.bind_flags,
        D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_RENDER_TARGET
    );
    assert_eq!(dev_ctx.hwctx.misc_flags, D3D11_RESOURCE_MISC_SHARED);

    // vendor_id lookup (the software factory has one 0x10DE adapter).
    let mut opts: Option<AVDictionary> = None;
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("vendor_id"), Some("0x10DE"), 0);
    let mut dev_ctx = AVHWDeviceContext::default();
    assert_eq!(
        d3d11va_device_create(&mut dev_ctx, None, opts.as_ref(), 0),
        0
    );
    // Unknown vendor.
    let mut opts: Option<AVDictionary> = None;
    rustmpeg_util::opt::av_dict_set(&mut opts, Some("vendor_id"), Some("0xDEAD"), 0);
    let mut dev_ctx = AVHWDeviceContext::default();
    assert_eq!(
        d3d11va_device_create(&mut dev_ctx, None, opts.as_ref(), 0),
        rustmpeg_util::hwcontext_d3d11va::AVERROR_UNKNOWN
    );
}

#[test]
fn device_init_uninit_oracle() {
    let (device, _context) = SoftwareDevice::new(software::full_format_support(), 4);
    let mut dev_ctx = AVHWDeviceContext::default();
    dev_ctx.hwctx.device = Some(device);
    assert_eq!(d3d11va_device_init(&mut dev_ctx), 0);
    assert!(dev_ctx.hwctx.device_context.is_some());
    assert!(dev_ctx.hwctx.video_device.is_some());
    assert!(dev_ctx.hwctx.video_context.is_some());
    assert!(dev_ctx.hwctx.lock.is_some());
    // The multithread object was set protected by device_init's QI path
    // (device_create does it; device_init only QI's video contexts).
    d3d11va_device_uninit(&mut dev_ctx);
    assert!(dev_ctx.hwctx.device.is_none());
    assert!(dev_ctx.hwctx.device_context.is_none());
    assert!(dev_ctx.hwctx.video_device.is_none());
    assert!(dev_ctx.hwctx.video_context.is_none());
    assert!(dev_ctx.hwctx.lock.is_none());
    assert!(dev_ctx.hwctx.unlock.is_some()); // C leaves unlock set
}

#[test]
fn hwcontext_type_oracle() {
    let t = &rustmpeg_util::hwcontext_d3d11va::ff_hwcontext_type_d3d11va;
    assert_eq!(t.type_, 7); // AV_HWDEVICE_TYPE_D3D11VA
    assert_eq!(t.name, "D3D11VA");
    assert_eq!(t.pix_fmts, &[AV_PIX_FMT_D3D11, AV_PIX_FMT_NONE]);
    assert!(t.device_create.is_some());
    assert!(t.device_init.is_some());
    assert!(t.device_uninit.is_some());
    assert!(t.frames_get_constraints.is_some());
    assert!(t.frames_init.is_some());
    assert!(t.frames_uninit.is_some());
    assert!(t.frames_get_buffer.is_some());
    assert!(t.transfer_get_formats.is_some());
    assert!(t.transfer_data_to.is_some());
    assert!(t.transfer_data_from.is_some());
}

// ---------------------------------------------------------------------------
// Oracle: live ffmpeg 9.1 differential (skips when ffmpeg is unavailable)
// ---------------------------------------------------------------------------

/// The NV12 round-trip through real d3d11va must be byte-identical to the
/// direct software path (the transfer is a lossless copy).
#[test]
fn ffmpeg_d3d11va_roundtrip_lossless() {
    let Some(ffmpeg) = ffmpeg() else {
        eprintln!("SKIP: ffmpeg not found on PATH");
        return;
    };
    let tmp = std::env::temp_dir().join(format!("rustmpeg_d3d11va_oracle_{}", std::process::id()));
    let direct = tmp.with_extension("direct.bin");
    let via = tmp.with_extension("via.bin");
    let _ = std::fs::remove_file(&direct);
    let _ = std::fs::remove_file(&via);

    let (ok1, _o1, e1) = run(Command::new(&ffmpeg).args([
        "-hide_banner", "-v", "error",
        "-f", "lavfi", "-i", "testsrc=size=64x64:rate=1:duration=0.04",
        "-vf", "format=nv12",
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "nv12",
        "-y", direct.to_str().unwrap(),
    ]));
    assert!(ok1, "direct nv12 path failed: {e1}");

    let (ok2, _o2, e2) = run(Command::new(&ffmpeg).args([
        "-hide_banner", "-v", "error",
        "-f", "lavfi", "-i", "testsrc=size=64x64:rate=1:duration=0.04",
        "-init_hw_device", "d3d11va=dev", "-filter_hw_device", "dev",
        "-vf", "format=nv12,hwupload,hwdownload",
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "nv12",
        "-y", via.to_str().unwrap(),
    ]));
    if !ok2 {
        eprintln!("SKIP: d3d11va device unavailable on this host: {e2}");
        let _ = std::fs::remove_file(&direct);
        return;
    }

    let a = std::fs::read(&direct).expect("direct output");
    let b = std::fs::read(&via).expect("d3d11va output");
    let _ = std::fs::remove_file(&direct);
    let _ = std::fs::remove_file(&via);
    assert_eq!(a.len(), 6144);
    assert_eq!(b.len(), 6144);
    assert_eq!(a, b, "d3d11va round-trip must be lossless");
    // And it must match the embedded fixture (same testsrc source).
    assert_eq!(a, nv12_fixture(), "fixture matches live ffmpeg");
}

/// `hwupload` must accept exactly the formats in the table (the hwupload
/// filter negotiates to a device-supported sw_format).  `yuv420p` is the
/// opaque 420_OPAQUE format: upload fails at staging-texture creation.
/// `rgbaf16le` is skipped: swscale cannot produce it (not a d3d11va limit).
#[test]
fn ffmpeg_hwupload_format_probe() {
    let Some(ffmpeg) = ffmpeg() else {
        eprintln!("SKIP: ffmpeg not found on PATH");
        return;
    };
    // First check the d3d11va device itself is usable.
    let (ok, _o, e) = run(Command::new(&ffmpeg).args([
        "-hide_banner", "-v", "error",
        "-init_hw_device", "d3d11va=dev", "-init_hw_device", "list",
        "-f", "null", "-",
    ]));
    if !ok {
        eprintln!("SKIP: d3d11va device unavailable on this host: {e}");
        return;
    }

    // (format name, expected upload outcome)
    let cases: &[(&str, bool)] = &[
        ("nv12", true),
        ("p010le", true),
        ("bgra", true),
        ("x2bgr10le", true),
        ("vuyx", true),
        ("yuyv422", true),
        ("y210le", true),
        ("xv30le", true),
        ("p016le", true),
        ("y216le", true),
        ("xv48le", true),
        ("p012le", true),
        ("y212le", true),
        ("xv36le", true),
        ("yuv420p", false), // 420_OPAQUE: staging texture creation fails
    ];
    for (name, expect_ok) in cases {
        let (ok, _o, err) = run(Command::new(&ffmpeg).args([
            "-hide_banner", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=64x64:rate=1:duration=0.04",
            "-init_hw_device", "d3d11va=dev", "-filter_hw_device", "dev",
            "-vf", &format!("format={name},hwupload"),
            "-frames:v", "1", "-f", "null", "-",
        ]));
        if *expect_ok {
            assert!(ok, "hwupload accepted {name} upstream, failed here: {err}");
        } else {
            assert!(!ok, "hwupload rejected {name} upstream, succeeded here");
            assert!(
                err.contains("staging texture"),
                "yuv420p must fail at staging-texture creation (420_OPAQUE): {err}"
            );
        }
    }
}

/// ffprobe/ffmpeg must list `d3d11va` among the hardware device types.
/// (`ffprobe -h device` is not supported — ffprobe prints its general help —
/// so the oracle uses `ffmpeg -init_hw_device list`, which prints the device
/// type table.)
#[test]
fn ffmpeg_d3d11va_device_type_present() {
    let Some(ffmpeg) = ffmpeg() else {
        eprintln!("SKIP: ffmpeg not found on PATH");
        return;
    };
    let (ok, out, err) = run(Command::new(&ffmpeg).args([
        "-hide_banner", "-init_hw_device", "list", "-f", "null", "-",
    ]));
    if !ok {
        eprintln!("SKIP: ffmpeg -init_hw_device list failed: {err}");
        return;
    }
    let all = format!("{out}{err}");
    assert!(
        all.contains("d3d11va"),
        "ffmpeg must list d3d11va among the device types: {all}"
    );
}
