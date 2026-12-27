//! Oracle tests for [`rustmpeg_util::hwcontext_oh`] — the OpenHarmony codec
//! hardware device backend (`libavutil/hwcontext_oh.c` + `hwcontext_oh.h`,
//! FFmpeg release/9.1 @ `6f15ff604593a812df10eb506960fe870557fc76`).
//!
//! Three layers:
//!
//! 1. **Hex fixtures** — the literal C memory images of the constants this
//!    translation unit emits: the `pix_fmts` array
//!    `(const enum AVPixelFormat[]) { AV_PIX_FMT_OHCODEC, AV_PIX_FMT_NONE }`
//!    as little-endian 32-bit enum words, the zero-filled
//!    `AVOHCodecDeviceContext` (`av_mallocz(sizeof …)`), and the
//!    NUL-terminated backend name `"ohcodec"`.
//! 2. **Behavioral checks** — [`rustmpeg_util::hwcontext_oh::oh_device_create`]
//!    return codes and its `AV_LOG_ERROR` log line, the
//!    [`rustmpeg_util::hwcontext_oh::FF_HWCONTEXT_TYPE_OH`] designated
//!    initializer field-by-field, enum discriminants and struct layout.
//! 3. **Real FFmpeg 9.1 CLI oracle** — walks `PATH` for `ffmpeg`/`ffprobe`
//!    (skipping any binary whose `-version` mentions "rustmpeg"), then:
//!    * `-pix_fmts` must list `..H.. ohcodec` (name + HWACCEL flag),
//!    * `-hwaccels` must NOT list ohcodec (the Gyan 9.1 full build has
//!      `CONFIG_OHCODEC=off`; documented limit),
//!    * `-hwaccel ohcodec …` must fail with `Device creation failed: -12.`
//!      (AVERROR(ENOMEM)) — the CLI proof that
//!      `av_hwdevice_find_type_by_name("ohcodec")` returns
//!      `AV_HWDEVICE_TYPE_OHCODEC` (14) while `av_hwdevice_ctx_alloc(14)`
//!      finds no compiled-in backend,
//!    * a bogus hwaccel name is rejected with "Unrecognized hwaccel",
//!      showing the `-12` above is specific to the known-but-uncompiled name.

use rustmpeg_util::error::AVERROR_UNKNOWN;
use rustmpeg_util::log::{av_log_set_callback, AV_LOG_ERROR};
use rustmpeg_util::opt::{AVClass, AVDictionary, OptObject};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

// ---------------------------------------------------------------------------
// Hex fixtures (C memory images, little-endian host)
// ---------------------------------------------------------------------------

/// The `pix_fmts` initializer of `ff_hwcontext_type_oh` as the C compiler
/// lays it out on a little-endian host with 32-bit `enum AVPixelFormat`:
/// `AV_PIX_FMT_OHCODEC` (266 = 0x10A) followed by the `AV_PIX_FMT_NONE`
/// (-1 = 0xFFFFFFFF) terminator.
const PIXFMTS_LE_HEX: &str = "0a010000ffffffff";

/// `av_mallocz(sizeof(AVOHCodecDeviceContext))` on a 64-bit host: one
/// zeroed `void *native_window`.
const OH_DEVICE_CONTEXT_ZERO_HEX: &str = "0000000000000000";

/// The backend name string `name = "ohcodec"` including the C NUL
/// terminator (`6f 68 63 6f 64 65 63 00`).
const NAME_OHCODEC_NUL_HEX: &str = "6f68636f64656300";

fn decode_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "odd hex length: {s}");
    (0..s.len() / 2)
        .map(|i| {
            u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap_or_else(|_| panic!("bad hex {s}"))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Hex fixtures vs. the ported constants
// ---------------------------------------------------------------------------

#[test]
fn pix_fmts_initializer_matches_c_memory_image() {
    let t = &rustmpeg_util::hwcontext_oh::FF_HWCONTEXT_TYPE_OH;
    // The C array is exactly two words: the format id and the terminator.
    assert_eq!(
        t.pix_fmts,
        &[
            rustmpeg_util::hwcontext_oh::AV_PIX_FMT_OHCODEC,
            rustmpeg_util::pixfmt::AV_PIX_FMT_NONE
        ]
    );
    let mut bytes = Vec::new();
    for &fmt in t.pix_fmts {
        bytes.extend_from_slice(&fmt.to_le_bytes());
    }
    assert_eq!(bytes, decode_hex(PIXFMTS_LE_HEX));
    // 266 = 0x10A, -1 = 0xFFFFFFFF (pixfmt.h enum order).
    assert_eq!(rustmpeg_util::hwcontext_oh::AV_PIX_FMT_OHCODEC, 266);
    assert_eq!(rustmpeg_util::pixfmt::AV_PIX_FMT_NONE, -1);
}

#[test]
fn avohcodec_device_context_layout_matches_c() {
    use std::mem::{align_of, size_of};
    let ctx = rustmpeg_util::hwcontext_oh::AVOHCodecDeviceContext::default();
    assert!(ctx.native_window.is_null());
    // sizeof(AVOHCodecDeviceContext) == sizeof(void*) on every host.
    assert_eq!(
        size_of::<rustmpeg_util::hwcontext_oh::AVOHCodecDeviceContext>(),
        size_of::<*mut std::ffi::c_void>()
    );
    assert_eq!(
        align_of::<rustmpeg_util::hwcontext_oh::AVOHCodecDeviceContext>(),
        align_of::<*mut std::ffi::c_void>()
    );
    // The zero-filled C image is one pointer-sized zero word.
    let zero = decode_hex(OH_DEVICE_CONTEXT_ZERO_HEX);
    assert_eq!(
        zero.len(),
        size_of::<rustmpeg_util::hwcontext_oh::AVOHCodecDeviceContext>()
    );
    assert!(zero.iter().all(|&b| b == 0));
    if cfg!(target_pointer_width = "64") {
        assert_eq!(zero, vec![0u8; 8]);
        assert_eq!(
            size_of::<rustmpeg_util::hwcontext_oh::AVOHCodecDeviceContext>(),
            8
        );
    }
}

#[test]
fn backend_name_matches_c_string_image() {
    let t = &rustmpeg_util::hwcontext_oh::FF_HWCONTEXT_TYPE_OH;
    assert_eq!(t.name, "ohcodec");
    let mut bytes = t.name.as_bytes().to_vec();
    bytes.push(0); // C string terminator
    assert_eq!(bytes, decode_hex(NAME_OHCODEC_NUL_HEX));
}

// ---------------------------------------------------------------------------
// oh_device_create behavior + logging
// ---------------------------------------------------------------------------

static LOGS: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());
static LOG_LOCK: Mutex<()> = Mutex::new(());

fn capture_log(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    LOGS.lock()
        .expect("log capture lock")
        .push((level, msg.to_owned()));
}

fn install_log_capture() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        av_log_set_callback(Some(capture_log));
    });
}

/// Run `f` with the log callback installed and the global log lock held
/// (tests in this binary run in parallel and share the process-global
/// callback), returning the captured `(level, message)` pairs.
fn with_captured_logs<T>(f: impl FnOnce() -> T) -> (T, Vec<(i32, String)>) {
    install_log_capture();
    let _guard = LOG_LOCK.lock().expect("log lock");
    LOGS.lock().expect("logs").clear();
    let ret = f();
    let logs = LOGS.lock().expect("logs").clone();
    (ret, logs)
}

fn device_ctx() -> rustmpeg_util::hwcontext_oh::AVHWDeviceContext {
    rustmpeg_util::hwcontext_oh::AVHWDeviceContext {
        opts: OptObject::new(std::sync::Arc::new(AVClass::new("AVHWDeviceContext"))),
        type_: rustmpeg_util::hwcontext_oh::AVHWDeviceType::AV_HWDEVICE_TYPE_OHCODEC,
        hwctx: std::ptr::null_mut(),
        free: None,
        user_opaque: std::ptr::null_mut(),
    }
}

#[test]
fn oh_device_create_rejects_device_selection() {
    let (ret, logs) = with_captured_logs(|| {
        let mut ctx = device_ctx();
        let dict = AVDictionary::default();
        // C: device && device[0] — non-NULL, non-empty. opts/flags ignored.
        let r1 = rustmpeg_util::hwcontext_oh::oh_device_create(
            &mut ctx,
            Some("0"),
            Some(&dict),
            123,
        );
        let r2 = rustmpeg_util::hwcontext_oh::oh_device_create(
            &mut ctx,
            Some("ohcodec"),
            None,
            0,
        );
        // NULL / empty device selects the default device: success.
        let r3 = rustmpeg_util::hwcontext_oh::oh_device_create(&mut ctx, None, None, 0);
        let r4 = rustmpeg_util::hwcontext_oh::oh_device_create(
            &mut ctx,
            Some(""),
            Some(&dict),
            -1,
        );
        (r1, r2, r3, r4)
    });
    let (r1, r2, r3, r4) = ret;
    assert_eq!(r1, AVERROR_UNKNOWN);
    assert_eq!(r2, AVERROR_UNKNOWN);
    assert_eq!(r3, 0);
    assert_eq!(r4, 0);
    // One AV_LOG_ERROR per rejected device, exact C format string.
    assert_eq!(
        logs,
        vec![
            (AV_LOG_ERROR, "Device selection unsupported.\n".to_owned()),
            (AV_LOG_ERROR, "Device selection unsupported.\n".to_owned()),
        ]
    );
}

// ---------------------------------------------------------------------------
// ff_hwcontext_type_oh descriptor
// ---------------------------------------------------------------------------

#[test]
fn ff_hwcontext_type_oh_matches_c_designated_initializer() {
    let t = &rustmpeg_util::hwcontext_oh::FF_HWCONTEXT_TYPE_OH;
    assert_eq!(
        t.type_,
        rustmpeg_util::hwcontext_oh::AVHWDeviceType::AV_HWDEVICE_TYPE_OHCODEC
    );
    assert_eq!(t.name, "ohcodec");
    assert_eq!(
        t.device_hwctx_size,
        std::mem::size_of::<rustmpeg_util::hwcontext_oh::AVOHCodecDeviceContext>()
    );
    assert_eq!(t.device_hwconfig_size, 0);
    assert_eq!(t.frames_hwctx_size, 0);
    assert_eq!(
        t.pix_fmts,
        &[
            rustmpeg_util::hwcontext_oh::AV_PIX_FMT_OHCODEC,
            rustmpeg_util::pixfmt::AV_PIX_FMT_NONE
        ]
    );
    // device_create == oh_device_create (pointer identity, like the C
    // initializer). fn_addr_eq, never ==, for fn pointers.
    let expected: rustmpeg_util::hwcontext_oh::DeviceCreateFn =
        rustmpeg_util::hwcontext_oh::oh_device_create;
    assert!(t.device_create.is_some());
    assert!(std::ptr::fn_addr_eq(t.device_create.unwrap(), expected));
    // Everything else is NULL/0 in the C designated initializer.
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
fn avhw_device_type_discriminants_match_hwcontext_h() {
    use rustmpeg_util::hwcontext_oh::AVHWDeviceType;
    let cases: &[(AVHWDeviceType, i32)] = &[
        (AVHWDeviceType::AV_HWDEVICE_TYPE_NONE, 0),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_VDPAU, 1),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA, 2),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI, 3),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_DXVA2, 4),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_QSV, 5),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_VIDEOTOOLBOX, 6),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_D3D11VA, 7),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_DRM, 8),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_OPENCL, 9),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_MEDIACODEC, 10),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_VULKAN, 11),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_D3D12VA, 12),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_AMF, 13),
        (AVHWDeviceType::AV_HWDEVICE_TYPE_OHCODEC, 14),
    ];
    for &(v, n) in cases {
        assert_eq!(v as i32, n, "{v:?}");
    }
    // No _NB sentinel in hwcontext.h (unlike most FFmpeg enums).
    assert_eq!(AVHWDeviceType::AV_HWDEVICE_TYPE_OHCODEC as i32 + 1, 15);
}

#[test]
fn transfer_direction_and_error_constants() {
    use rustmpeg_util::hwcontext_oh::AVHWFrameTransferDirection;
    assert_eq!(AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_FROM as i32, 0);
    assert_eq!(AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_TO as i32, 1);
    // AVERROR_UNKNOWN = FFERRTAG('U','N','K','N') = -MKTAG('U','N','K','N').
    assert_eq!(AVERROR_UNKNOWN, -0x4E4B_4E55);
    assert_eq!(
        AVERROR_UNKNOWN,
        rustmpeg_util::error::fferrtag(b'U', b'N', b'K', b'N')
    );
}

// ---------------------------------------------------------------------------
// Real FFmpeg 9.1 CLI oracle
// ---------------------------------------------------------------------------

/// Locate a system FFmpeg oracle binary on `PATH`.
///
/// The workspace's own `target/debug/ffmpeg.exe` (the Rust port) can appear
/// on the test process' `PATH`, so every candidate is probed with `-version`
/// and skipped when its output mentions "rustmpeg". `ORACLE_FFMPEG` /
/// `ORACLE_FFPROBE` override the search. Returns `None` when no oracle is
/// installed (the oracle tests then skip).
fn find_oracle(exe: &str, env: &str, version_tag: &str) -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os(env) {
        let p = std::path::PathBuf::from(p);
        return if p.is_file() { Some(p) } else { None };
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(exe);
        if !candidate.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&candidate).arg("-version").output() {
            let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&out.stderr));
            if text.contains(version_tag) && !text.to_lowercase().contains("rustmpeg") {
                return Some(candidate);
            }
        }
    }
    None
}

fn oracle_ffmpeg() -> Option<std::path::PathBuf> {
    static ORACLE: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    ORACLE
        .get_or_init(|| {
            find_oracle(
                if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" },
                "ORACLE_FFMPEG",
                "ffmpeg version",
            )
        })
        .clone()
}

fn oracle_ffprobe() -> Option<std::path::PathBuf> {
    static ORACLE: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    ORACLE
        .get_or_init(|| {
            find_oracle(
                if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" },
                "ORACLE_FFPROBE",
                "ffprobe version",
            )
        })
        .clone()
}

/// `ffmpeg -pix_fmts` / `ffprobe -pix_fmts` must list the OpenHarmony
/// hardware format: `..H.. ohcodec 0 0 0` (name + `AV_PIX_FMT_FLAG_HWACCEL`,
/// no components / bits / depths — it is an opaque surface format).
#[test]
fn oracle_pix_fmts_lists_ohcodec_hwaccel() {
    let mut checked = 0;
    for (bin, exe) in [(oracle_ffmpeg(), "ffmpeg"), (oracle_ffprobe(), "ffprobe")] {
        let Some(bin) = bin else {
            eprintln!("oracle_util_hwcontext_oh: {exe} not found on PATH, skipping");
            continue;
        };
        let out = Command::new(&bin)
            .args(["-hide_banner", "-pix_fmts"])
            .output()
            .expect("spawn oracle");
        let text = String::from_utf8_lossy(&out.stdout);
        let line = text
            .lines()
            .find(|l| l.split_whitespace().any(|w| w == "ohcodec"))
            .unwrap_or_else(|| panic!("{exe} -pix_fmts has no ohcodec line:\n{text}"));
        let mut it = line.split_whitespace();
        let flags = it.next().unwrap();
        let name = it.next().unwrap();
        let nb_components = it.next().unwrap();
        let bpp = it.next().unwrap();
        let depths = it.next().unwrap();
        assert_eq!(name, "ohcodec", "{exe} -pix_fmts line: {line}");
        assert_eq!(flags, "..H..", "{exe} -pix_fmts line: {line}");
        assert_eq!(nb_components, "0", "{exe} -pix_fmts line: {line}");
        assert_eq!(bpp, "0", "{exe} -pix_fmts line: {line}");
        assert_eq!(depths, "0", "{exe} -pix_fmts line: {line}");
        checked += 1;
    }
    if checked == 0 {
        eprintln!(
            "oracle_util_hwcontext_oh: no ffmpeg/ffprobe oracle on PATH, skipping \
             (set ORACLE_FFMPEG / ORACLE_FFPROBE)"
        );
    }
}

/// `ffmpeg -hwaccels` iterates the compiled-in `hw_table[]`; with
/// `CONFIG_OHCODEC=off` (every non-OpenHarmony build, including the Gyan
/// 9.1 full build used here) ohcodec must be absent. Documented limit: a
/// build with `--enable-ohcodec` would list it.
#[test]
fn oracle_hwaccels_omits_ohcodec_when_not_compiled() {
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_oh: ffmpeg not found on PATH, skipping");
        return;
    };
    let out = Command::new(&bin)
        .args(["-hide_banner", "-hwaccels"])
        .output()
        .expect("spawn oracle ffmpeg");
    let text = String::from_utf8_lossy(&out.stdout);
    let listed: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("Hardware acceleration"))
        .collect();
    // The backend is not in hw_table[] of this build.
    assert!(
        !listed.iter().any(|l| *l == "ohcodec"),
        "unexpected ohcodec in -hwaccels:\n{text}"
    );
    // Every listed name is a known AVHWDeviceType name, in ascending enum
    // order (av_hwdevice_iterate_types returns the smallest type > prev).
    let known: &[(&str, i32)] = &[
        ("vdpau", 1),
        ("cuda", 2),
        ("vaapi", 3),
        ("dxva2", 4),
        ("qsv", 5),
        ("videotoolbox", 6),
        ("d3d11va", 7),
        ("drm", 8),
        ("opencl", 9),
        ("mediacodec", 10),
        ("vulkan", 11),
        ("d3d12va", 12),
        ("amf", 13),
        ("ohcodec", 14),
    ];
    let mut prev = 0;
    for name in &listed {
        let &(n, id) = known
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("unknown hwaccel name {name:?} in -hwaccels:\n{text}"));
        assert!(
            id > prev,
            "-hwaccels not in ascending enum order (after {n}):\n{text}"
        );
        prev = id;
    }
}

/// `ffmpeg -hwaccel ohcodec …` exercises the full libavutil name-lookup
/// chain: `av_hwdevice_find_type_by_name("ohcodec")` hits the unconditional
/// `hw_type_names[]` table and returns `AV_HWDEVICE_TYPE_OHCODEC` (14);
/// `av_hwdevice_ctx_alloc(14)` then finds no `CONFIG_OHCODEC` backend in
/// `hw_table[]` and returns NULL, so `av_hwdevice_ctx_create()` reports
/// `AVERROR(ENOMEM)` == -12.
#[test]
fn oracle_hwaccel_ohcodec_device_creation_fails_enomem() {
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_oh: ffmpeg not found on PATH, skipping");
        return;
    };
    let out = Command::new(&bin)
        .args([
            "-hide_banner",
            "-hwaccel",
            "ohcodec",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=1",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("spawn oracle ffmpeg");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Device creation failed: -12."),
        "unexpected stderr (expected AVERROR(ENOMEM) device creation):\n{stderr}"
    );
    assert!(
        stderr.contains("device type ohcodec needed"),
        "unexpected stderr (expected fftools device-type message):\n{stderr}"
    );
}

/// Contrast: a bogus hwaccel name never reaches device creation, so the
/// `-12` above is specific to the *known but uncompiled* ohcodec name.
#[test]
fn oracle_hwaccel_unknown_name_is_rejected() {
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_oh: ffmpeg not found on PATH, skipping");
        return;
    };
    let out = Command::new(&bin)
        .args([
            "-hide_banner",
            "-hwaccel",
            "rustmpeg_nonexistent_hwaccel",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=1",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("spawn oracle ffmpeg");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Unrecognized hwaccel: rustmpeg_nonexistent_hwaccel."),
        "unexpected stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("Device creation failed"),
        "unknown name must not reach device creation:\n{stderr}"
    );
}
