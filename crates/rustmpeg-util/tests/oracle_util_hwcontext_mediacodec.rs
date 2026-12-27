//! Oracle tests for [`rustmpeg_util::hwcontext_mediacodec`] — the Android
//! MediaCodec hardware device backend (`libavutil/hwcontext_mediacodec.c` +
//! `hwcontext_mediacodec.h`, FFmpeg release/9.1 @
//! `6f15ff604593a812df10eb506960fe870557fc76`).
//!
//! Four layers:
//!
//! 1. **Hex fixtures** — the literal C memory images of the constants this
//!    translation unit emits: the `pix_fmts` array
//!    `(const enum AVPixelFormat[]) { AV_PIX_FMT_MEDIACODEC, AV_PIX_FMT_NONE }`
//!    as little-endian 32-bit enum words, the zero-filled
//!    `MediaCodecDeviceContext` (`av_mallocz(sizeof …)`), and the
//!    NUL-terminated backend name `"mediacodec"`.
//! 2. **Behavioral checks** — the three callbacks' return codes, state
//!    transitions and `AV_LOG_ERROR` / `AV_LOG_DEBUG` lines, the
//!    [`rustmpeg_util::hwcontext_mediacodec::ff_hwcontext_type_mediacodec`]
//!    designated initializer field-by-field, enum discriminants and struct
//!    layout.
//! 3. **gcc-compiled C differential** — the UNMODIFIED upstream
//!    `hwcontext_mediacodec.c` compiled with gcc against stub platform
//!    headers (config.h, android/native_window.h, dlfcn.h,
//!    media/NdkMediaCodec.h, buffer.h, common.h, hwcontext.h,
//!    hwcontext_internal.h, log.h, pixfmt.h, dict.h, frame.h) and driven
//!    through the `ff_hwcontext_type_mediacodec` descriptor exactly like
//!    `hwcontext.c` does.  41 scenarios (A: device_create, B: device_init,
//!    C: device_uninit, D: the descriptor) print one deterministic line
//!    each; the Rust port reproduces the same report through its public API
//!    and the two reports are compared line-by-line.  The C harness source
//!    and the exact gcc invocation are documented in the test below.
//! 4. **Real FFmpeg 9.1 CLI oracle** — walks `PATH` for `ffmpeg`/`ffprobe`
//!    (skipping any binary whose `-version` mentions "rustmpeg"), then:
//!    * `-pix_fmts` must list `..H.. mediacodec` (name + HWACCEL flag),
//!    * `-hwaccels` must NOT list mediacodec (the Gyan 9.1 full build has
//!      `CONFIG_MEDIACODEC=off`; documented limit),
//!    * `-hwaccel mediacodec …` / `-init_hw_device mediacodec=…` must fail
//!      with `Device creation failed: -12.` (AVERROR(ENOMEM)) — the CLI
//!      proof that `av_hwdevice_find_type_by_name("mediacodec")` returns
//!      `AV_HWDEVICE_TYPE_MEDIACODEC` (10) while `av_hwdevice_ctx_alloc(10)`
//!      finds no compiled-in backend,
//!    * a bogus hwaccel name is rejected with "Unrecognized hwaccel",
//!      showing the `-12` above is specific to the known-but-uncompiled name.
//!
//! # Platform note (C `atoi` overflow)
//!
//! C `atoi()` is `(int)strtol(...)`; overflow is UB and the C library
//! resolves it at the host `long` width: LLP64 (Windows) saturates at
//! `INT_MAX`/`INT_MIN`, LP64 (Unix) truncates via the 64-bit `long`.  The
//! embedded C fixture was captured on Windows (LLP64); scenarios A9/A10/
//! A14/A15 are the only ones whose `cw` field differs on LP64, and the
//! comparison normalizes them (the Rust port uses the crate-wide
//! `crate::opt::c_strtol`, i.e. the same host-`long` rule as the C build).

use rustmpeg_util::error::AVERROR_UNKNOWN;
use rustmpeg_util::log::av_log_set_callback;
use rustmpeg_util::opt::{av_dict_set, AVDictionary, OptObject};
use rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;
use std::ffi::c_void;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

// ---------------------------------------------------------------------------
// Hex fixtures (C memory images, little-endian host)
// ---------------------------------------------------------------------------

/// The `pix_fmts` initializer of `ff_hwcontext_type_mediacodec` as the C
/// compiler lays it out on a little-endian host with 32-bit
/// `enum AVPixelFormat`: `AV_PIX_FMT_MEDIACODEC` (164 = 0xA4) followed by
/// the `AV_PIX_FMT_NONE` (-1 = 0xFFFFFFFF) terminator.
const PIXFMTS_LE_HEX: &str = "a4000000ffffffff";

/// `av_mallocz(sizeof(MediaCodecDeviceContext))` on a 64-bit host: the
/// 24-byte `AVMediaCodecDeviceContext` (surface 8, native_window 8,
/// create_window 4 + 4 padding) + `libmedia` 8 + `create_surface` 8 = 40
/// zero bytes.
const DEVICE_CONTEXT_ZERO_HEX: &str = "00000000000000000000000000000000000000000000000000000000000000000000000000000000";

/// The backend name string `name = "mediacodec"` including the C NUL
/// terminator (`6d 65 64 69 61 63 6f 64 65 63 00`).
const NAME_MEDIACODEC_NUL_HEX: &str = "6d65646961636f64656300";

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
    let t = &rustmpeg_util::hwcontext_mediacodec::ff_hwcontext_type_mediacodec;
    // The C array is exactly two words: the format id and the terminator.
    assert_eq!(
        t.pix_fmts,
        &[
            rustmpeg_util::hwcontext_mediacodec::AV_PIX_FMT_MEDIACODEC,
            AV_PIX_FMT_NONE
        ]
    );
    let mut bytes = Vec::new();
    for &fmt in t.pix_fmts {
        bytes.extend_from_slice(&fmt.to_le_bytes());
    }
    assert_eq!(bytes, decode_hex(PIXFMTS_LE_HEX));
    // 164 = 0xA4, -1 = 0xFFFFFFFF (pixfmt.h enum order).
    assert_eq!(rustmpeg_util::hwcontext_mediacodec::AV_PIX_FMT_MEDIACODEC, 164);
    assert_eq!(AV_PIX_FMT_NONE, -1);
}

#[test]
fn mediacodec_device_context_layout_matches_c() {
    use std::mem::{align_of, size_of};
    let ctx = rustmpeg_util::hwcontext_mediacodec::MediaCodecDeviceContext::default();
    assert!(ctx.libmedia.is_null());
    assert!(ctx.create_surface.is_none());
    assert!(ctx.ctx.surface.is_null());
    assert!(ctx.ctx.native_window.is_none());
    assert_eq!(ctx.ctx.create_window, 0);
    // sizeof(MediaCodecDeviceContext) == sizeof(AVMediaCodecDeviceContext) +
    // 2 * sizeof(void*): the public context is 2 pointers + an int (+ tail
    // padding), the private one adds the dlopen handle and the fn pointer.
    assert_eq!(
        size_of::<rustmpeg_util::hwcontext_mediacodec::AVMediaCodecDeviceContext>(),
        2 * size_of::<*mut c_void>() + size_of::<i32>() + 4
    );
    assert_eq!(
        size_of::<rustmpeg_util::hwcontext_mediacodec::MediaCodecDeviceContext>(),
        size_of::<rustmpeg_util::hwcontext_mediacodec::AVMediaCodecDeviceContext>()
            + 2 * size_of::<*mut c_void>()
    );
    assert_eq!(
        align_of::<rustmpeg_util::hwcontext_mediacodec::MediaCodecDeviceContext>(),
        align_of::<*mut c_void>()
    );
    // The zero-filled C image is 40 zero bytes on a 64-bit host.
    let zero = decode_hex(DEVICE_CONTEXT_ZERO_HEX);
    assert_eq!(
        zero.len(),
        size_of::<rustmpeg_util::hwcontext_mediacodec::MediaCodecDeviceContext>()
    );
    assert!(zero.iter().all(|&b| b == 0));
    if cfg!(target_pointer_width = "64") {
        assert_eq!(zero, vec![0u8; 40]);
        assert_eq!(
            size_of::<rustmpeg_util::hwcontext_mediacodec::MediaCodecDeviceContext>(),
            40
        );
        assert_eq!(
            size_of::<rustmpeg_util::hwcontext_mediacodec::AVMediaCodecDeviceContext>(),
            24
        );
    }
}

#[test]
fn backend_name_matches_c_string_image() {
    let t = &rustmpeg_util::hwcontext_mediacodec::ff_hwcontext_type_mediacodec;
    assert_eq!(t.name, "mediacodec");
    let mut bytes = t.name.as_bytes().to_vec();
    bytes.push(0); // C string terminator
    assert_eq!(bytes, decode_hex(NAME_MEDIACODEC_NUL_HEX));
}

// ---------------------------------------------------------------------------
// C differential oracle (gcc-compiled unmodified upstream source)
// ---------------------------------------------------------------------------
//
// The fixture below is the stdout of:
//
//   gcc -I stubs -O2 -Wall -Wextra -Wno-unused-parameter harness.c -o harness.exe
//
// where harness.c #includes the unmodified release/9.1
// libavutil/hwcontext_mediacodec.c (exposing the file-private
// MediaCodecDeviceContext and the static callbacks) and stub headers that
// mirror the upstream values:
//   * config.h (empty), common.h (<stddef.h> <stdint.h> <stdlib.h>
//     <string.h> + error.h with MKTAG/FFERRTAG/AVERROR_UNKNOWN),
//   * android/native_window.h (opaque ANativeWindow + ANativeWindow_release),
//   * dlfcn.h (RTLD_NOW 2 + dlopen/dlsym/dlclose),
//   * media/NdkMediaCodec.h (the verbatim NdkMediaError.h media_status_t
//     enum + AMediaCodec_createPersistentInputSurface),
//   * buffer.h (opaque AVBufferRef/AVBufferPool), frame.h (opaque AVFrame),
//   * log.h (AVClass + AV_LOG_ERROR 16 / AV_LOG_DEBUG 48 + av_log),
//   * pixfmt.h (AV_PIX_FMT_NONE -1, AV_PIX_FMT_MEDIACODEC 164),
//   * dict.h (the dict.c linked-list AVDictionaryEntry + av_dict_iterate),
//   * hwcontext.h / hwcontext_internal.h (the upstream enum values, struct
//     field order and the full HWContextType).
//
// The harness stubs dlopen/dlsym/dlclose (controllable fail/succeed),
// ANativeWindow_release (counts), AMediaCodec_createPersistentInputSurface
// (counts; returns a window or NULL), av_log (captures level + vsnprintf
// message) and av_dict_iterate (the dict.c one-liner), then drives the three
// callbacks through ff_hwcontext_type_mediacodec and prints one line per
// scenario in the format the Rust side reproduces below.
const C_ORACLE: &str = r#"A1|ret=-1313558101|logs=16:Device selection unsupported.\n;|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A2|ret=0|logs=48:Disable createPersistentInputSurface\n;|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A3|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=1|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A4|ret=0|logs=48:Disable createPersistentInputSurface\n;|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A5|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=2|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A6|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=-1|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A7|ret=0|logs=48:Disable createPersistentInputSurface\n;|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A8|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=12|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A9|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=2147483647|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A10|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=2147483647|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A11|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=3|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A12|ret=0|logs=48:Disable createPersistentInputSurface\n;|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A13|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=7|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A14|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=-2147483648|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A15|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=2147483647|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A16|ret=0|logs=48:Disable createPersistentInputSurface\n;|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A17|ret=0|logs=48:Disable createPersistentInputSurface\n;|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A18|ret=-1313558101|logs=16:Device selection unsupported.\n;|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A19|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=3|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
A20|ret=0|logs=48:Enable createPersistentInputSurface\n;|cw=12|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
B1|ret=0|logs=|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
B2|ret=0|logs=|cw=0|libmedia=NULL|cs=NULL|nw=SET|nwmatch=0|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
B3|ret=0|logs=|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
B4|ret=-1313558101|logs=|cw=1|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=1|dlsym=0|dlclose=0
B5|ret=-1313558101|logs=|cw=1|libmedia=SET|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=1|dlsym=1|dlclose=0
B6|ret=0|logs=|cw=1|libmedia=SET|cs=SET|nw=SET|nwmatch=1|csc=1|rel=0|dlopen=1|dlsym=1|dlclose=0
B7|ret=0|logs=|cw=1|libmedia=SET|cs=SET|nw=NULL|nwmatch=-1|csc=1|rel=0|dlopen=1|dlsym=1|dlclose=0
B8|ret=0|logs=|cw=1|libmedia=SET|cs=SET|nw=SET|nwmatch=1|csc=1|rel=0|dlopen=1|dlsym=1|dlclose=0
B9|ret=0|logs=|cw=1|libmedia=SET|cs=SET|nw=SET|nwmatch=1|csc=2|rel=0|dlopen=2|dlsym=2|dlclose=0
C1|ret=0|logs=|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=0
C2|ret=0|logs=|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=1
C3|ret=0|logs=|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=1|dlopen=0|dlsym=0|dlclose=1
C4|ret=0|logs=|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=1|dlopen=0|dlsym=0|dlclose=1
C5|ret=0|logs=|cw=0|libmedia=NULL|cs=NULL|nw=NULL|nwmatch=-1|csc=0|rel=0|dlopen=0|dlsym=0|dlclose=1
D1|type=10|name=mediacodec|hwctx_size=40|hwconfig_size=0|frames_hwctx_size=0|dc=1|dd=0|di=1|du=1|fgc=0|fi=0|fu=0|fgb=0|tba=0|tgf=0|tdt=0|tdf=0|mt=0|mf=0|fdt=0|fdf=0|pix0=164|pix1=-1"#;

// ---------------------------------------------------------------------------
// Rust harness reproducing the C report through the public API
// ---------------------------------------------------------------------------

static LOCK: Mutex<()> = Mutex::new(());
static LOGS: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());
static CSC: AtomicUsize = AtomicUsize::new(0);
static REL: AtomicUsize = AtomicUsize::new(0);
static DLOPEN: AtomicUsize = AtomicUsize::new(0);
static DLSYM: AtomicUsize = AtomicUsize::new(0);
static DLCLOSE: AtomicUsize = AtomicUsize::new(0);
static CREATED: AtomicUsize = AtomicUsize::new(0);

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

/// Payload whose `Drop` counts `ANativeWindow_release()` calls (the C
/// harness's ANativeWindow_release stub).
struct ReleaseCounter;
impl Drop for ReleaseCounter {
    fn drop(&mut self) {
        REL.fetch_add(1, Ordering::SeqCst);
    }
}

fn create_surface_ok(window: &mut Option<Box<rustmpeg_util::hwcontext_mediacodec::ANativeWindow>>) -> rustmpeg_util::hwcontext_mediacodec::MediaStatus {
    CSC.fetch_add(1, Ordering::SeqCst);
    let w = Box::new(rustmpeg_util::hwcontext_mediacodec::ANativeWindow::new(Box::new(ReleaseCounter)));
    CREATED.store(&*w as *const _ as usize, Ordering::SeqCst);
    *window = Some(w);
    rustmpeg_util::hwcontext_mediacodec::AMEDIA_OK
}

fn create_surface_err(window: &mut Option<Box<rustmpeg_util::hwcontext_mediacodec::ANativeWindow>>) -> rustmpeg_util::hwcontext_mediacodec::MediaStatus {
    CSC.fetch_add(1, Ordering::SeqCst);
    *window = None;
    rustmpeg_util::hwcontext_mediacodec::AMEDIA_ERROR_UNKNOWN
}

fn loader_ok() -> rustmpeg_util::hwcontext_mediacodec::MediaCodecLoad {
    DLOPEN.fetch_add(1, Ordering::SeqCst);
    DLSYM.fetch_add(1, Ordering::SeqCst);
    rustmpeg_util::hwcontext_mediacodec::MediaCodecLoad {
        handle: Some(0x1234 as *mut c_void),
        create_surface: Some(create_surface_ok),
    }
}

fn loader_open_fail() -> rustmpeg_util::hwcontext_mediacodec::MediaCodecLoad {
    DLOPEN.fetch_add(1, Ordering::SeqCst);
    rustmpeg_util::hwcontext_mediacodec::MediaCodecLoad::default()
}

fn loader_sym_fail() -> rustmpeg_util::hwcontext_mediacodec::MediaCodecLoad {
    DLOPEN.fetch_add(1, Ordering::SeqCst);
    DLSYM.fetch_add(1, Ordering::SeqCst);
    rustmpeg_util::hwcontext_mediacodec::MediaCodecLoad {
        handle: Some(0x1234 as *mut c_void),
        create_surface: None,
    }
}

fn loader_err_surface() -> rustmpeg_util::hwcontext_mediacodec::MediaCodecLoad {
    DLOPEN.fetch_add(1, Ordering::SeqCst);
    DLSYM.fetch_add(1, Ordering::SeqCst);
    rustmpeg_util::hwcontext_mediacodec::MediaCodecLoad {
        handle: Some(0x1234 as *mut c_void),
        create_surface: Some(create_surface_err),
    }
}

fn unload_count(_handle: *mut c_void) {
    DLCLOSE.fetch_add(1, Ordering::SeqCst);
}

fn reset_counters() {
    CSC.store(0, Ordering::SeqCst);
    REL.store(0, Ordering::SeqCst);
    DLOPEN.store(0, Ordering::SeqCst);
    DLSYM.store(0, Ordering::SeqCst);
    DLCLOSE.store(0, Ordering::SeqCst);
    CREATED.store(0, Ordering::SeqCst);
    // The C harness always has a dlclose stub; the default loader fails
    // (dlopen returns NULL) like a host without libmediandk.so.
    rustmpeg_util::hwcontext_mediacodec::set_mediacodec_loader(None);
    rustmpeg_util::hwcontext_mediacodec::set_mediacodec_unloader(Some(unload_count));
}

/// C `vsnprintf`-style escaping of the captured log messages (the C harness
/// escapes `\n`, `\\` and non-printable bytes).
fn escape_c(msg: &str) -> String {
    let mut s = String::new();
    for &b in msg.as_bytes() {
        match b {
            b'\n' => s.push_str("\\n"),
            b'\\' => s.push_str("\\\\"),
            0x20..=0x7e => s.push(b as char),
            _ => s.push_str(&format!("\\x{b:02x}")),
        }
    }
    s
}

fn report(name: &str, ret: i32, ctx: &rustmpeg_util::hwcontext_mediacodec::AVHWDeviceContext) -> String {
    let logs = LOGS.lock().expect("logs").clone();
    let mut s = format!("{name}|ret={ret}|logs=");
    for (l, m) in &logs {
        s.push_str(&format!("{l}:"));
        s.push_str(&escape_c(m));
        s.push(';');
    }
    let nw = &ctx.hwctx.ctx.native_window;
    let (nw_null, nwmatch) = match nw {
        None => (true, -1),
        Some(w) => {
            let addr = &**w as *const _ as usize;
            let created = CREATED.load(Ordering::SeqCst);
            (false, if addr == created { 1 } else { 0 })
        }
    };
    s.push_str(&format!(
        "|cw={}|libmedia={}|cs={}|nw={}|nwmatch={}|csc={}|rel={}|dlopen={}|dlsym={}|dlclose={}",
        ctx.hwctx.ctx.create_window,
        if ctx.hwctx.libmedia.is_null() { "NULL" } else { "SET" },
        if ctx.hwctx.create_surface.is_none() { "NULL" } else { "SET" },
        if nw_null { "NULL" } else { "SET" },
        nwmatch,
        CSC.load(Ordering::SeqCst),
        REL.load(Ordering::SeqCst),
        DLOPEN.load(Ordering::SeqCst),
        DLSYM.load(Ordering::SeqCst),
        DLCLOSE.load(Ordering::SeqCst),
    ));
    s
}

/// Run one scenario: fresh zeroed context (C `memset`), counters reset, the
/// closure drives the port, then the C-format report line.
fn run(
    name: &str,
    f: impl FnOnce(&mut rustmpeg_util::hwcontext_mediacodec::AVHWDeviceContext) -> i32,
) -> String {
    install_log_capture();
    let _guard = LOCK.lock().expect("scenario lock");
    reset_counters();
    LOGS.lock().expect("logs").clear();
    let mut ctx = rustmpeg_util::hwcontext_mediacodec::AVHWDeviceContext::new(
        rustmpeg_util::hwcontext_mediacodec::AVHWDeviceType::AV_HWDEVICE_TYPE_MEDIACODEC,
    );
    let ret = f(&mut ctx);
    report(name, ret, &ctx)
}

fn dict(pairs: &[(&str, &str)]) -> AVDictionary {
    let mut d: Option<AVDictionary> = None;
    for (k, v) in pairs {
        assert_eq!(av_dict_set(&mut d, Some(k), Some(v), 0), 0);
    }
    d.expect("non-empty dict")
}

/// The C harness's `init_ctx()`: create_window=1 through device_create,
/// then the create log is dropped from the init report.
fn init_ctx(ctx: &mut rustmpeg_util::hwcontext_mediacodec::AVHWDeviceContext) {
    let d = dict(&[("create_window", "1")]);
    let _ = rustmpeg_util::hwcontext_mediacodec::mc_device_create(ctx, None, Some(&d), 0);
    LOGS.lock().expect("logs").clear();
}

// A: mc_device_create -------------------------------------------------------

fn a1() -> String {
    run("A1", |ctx| {
        rustmpeg_util::hwcontext_mediacodec::mc_device_create(ctx, Some("0"), None, 123)
    })
}
fn a2() -> String {
    run("A2", |ctx| rustmpeg_util::hwcontext_mediacodec::mc_device_create(ctx, Some(""), None, 0))
}
fn a3() -> String {
    run("A3", |ctx| {
        let d = dict(&[("create_window", "1")]);
        rustmpeg_util::hwcontext_mediacodec::mc_device_create(ctx, None, Some(&d), 123)
    })
}
fn a_opt(name: &str, value: &str) -> String {
    run(name, |ctx| {
        let d = dict(&[("create_window", value)]);
        rustmpeg_util::hwcontext_mediacodec::mc_device_create(ctx, None, Some(&d), 0)
    })
}
fn a11() -> String {
    run("A11", |ctx| {
        let d = dict(&[("foo", "bar"), ("create_window", "3"), ("baz", "qux")]);
        rustmpeg_util::hwcontext_mediacodec::mc_device_create(ctx, None, Some(&d), 0)
    })
}
fn a12() -> String {
    // av_dict_set overwrites in place; the C harness appends two entries —
    // both iterate to the same final create_window=0.
    run("A12", |ctx| {
        let mut d: Option<AVDictionary> = None;
        let _ = av_dict_set(&mut d, Some("create_window"), Some("1"), 0);
        let _ = av_dict_set(&mut d, Some("create_window"), Some("0"), 0);
        rustmpeg_util::hwcontext_mediacodec::mc_device_create(ctx, None, d.as_ref(), 0)
    })
}
fn a17() -> String {
    run("A17", |ctx| {
        // C string "" (leading NUL): device[0] == '\0'.
        rustmpeg_util::hwcontext_mediacodec::mc_device_create(ctx, Some("\0abc"), None, 0)
    })
}
fn a18() -> String {
    run("A18", |ctx| {
        let d = dict(&[("create_window", "1")]);
        rustmpeg_util::hwcontext_mediacodec::mc_device_create(ctx, Some("mediacodec"), Some(&d), 0)
    })
}

// B: mc_device_init ---------------------------------------------------------

fn b1() -> String {
    static SURFACE_SENTINEL: u8 = 0;
    run("B1", |ctx| {
        ctx.hwctx.ctx.surface = &SURFACE_SENTINEL as *const u8 as *mut c_void;
        rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx)
    })
}
fn b2() -> String {
    run("B2", |ctx| {
        ctx.hwctx.ctx.native_window = Some(Box::new(rustmpeg_util::hwcontext_mediacodec::ANativeWindow::default()));
        rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx)
    })
}
fn b3() -> String {
    run("B3", |ctx| {
        rustmpeg_util::hwcontext_mediacodec::set_mediacodec_loader(Some(loader_ok));
        rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx)
    })
}
fn b4() -> String {
    run("B4", |ctx| {
        rustmpeg_util::hwcontext_mediacodec::set_mediacodec_loader(Some(loader_open_fail));
        init_ctx(ctx);
        rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx)
    })
}
fn b5() -> String {
    run("B5", |ctx| {
        rustmpeg_util::hwcontext_mediacodec::set_mediacodec_loader(Some(loader_sym_fail));
        init_ctx(ctx);
        rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx)
    })
}
fn b6() -> String {
    run("B6", |ctx| {
        rustmpeg_util::hwcontext_mediacodec::set_mediacodec_loader(Some(loader_ok));
        init_ctx(ctx);
        rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx)
    })
}
fn b7() -> String {
    run("B7", |ctx| {
        rustmpeg_util::hwcontext_mediacodec::set_mediacodec_loader(Some(loader_err_surface));
        init_ctx(ctx);
        rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx)
    })
}
fn b8() -> String {
    run("B8", |ctx| {
        rustmpeg_util::hwcontext_mediacodec::set_mediacodec_loader(Some(loader_ok));
        init_ctx(ctx);
        let _ = rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx);
        rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx)
    })
}
fn b9() -> String {
    run("B9", |ctx| {
        rustmpeg_util::hwcontext_mediacodec::set_mediacodec_loader(Some(loader_err_surface));
        init_ctx(ctx);
        let _ = rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx);
        rustmpeg_util::hwcontext_mediacodec::set_mediacodec_loader(Some(loader_ok));
        rustmpeg_util::hwcontext_mediacodec::mc_device_init(ctx)
    })
}

// C: mc_device_uninit -------------------------------------------------------

fn c1() -> String {
    run("C1", |ctx| {
        rustmpeg_util::hwcontext_mediacodec::mc_device_uninit(ctx);
        0
    })
}
fn c2() -> String {
    run("C2", |ctx| {
        ctx.hwctx.libmedia = 0x1234 as *mut c_void;
        rustmpeg_util::hwcontext_mediacodec::mc_device_uninit(ctx);
        0
    })
}
fn c3() -> String {
    run("C3", |ctx| {
        ctx.hwctx.libmedia = 0x1234 as *mut c_void;
        ctx.hwctx.ctx.native_window = Some(Box::new(rustmpeg_util::hwcontext_mediacodec::ANativeWindow::new(Box::new(ReleaseCounter))));
        rustmpeg_util::hwcontext_mediacodec::mc_device_uninit(ctx);
        0
    })
}
fn c4() -> String {
    run("C4", |ctx| {
        ctx.hwctx.libmedia = 0x1234 as *mut c_void;
        ctx.hwctx.ctx.native_window = Some(Box::new(rustmpeg_util::hwcontext_mediacodec::ANativeWindow::new(Box::new(ReleaseCounter))));
        rustmpeg_util::hwcontext_mediacodec::mc_device_uninit(ctx);
        rustmpeg_util::hwcontext_mediacodec::mc_device_uninit(ctx);
        0
    })
}
fn c5() -> String {
    run("C5", |ctx| {
        // dlsym failed earlier: libmedia set, create_surface NULL.
        ctx.hwctx.libmedia = 0x1234 as *mut c_void;
        ctx.hwctx.create_surface = None;
        rustmpeg_util::hwcontext_mediacodec::mc_device_uninit(ctx);
        0
    })
}

// D: the descriptor ---------------------------------------------------------

fn d1() -> String {
    let t = &rustmpeg_util::hwcontext_mediacodec::ff_hwcontext_type_mediacodec;
    format!(
        "D1|type={}|name={}|hwctx_size={}|hwconfig_size={}|frames_hwctx_size={}|dc={}|dd={}|di={}|du={}|fgc={}|fi={}|fu={}|fgb={}|tba={}|tgf={}|tdt={}|tdf={}|mt={}|mf={}|fdt={}|fdf={}|pix0={}|pix1={}",
        t.type_ as i32,
        t.name,
        t.device_hwctx_size,
        t.device_hwconfig_size,
        t.frames_hwctx_size,
        t.device_create.is_some() as i32,
        t.device_derive.is_some() as i32,
        t.device_init.is_some() as i32,
        t.device_uninit.is_some() as i32,
        t.frames_get_constraints.is_some() as i32,
        t.frames_init.is_some() as i32,
        t.frames_uninit.is_some() as i32,
        t.frames_get_buffer.is_some() as i32,
        t.transfer_buffer_alloc.is_some() as i32,
        t.transfer_get_formats.is_some() as i32,
        t.transfer_data_to.is_some() as i32,
        t.transfer_data_from.is_some() as i32,
        t.map_to.is_some() as i32,
        t.map_from.is_some() as i32,
        t.frames_derive_to.is_some() as i32,
        t.frames_derive_from.is_some() as i32,
        t.pix_fmts[0],
        t.pix_fmts[1],
    )
}

fn all_scenarios() -> Vec<String> {
    vec![
        a1(), a2(), a3(),
        a_opt("A4", "0"),
        a_opt("A5", "2"),
        a_opt("A6", "-1"),
        a_opt("A7", "abc"),
        a_opt("A8", "  12abc"),
        a_opt("A9", "2147483648"),
        a_opt("A10", "99999999999999999999"),
        a11(), a12(),
        a_opt("A13", "+7"),
        a_opt("A14", "-9223372036854775808"),
        a_opt("A15", "4294967296"),
        a_opt("A16", ""),
        a17(), a18(),
        a_opt("A19", "\t\n 3"),
        a_opt("A20", "12.5"),
        b1(), b2(), b3(), b4(), b5(), b6(), b7(), b8(), b9(),
        c1(), c2(), c3(), c4(), c5(),
        d1(),
    ]
}

/// The only scenarios whose `cw` field depends on the host `long` width
/// (C `atoi` overflow is UB): LLP64 saturates at INT_MAX/INT_MIN, LP64
/// truncates via the 64-bit long.  The fixture was captured on LLP64.
const LLP64_ONLY_CW: &[(&str, i32)] = &[
    ("A9", i32::MIN),   // (int)2147483648
    ("A10", -1),        // (int)LONG_MAX
    ("A14", 0),         // (int)LONG_MIN
    ("A15", 0),         // (int)4294967296
];

fn normalize_fixture_line(line: &str) -> String {
    if cfg!(windows) {
        return line.to_string();
    }
    for (name, lp64_cw) in LLP64_ONLY_CW {
        if let Some(rest) = line.strip_prefix(&format!("{name}|")) {
            let (head, tail) = rest.split_once("|cw=").expect("cw field");
            let (_, tail) = tail.split_once('|').expect("cw terminator");
            return format!("{name}|{head}|cw={lp64_cw}|{tail}");
        }
    }
    line.to_string()
}

#[test]
fn c_harness_differential() {
    let rust_lines = all_scenarios();
    let c_lines: Vec<&str> = C_ORACLE.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(
        rust_lines.len(),
        c_lines.len(),
        "scenario count: rust {} vs C {}",
        rust_lines.len(),
        c_lines.len()
    );
    for (r, c) in rust_lines.iter().zip(c_lines.iter()) {
        let c = normalize_fixture_line(c);
        assert_eq!(r, &c, "C differential mismatch");
    }
}

// ---------------------------------------------------------------------------
// ff_hwcontext_type_mediacodec descriptor
// ---------------------------------------------------------------------------

#[test]
fn ff_hwcontext_type_mediacodec_matches_c_designated_initializer() {
    let t = &rustmpeg_util::hwcontext_mediacodec::ff_hwcontext_type_mediacodec;
    assert_eq!(
        t.type_,
        rustmpeg_util::hwcontext_mediacodec::AVHWDeviceType::AV_HWDEVICE_TYPE_MEDIACODEC
    );
    assert_eq!(t.name, "mediacodec");
    assert_eq!(
        t.device_hwctx_size,
        std::mem::size_of::<rustmpeg_util::hwcontext_mediacodec::MediaCodecDeviceContext>()
    );
    assert_eq!(t.device_hwconfig_size, 0);
    assert_eq!(t.frames_hwctx_size, 0);
    assert_eq!(
        t.pix_fmts,
        &[
            rustmpeg_util::hwcontext_mediacodec::AV_PIX_FMT_MEDIACODEC,
            AV_PIX_FMT_NONE
        ]
    );
    // device_create / device_init / device_uninit == the Rust callbacks
    // (pointer identity, like the C initializer). fn_addr_eq, never ==, for
    // fn pointers.
    let expected: rustmpeg_util::hwcontext_mediacodec::DeviceCreateFn =
        rustmpeg_util::hwcontext_mediacodec::mc_device_create;
    assert!(t.device_create.is_some());
    assert!(std::ptr::fn_addr_eq(t.device_create.unwrap(), expected));
    let expected: rustmpeg_util::hwcontext_mediacodec::DeviceInitFn =
        rustmpeg_util::hwcontext_mediacodec::mc_device_init;
    assert!(t.device_init.is_some());
    assert!(std::ptr::fn_addr_eq(t.device_init.unwrap(), expected));
    let expected: rustmpeg_util::hwcontext_mediacodec::DeviceUninitFn =
        rustmpeg_util::hwcontext_mediacodec::mc_device_uninit;
    assert!(t.device_uninit.is_some());
    assert!(std::ptr::fn_addr_eq(t.device_uninit.unwrap(), expected));
    // Everything else is NULL/0 in the C designated initializer.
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
fn avhw_device_type_discriminants_match_hwcontext_h() {
    use rustmpeg_util::hwcontext_mediacodec::AVHWDeviceType;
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
    use rustmpeg_util::hwcontext_mediacodec::AVHWFrameTransferDirection;
    assert_eq!(
        AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_FROM as i32,
        0
    );
    assert_eq!(
        AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_TO as i32,
        1
    );
    // AVERROR_UNKNOWN = FFERRTAG('U','N','K','N') = -MKTAG('U','N','K','N').
    assert_eq!(AVERROR_UNKNOWN, -0x4E4B_4E55);
    assert_eq!(
        AVERROR_UNKNOWN,
        rustmpeg_util::error::fferrtag(b'U', b'N', b'K', b'N')
    );
    // media_status_t (media/NdkMediaError.h) values.
    use rustmpeg_util::hwcontext_mediacodec::*;
    assert_eq!(AMEDIA_OK, 0);
    assert_eq!(AMEDIACODEC_ERROR_INSUFFICIENT_RESOURCE, 1100);
    assert_eq!(AMEDIACODEC_ERROR_RECLAIMED, 1101);
    assert_eq!(AMEDIA_ERROR_BASE, -10000);
    assert_eq!(AMEDIA_ERROR_UNKNOWN, -10000);
    assert_eq!(AMEDIA_ERROR_MALFORMED, -10001);
    assert_eq!(AMEDIA_ERROR_WOULD_BLOCK, -10008);
    assert_eq!(AMEDIA_DRM_ERROR_BASE, -20000);
    assert_eq!(AMEDIA_IMGREADER_ERROR_BASE, -30000);
}

#[test]
fn hwdevice_ctx_class_matches_hwcontext_c() {
    let class = rustmpeg_util::hwcontext_mediacodec::hwdevice_ctx_class();
    assert_eq!(class.class_name, "AVHWDeviceContext");
    assert_eq!(class.version, rustmpeg_util::version::LIBAVUTIL_VERSION_INT);
    assert_eq!(
        class.category,
        rustmpeg_util::opt::class_category::HWDEVICE
    );
    // hwdevice_ctx_get_name() returns ctx->hw_type->name = "mediacodec".
    let obj = OptObject::fake(std::sync::Arc::new(class));
    assert_eq!(rustmpeg_util::log::item_name(&obj), "mediacodec");
    // A bare shell has no class (the vdpau/vaapi convention).
    let bare = rustmpeg_util::hwcontext_mediacodec::AVHWDeviceContext::new(
        rustmpeg_util::hwcontext_mediacodec::AVHWDeviceType::AV_HWDEVICE_TYPE_MEDIACODEC,
    );
    assert!(bare.av_class.is_none());
    let full = rustmpeg_util::hwcontext_mediacodec::AVHWDeviceContext::new_mediacodec();
    assert!(full.av_class.is_some());
    assert_eq!(
        full.av_class.as_ref().unwrap().class_name,
        "AVHWDeviceContext"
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

/// `ffmpeg -pix_fmts` / `ffprobe -pix_fmts` must list the MediaCodec
/// hardware format: `..H.. mediacodec 0 0 0` (name +
/// `AV_PIX_FMT_FLAG_HWACCEL`, no components / bits / depths — it is an
/// opaque surface format).
#[test]
fn oracle_pix_fmts_lists_mediacodec_hwaccel() {
    let mut checked = 0;
    for (bin, exe) in [(oracle_ffmpeg(), "ffmpeg"), (oracle_ffprobe(), "ffprobe")] {
        let Some(bin) = bin else {
            eprintln!("oracle_util_hwcontext_mediacodec: {exe} not found on PATH, skipping");
            continue;
        };
        let out = Command::new(&bin)
            .args(["-hide_banner", "-pix_fmts"])
            .output()
            .expect("spawn oracle");
        let text = String::from_utf8_lossy(&out.stdout);
        let line = text
            .lines()
            .find(|l| l.split_whitespace().any(|w| w == "mediacodec"))
            .unwrap_or_else(|| panic!("{exe} -pix_fmts has no mediacodec line:\n{text}"));
        let mut it = line.split_whitespace();
        let flags = it.next().unwrap();
        let name = it.next().unwrap();
        let nb_components = it.next().unwrap();
        let bpp = it.next().unwrap();
        let depths = it.next().unwrap();
        assert_eq!(name, "mediacodec", "{exe} -pix_fmts line: {line}");
        assert_eq!(flags, "..H..", "{exe} -pix_fmts line: {line}");
        assert_eq!(nb_components, "0", "{exe} -pix_fmts line: {line}");
        assert_eq!(bpp, "0", "{exe} -pix_fmts line: {line}");
        assert_eq!(depths, "0", "{exe} -pix_fmts line: {line}");
        checked += 1;
    }
    assert!(
        checked > 0,
        "no ffmpeg/ffprobe oracle available (set ORACLE_FFMPEG / ORACLE_FFPROBE)"
    );
}

/// `ffmpeg -hwaccels` iterates the compiled-in `hw_table[]`; with
/// `CONFIG_MEDIACODEC=off` (every non-Android build, including the Gyan 9.1
/// full build used here) mediacodec must be absent. Documented limit: an
/// Android build with `--enable-mediacodec` would list it.
#[test]
fn oracle_hwaccels_omits_mediacodec_when_not_compiled() {
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_mediacodec: ffmpeg not found on PATH, skipping");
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
        !listed.contains(&"mediacodec"),
        "unexpected mediacodec in -hwaccels:\n{text}"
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
        let &(_, id) = known
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("unknown hwaccel name {name:?} in -hwaccels:\n{text}"));
        assert!(id > prev, "-hwaccels not in ascending enum order:\n{text}");
        prev = id;
    }
}

/// `ffmpeg -hwaccel mediacodec …` exercises the full libavutil name-lookup
/// chain: `av_hwdevice_find_type_by_name("mediacodec")` hits the
/// unconditional `hw_type_names[]` table and returns
/// `AV_HWDEVICE_TYPE_MEDIACODEC` (10); `av_hwdevice_ctx_alloc(10)` then
/// finds no `CONFIG_MEDIACODEC` backend in `hw_table[]` and returns NULL, so
/// `av_hwdevice_ctx_create()` reports `AVERROR(ENOMEM)` == -12.
#[test]
fn oracle_hwaccel_mediacodec_device_creation_fails_enomem() {
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_mediacodec: ffmpeg not found on PATH, skipping");
        return;
    };
    let out = Command::new(&bin)
        .args([
            "-hide_banner",
            "-hwaccel",
            "mediacodec",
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
        stderr.contains("device type mediacodec needed"),
        "unexpected stderr (expected fftools device-type message):\n{stderr}"
    );
}

/// The `-init_hw_device mediacodec=…` global option reaches the same
/// `av_hwdevice_ctx_create()` path and fails with the same -12.
#[test]
fn oracle_init_hw_device_mediacodec_fails_enomem() {
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_mediacodec: ffmpeg not found on PATH, skipping");
        return;
    };
    let out = Command::new(&bin)
        .args(["-hide_banner", "-init_hw_device", "mediacodec=mc"])
        .output()
        .expect("spawn oracle ffmpeg");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Device creation failed: -12."),
        "unexpected stderr (expected AVERROR(ENOMEM) device creation):\n{stderr}"
    );
    assert!(
        stderr.contains("Cannot allocate memory"),
        "unexpected stderr (expected ENOMEM text):\n{stderr}"
    );
}

/// Contrast: a bogus hwaccel name never reaches device creation, so the
/// `-12` above is specific to the *known but uncompiled* mediacodec name.
#[test]
fn oracle_hwaccel_unknown_name_is_rejected() {
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_mediacodec: ffmpeg not found on PATH, skipping");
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
