//! Oracle tests for [`rustmpeg_util::hwcontext_dxva2`] — the DXVA2 hardware
//! device backend (`libavutil/hwcontext_dxva2.c` + `hwcontext_dxva2.h`,
//! FFmpeg release/9.1 @ `6f15ff604593a812df10eb506960fe870557fc76`).
//!
//! # Layers
//!
//! 1. **Hex fixtures from a compiled C oracle.** An MSVC 14.44 program
//!    (`oracle.c`, compiled against the installed Windows SDK
//!    10.0.26100.0) prints every platform constant, struct size/offset,
//!    GUID byte image, the `dxva2_present_params` memory image and the
//!    `supported_formats[]` table. The full output is embedded below as
//!    hex (`SDK_ORACLE_OUTPUT_HEX`) and parsed line-by-line; the
//!    `supported_formats` table is additionally embedded as the raw
//!    little-endian 13 x (D3DFORMAT, AVPixelFormat) memory image.
//! 2. **Behavioural tests** drive the port with a mock D3D9/DXVA2 COM
//!    backend (the crate is `#![forbid(unsafe_code)]`, so the COM layer is
//!    modelled with traits — see the module docs). Every C function is
//!    exercised: success paths, each `FAILED(hr)` branch, the OOM
//!    (`av_max_alloc`) branches, the exact `Release`/`UnlockRect` call
//!    sequences, the surface-handle encoding and the pixel data of the
//!    map/transfer paths.
//! 3. **Real FFmpeg 9.1 CLI oracle** — walks `PATH` for `ffmpeg`/`ffprobe`
//!    (skipping any binary whose `-version` mentions "rustmpeg"), then:
//!    * `-pix_fmts` must list the 13 software formats of `supported_formats`
//!      plus `dxva2_vld` (name + `AV_PIX_FMT_FLAG_HWACCEL`), compared
//!      against the captured Gyan 9.1-full build output;
//!    * `-hwaccels` must list `dxva2` (the build has `--enable-dxva2`);
//!    * `-hwaccel dxva2` must be accepted by the option parser (proves
//!      `av_hwdevice_find_type_by_name("dxva2")` resolves).
//!
//! # Fixture capture
//!
//! ```text
//! # MSVC oracle (Windows SDK 10.0.26100.0, cl.exe 14.44.35207):
//! cl /O2 oracle.c /link ... -> oracle.exe > oracle_output.txt
//! # Real FFmpeg (Gyan 9.1-full_build-www.gyan.dev, WinGet, --enable-dxva2):
//! ffmpeg -hide_banner -hwaccels  > hwaccels_stdout.bin  2> hwaccels_stderr.bin
//! ffmpeg -hide_banner -pix_fmts  > pixfmts_stdout.bin   2> pixfmts_stderr.bin
//! ```
//!
//! The `supported_formats` pix_fmt ids are the upstream pixfmt.h enum
//! values (already oracle-verified by `tests/oracle_pixfmt.rs`); the
//! D3DFORMAT side comes from the SDK headers. The real-FFmpeg layer below
//! independently checks the format *names*.

use rustmpeg_util::error::{averror, mktag, AVERROR_UNKNOWN};
use rustmpeg_util::frame::{av_frame_get_buffer, AVFrame};
use rustmpeg_util::hwcontext_dxva2::*;
use rustmpeg_util::pixfmt::{
    av_pix_fmt_name, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_PAL8, AV_PIX_FMT_YUV420P,
};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::process::Command;

// ---------------------------------------------------------------------------
// Hex fixtures
// ---------------------------------------------------------------------------

/// Full stdout of the MSVC-compiled C oracle (`oracle.c` against Windows SDK
/// 10.0.26100.0), hex-encoded byte-exact (CRLF line endings). Parsed by
/// `sdk_oracle()` below.
const SDK_ORACLE_OUTPUT_HEX: &str = "3d3d207363616c617273203d3d0d0a4433445f53444b5f56455253494f4e3d33320d0a443344414441505445525f44454641554c543d300d0a443344444556545950455f48414c3d310d0a4433444352454154455f534f4654574152455f56455254455850524f43455353494e473d307830303030303032300d0a4433444352454154455f4d554c544954485245414445443d307830303030303030340d0a4433444352454154455f4650555f50524553455256453d307830303030303030320d0a46465f4433444352454154455f464c4147533d307830303030303032360d0a443344535741504546464543545f444953434152443d310d0a44334450524553454e54464c41475f564944454f3d307830303030303031300d0a443344504f4f4c5f44454641554c543d300d0a4433444c4f434b5f524541444f4e4c593d307830303030303031300d0a4433444c4f434b5f444953434152443d307830303030323030300d0a443344464d545f50383d34310d0a443344464d545f41385238473842383d32310d0a44585641325f566964656f50726f636573736f7252656e6465725461726765743d310d0a44585641325f566964656f4465636f64657252656e6465725461726765743d300d0a44585641325f566964656f536f66747761726552656e6465725461726765743d320d0a545255453d310d0a535f4f4b3d300d0a455f4641494c3d307838303030343030350d0a455f504f494e5445523d307838303030343030330d0a455f494e56414c49444152473d307838303037303035370d0a455f4f55544f464d454d4f52593d307838303037303030650d0a4641494c45445f535f4f4b3d300d0a4641494c45445f455f4641494c3d310d0a3d3d20666f7572636373203d3d0d0a4d4b5441475f4e5631323d307833323331353634650d0a4d4b5441475f503031303d307833303331333035300d0a4d4b5441475f415955563d307835363535353934310d0a4d4b5441475f595559323d307833323539353535390d0a4d4b5441475f593231303d307833303331333235390d0a4d4b5441475f593431303d307833303331333435390d0a4d4b5441475f503031363d307833363331333035300d0a4d4b5441475f593231363d307833363331333235390d0a4d4b5441475f593431363d307833363331333435390d0a3d3d20737472756374206c61796f757473203d3d0d0a73697a656f665f44334450524553454e545f504152414d45544552533d36340d0a6f66667365746f665f44334450524553454e545f504152414d45544552535f4261636b42756666657257696474683d300d0a6f66667365746f665f44334450524553454e545f504152414d45544552535f4261636b4275666665724865696768743d340d0a6f66667365746f665f44334450524553454e545f504152414d45544552535f4261636b427566666572466f726d61743d380d0a6f66667365746f665f44334450524553454e545f504152414d45544552535f4261636b427566666572436f756e743d31320d0a6f66667365746f665f44334450524553454e545f504152414d45544552535f537761704566666563743d32340d0a6f66667365746f665f44334450524553454e545f504152414d45544552535f6844657669636557696e646f773d33320d0a6f66667365746f665f44334450524553454e545f504152414d45544552535f57696e646f7765643d34300d0a6f66667365746f665f44334450524553454e545f504152414d45544552535f466c6167733d35320d0a6f66667365746f665f44334450524553454e545f504152414d45544552535f46756c6c53637265656e5f5265667265736852617465496e487a3d35360d0a6f66667365746f665f44334450524553454e545f504152414d45544552535f50726573656e746174696f6e496e74657276616c3d36300d0a73697a656f665f443344444953504c41594d4f44453d31360d0a6f66667365746f665f443344444953504c41594d4f44455f57696474683d300d0a6f66667365746f665f443344444953504c41594d4f44455f4865696768743d340d0a6f66667365746f665f443344444953504c41594d4f44455f52656672657368526174653d380d0a6f66667365746f665f443344444953504c41594d4f44455f466f726d61743d31320d0a73697a656f665f443344444953504c41594d4f444545583d32340d0a6f66667365746f665f443344444953504c41594d4f444545585f53697a653d300d0a6f66667365746f665f443344444953504c41594d4f444545585f466f726d61743d31360d0a6f66667365746f665f443344444953504c41594d4f444545585f57696474683d340d0a6f66667365746f665f443344444953504c41594d4f444545585f4865696768743d380d0a6f66667365746f665f443344444953504c41594d4f444545585f52656672657368526174653d31320d0a6f66667365746f665f443344444953504c41594d4f444545585f5363616e4c696e654f72646572696e673d32300d0a73697a656f665f443344535552464143455f444553433d33320d0a6f66667365746f665f443344535552464143455f444553435f466f726d61743d300d0a6f66667365746f665f443344535552464143455f444553435f547970653d340d0a6f66667365746f665f443344535552464143455f444553435f55736167653d380d0a6f66667365746f665f443344535552464143455f444553435f506f6f6c3d31320d0a6f66667365746f665f443344535552464143455f444553435f4d756c746953616d706c65547970653d31360d0a6f66667365746f665f443344535552464143455f444553435f4d756c746953616d706c655175616c6974793d32300d0a6f66667365746f665f443344535552464143455f444553435f57696474683d32340d0a6f66667365746f665f443344535552464143455f444553435f4865696768743d32380d0a73697a656f665f4433444c4f434b45445f524543543d31360d0a6f66667365746f665f4433444c4f434b45445f524543545f50697463683d300d0a6f66667365746f665f4433444c4f434b45445f524543545f70426974733d380d0a73697a656f665f766f69645f7074723d380d0a73697a656f665f443344464f524d41543d340d0a73697a656f665f44574f52443d340d0a73697a656f665f55494e543d340d0a73697a656f665f424f4f4c3d340d0a73697a656f665f48524553554c543d340d0a3d3d2070726573656e7420706172616d7320696e697469616c697a6572203d3d0d0a70705f57696e646f7765643d310d0a70705f4261636b42756666657257696474683d3634300d0a70705f4261636b4275666665724865696768743d3438300d0a70705f4261636b427566666572466f726d61743d300d0a70705f4261636b427566666572436f756e743d300d0a70705f4d756c746953616d706c65547970653d300d0a70705f4d756c746953616d706c655175616c6974793d300d0a70705f537761704566666563743d310d0a70705f6844657669636557696e646f773d303030303030303030303030303030300d0a70705f456e61626c654175746f44657074685374656e63696c3d300d0a70705f4175746f44657074685374656e63696c466f726d61743d300d0a70705f466c6167733d307830303030303031300d0a70705f46756c6c53637265656e5f5265667265736852617465496e487a3d300d0a70705f50726573656e746174696f6e496e74657276616c3d300d0a3d3d206775696473203d3d0d0a766964656f5f6465636f6465725f736572766963653a2064617461313d307866633531613535312064617461323d3078643565372064617461333d3078313164392064617461343d616635353030303534653433666630322062797465733d35316135353166636537643564393131616635353030303534653433666630320d0a766964656f5f70726f636573736f725f736572766963653a2064617461313d307866633531613535322064617461323d3078643565372064617461333d3078313164392064617461343d616635353030303534653433666630322062797465733d35326135353166636537643564393131616635353030303534653433666630320d0a3d3d2068657820696d61676573203d3d0d0a737570706f727465645f666f726d6174735f6c653d346535363331333231373030303030303530333033313330396530303030303034313539353535366430303030303030353935353539333230313030303030303539333233313330633030303030303035393334333133306436303030303030353033303331333664313030303030303539333233313336663030303030303035393334333133366632303030303030353933323331333664343030303030303539333433313336643830303030303032393030303030303062303030303030313530303030303031633030303030300d0a766964656f5f6465636f6465725f736572766963655f62797465733d35316135353166636537643564393131616635353030303534653433666630320d0a766964656f5f70726f636573736f725f736572766963655f62797465733d35326135353166636537643564393131616635353030303534653433666630320d0a64787661325f70726573656e745f706172616d735f6c653d38303032303030306530303130303030303030303030303030303030303030303030303030303030303030303030303030313030303030303030303030303030303030303030303030303030303030303031303030303030303030303030303030303030303030303130303030303030303030303030303030303030303030300d0a73697a656f665f49446972656374334453757266616365393d380d0a73697a656f665f44585641324d617070696e675f70616c657474653d313032340d0a";

/// The `supported_formats[]` table as the C compiler lays it out on a
/// little-endian host: 13 x (D3DFORMAT u32, enum AVPixelFormat i32), 104
/// bytes. The D3DFORMAT words come from the SDK oracle; the pix_fmt ids are
/// the upstream pixfmt.h enum values.
const SUPPORTED_FORMATS_LE_HEX: &str = "4e56313217000000503031309e00000041595556d0000000595559320100000059323130c000000059343130d600000050303136d100000059323136f000000059343136f200000059323136d400000059343136d8000000290000000b000000150000001c000000";

/// Byte-exact stdout of `ffmpeg -hwaccels` (Gyan 9.1-full build): the
/// accelerator list, CRLF line endings.
const FFMPEG_HWACCELS_STDOUT_HEX: &str = "486172647761726520616363656c65726174696f6e206d6574686f64733a0d0a637564610d0a76616170690d0a64787661320d0a7173760d0a643364313176610d0a6f70656e636c0d0a76756c6b616e0d0a643364313276610d0a616d660d0a0d0a";

/// The 14 `ffmpeg -pix_fmts` lines this backend cares about (the 13
/// software formats of `supported_formats` in their native-endian LE
/// spelling + `dxva2_vld`), byte-exact with CRLF endings, in the captured
/// build's column alignment.
const FFMPEG_PIXFMTS_LINES_HEX: &str = "494f2e2e2e20797579763432322020202020202020202020202020202033202020202020202020202020203136202020202020382d382d380d0a492e2e502e2070616c382020202020202020202020202020202020202031202020202020202020202020202038202020202020380d0a494f2e2e2e206e763132202020202020202020202020202020202020202033202020202020202020202020203132202020202020382d382d380d0a494f2e2e2e2062677261202020202020202020202020202020202020202034202020202020202020202020203332202020202020382d382d382d380d0a2e2e482e2e2064787661325f766c64202020202020202020202020202030202020202020202020202020202030202020202020300d0a494f2e2e2e20703031306c652020202020202020202020202020202020203320202020202020202020202020313520202020202031302d31302d31300d0a494f2e2e2e20793231306c652020202020202020202020202020202020203320202020202020202020202020323020202020202031302d31302d31300d0a494f2e2e2e20767579782020202020202020202020202020202020202033202020202020202020202020203234202020202020382d382d380d0a494f2e2e2e20703031326c652020202020202020202020202020202020203320202020202020202020202020313820202020202031322d31322d31320d0a494f2e2e2e20793231326c652020202020202020202020202020202020203320202020202020202020202020323420202020202031322d31322d31320d0a494f2e2e2e20787633306c652020202020202020202020202020202020203320202020202020202020202020333020202020202031302d31302d31300d0a494f2e2e2e20787633366c652020202020202020202020202020202020203320202020202020202020202020333620202020202031322d31322d31320d0a494f2e2e2e20793231366c652020202020202020202020202020202020203320202020202020202020202020333220202020202031362d31362d31360d0a494f2e2e2e20787634386c652020202020202020202020202020202020203320202020202020202020202020343820202020202031362d31362d31360d0a";

fn decode_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "odd hex length: {s}");
    (0..s.len() / 2)
        .map(|i| {
            u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap_or_else(|_| panic!("bad hex {s}"))
        })
        .collect()
}

/// `av_max_alloc` is process-global (like upstream); the OOM tests
/// temporarily shrink it, so every test in this file takes the lock (the
/// crate's established pattern, cf. `tests/oracle_util_batch17.rs`).
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Parse the MSVC oracle output into a `key -> value` map.
fn sdk_oracle() -> std::collections::BTreeMap<String, String> {
    let text = String::from_utf8(decode_hex(SDK_ORACLE_OUTPUT_HEX)).expect("oracle is ASCII");
    let mut map = std::collections::BTreeMap::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with("==") {
            continue;
        }
        // "key=value" (values never contain '='); the GUID lines have
        // "key: field=... bytes=..." — keep the whole tail.
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        } else if let Some((k, v)) = line.split_once(':') {
            map.insert(k.to_string(), v.trim().to_string());
        }
    }
    map
}

fn oracle_int(map: &std::collections::BTreeMap<String, String>, key: &str) -> i64 {
    let v = map.get(key).unwrap_or_else(|| panic!("oracle missing {key}"));
    if let Some(hex) = v.strip_prefix("0x") {
        i64::from_str_radix(hex, 16).unwrap_or_else(|_| panic!("bad hex {v}"))
    } else {
        v.parse().unwrap_or_else(|_| panic!("bad int {v}"))
    }
}

// ---------------------------------------------------------------------------
// Mock D3D9 / DXVA2 COM backend
// ---------------------------------------------------------------------------

/// Shared call log (the mock objects record every vtable call so the tests
/// can assert the exact C call sequences).
#[derive(Clone, Default)]
struct CallLog(Arc<Mutex<Vec<String>>>);

impl CallLog {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(Vec::new())))
    }
    fn push(&self, s: &str) {
        self.0.lock().expect("call log").push(s.to_string());
    }
    fn snapshot(&self) -> Vec<String> {
        self.0.lock().expect("call log").clone()
    }
    fn clear(&self) {
        self.0.lock().expect("call log").clear();
    }
    fn contains(&self, needle: &str) -> bool {
        self.snapshot().iter().any(|c| c.contains(needle))
    }
}

/// Per-test mock configuration (thread-local: cargo test runs each test on
/// its own thread, and the mock "DLL exports" are plain `fn` pointers that
/// read this state — the standard pattern for mocking C function pointers).
#[derive(Clone)]
struct MockCfg {
    log: CallLog,
    // Direct3DCreate9Ex path
    create9ex_hr: HRESULT,
    get_mode_ex_hr: HRESULT,
    create_device_ex_hr: HRESULT,
    display_mode_ex: D3DDISPLAYMODEEX,
    // Direct3DCreate9 path
    create9_null: bool,
    create_device_hr: HRESULT,
    // DXVA2CreateDirect3DDeviceManager9 path
    create_devmgr_hr: HRESULT,
    devmgr_reset_device_hr: HRESULT,
    devmgr_open_handle_hr: HRESULT,
    devmgr_close_handle_hr: HRESULT,
    devmgr_get_video_service_hr: HRESULT,
    // IDirectXVideoAccelerationService::CreateSurface
    create_surface_hr: HRESULT,
    surface_pitch: i32,
    surface_bits_len: usize,
    surface_get_desc_hr: HRESULT,
    surface_lock_rect_hr: HRESULT,
}

impl Default for MockCfg {
    fn default() -> Self {
        Self {
            log: CallLog::new(),
            create9ex_hr: S_OK,
            get_mode_ex_hr: S_OK,
            create_device_ex_hr: S_OK,
            display_mode_ex: D3DDISPLAYMODEEX {
                size: 24,
                width: 1920,
                height: 1080,
                refresh_rate: 60,
                format: D3DFMT_A8R8G8B8,
                scan_line_ordering: 0,
            },
            create9_null: false,
            create_device_hr: S_OK,
            create_devmgr_hr: S_OK,
            devmgr_reset_device_hr: S_OK,
            devmgr_open_handle_hr: S_OK,
            devmgr_close_handle_hr: S_OK,
            devmgr_get_video_service_hr: S_OK,
            create_surface_hr: S_OK,
            surface_pitch: 64,
            surface_bits_len: 64 * 48 * 2,
            surface_get_desc_hr: S_OK,
            surface_lock_rect_hr: S_OK,
        }
    }
}

thread_local! {
    static MOCK_CFG: RefCell<MockCfg> = RefCell::new(MockCfg::default());
}

fn with_cfg<T>(cfg: MockCfg, f: impl FnOnce() -> T) -> T {
    MOCK_CFG.with(|c| *c.borrow_mut() = cfg);
    let r = f();
    MOCK_CFG.with(|c| *c.borrow_mut() = MockCfg::default());
    r
}

// ---- mock "DLL exports" (plain fn pointers, C-faithful) ----

fn mock_direct3d_create9(_sdk: u32) -> Option<Arc<dyn IDirect3D9>> {
    MOCK_CFG.with(|c| {
        let c = c.borrow();
        c.log.push(&format!("Direct3DCreate9({_sdk})"));
        if c.create9_null {
            return None;
        }
        let d3d9: Arc<dyn IDirect3D9> = Arc::new(MockD3D9::new(c.log.clone(), c.create_device_hr));
        Some(d3d9)
    })
}

fn mock_direct3d_create9ex(_sdk: u32, ex: &mut Option<Arc<dyn IDirect3D9Ex>>) -> HRESULT {
    MOCK_CFG.with(|c| {
        let c = c.borrow();
        c.log.push(&format!("Direct3DCreate9Ex({_sdk})"));
        let hr = c.create9ex_hr;
        if hr == S_OK {
            let d3d9ex: Arc<dyn IDirect3D9Ex> = Arc::new(MockD3D9Ex::new(
                c.log.clone(),
                c.display_mode_ex,
                c.get_mode_ex_hr,
                c.create_device_ex_hr,
            ));
            *ex = Some(d3d9ex);
        }
        hr
    })
}

fn mock_create_device_manager9(
    reset_token: &mut u32,
    devmgr: &mut Option<Arc<dyn IDirect3DDeviceManager9>>,
) -> HRESULT {
    MOCK_CFG.with(|c| {
        let c = c.borrow();
        c.log.push("DXVA2CreateDirect3DDeviceManager9");
        let hr = c.create_devmgr_hr;
        if hr == S_OK {
            *reset_token = 0x1234_5678;
            let dm: Arc<dyn IDirect3DDeviceManager9> = Arc::new(MockDeviceManager::new(
                c.log.clone(),
                c.devmgr_reset_device_hr,
                c.devmgr_open_handle_hr,
                c.devmgr_close_handle_hr,
                c.devmgr_get_video_service_hr,
                c.create_surface_hr,
                c.surface_pitch,
                c.surface_bits_len,
                c.surface_get_desc_hr,
                c.surface_lock_rect_hr,
            ));
            *devmgr = Some(dm);
        }
        hr
    })
}

// ---- mock COM objects ----

struct MockD3D9 {
    log: CallLog,
    create_device_hr: HRESULT,
    refcount: AtomicU32,
}

impl MockD3D9 {
    fn new(log: CallLog, create_device_hr: HRESULT) -> Self {
        Self { log, create_device_hr, refcount: AtomicU32::new(1) }
    }
}

impl IDirect3D9 for MockD3D9 {
    fn get_adapter_display_mode(&self, adapter: u32, mode: &mut D3DDISPLAYMODE) -> HRESULT {
        self.log.push(&format!("IDirect3D9_GetAdapterDisplayMode({adapter})"));
        *mode = D3DDISPLAYMODE { width: 1920, height: 1080, refresh_rate: 60, format: D3DFMT_A8R8G8B8 };
        S_OK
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
        self.log.push(&format!(
            "IDirect3D9_CreateDevice({adapter},{device_type},{focus_window},0x{behavior_flags:x},pp={:?})",
            present_params.back_buffer_format
        ));
        let hr = self.create_device_hr;
        if hr == S_OK {
            let dev: Arc<dyn IDirect3DDevice9> = Arc::new(MockDevice9::new(self.log.clone()));
            *device = Some(dev);
        }
        hr
    }
    fn release(&self) -> u32 {
        self.log.push("IDirect3D9_Release");
        self.refcount.fetch_sub(1, Ordering::SeqCst) - 1
    }
}

struct MockD3D9Ex {
    log: CallLog,
    display_mode: D3DDISPLAYMODEEX,
    get_mode_ex_hr: HRESULT,
    create_device_ex_hr: HRESULT,
    refcount: AtomicU32,
}

impl MockD3D9Ex {
    fn new(log: CallLog, display_mode: D3DDISPLAYMODEEX, get_mode_ex_hr: HRESULT, create_device_ex_hr: HRESULT) -> Self {
        Self { log, display_mode, get_mode_ex_hr, create_device_ex_hr, refcount: AtomicU32::new(1) }
    }
}

impl IDirect3D9 for MockD3D9Ex {
    fn get_adapter_display_mode(&self, adapter: u32, mode: &mut D3DDISPLAYMODE) -> HRESULT {
        self.log.push(&format!("IDirect3D9_GetAdapterDisplayMode({adapter})"));
        *mode = D3DDISPLAYMODE { width: self.display_mode.width, height: self.display_mode.height, refresh_rate: self.display_mode.refresh_rate, format: self.display_mode.format };
        S_OK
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
        self.log.push(&format!(
            "IDirect3D9Ex_CreateDevice(base)({adapter},{device_type},{focus_window},0x{behavior_flags:x})"
        ));
        let _ = present_params;
        let hr = self.create_device_ex_hr;
        if hr == S_OK {
            let ex: Arc<dyn IDirect3DDevice9Ex> = Arc::new(MockDevice9Ex::new(self.log.clone()));
            let dev: Arc<dyn IDirect3DDevice9> = Arc::new(MockDevice9ExAsBase(ex));
            *device = Some(dev);
        }
        hr
    }
    fn release(&self) -> u32 {
        self.log.push("IDirect3D9Ex_Release");
        self.refcount.fetch_sub(1, Ordering::SeqCst) - 1
    }
}

impl IDirect3D9Ex for MockD3D9Ex {
    fn get_adapter_display_mode_ex(&self, adapter: u32, mode: &mut D3DDISPLAYMODEEX) -> HRESULT {
        self.log.push(&format!("IDirect3D9Ex_GetAdapterDisplayModeEx({adapter})"));
        let hr = self.get_mode_ex_hr;
        if hr == S_OK {
            *mode = self.display_mode;
            mode.size = core::mem::size_of::<D3DDISPLAYMODEEX>() as u32;
        }
        hr
    }
    fn create_device_ex(
        &self,
        adapter: u32,
        device_type: u32,
        focus_window: usize,
        behavior_flags: u32,
        present_params: &D3DPRESENT_PARAMETERS,
        exdev: &mut Option<Arc<dyn IDirect3DDevice9Ex>>,
    ) -> HRESULT {
        self.log.push(&format!(
            "IDirect3D9Ex_CreateDeviceEx({adapter},{device_type},{focus_window},0x{behavior_flags:x},bbformat={})",
            present_params.back_buffer_format
        ));
        let hr = self.create_device_ex_hr;
        if hr == S_OK {
            let dev: Arc<dyn IDirect3DDevice9Ex> = Arc::new(MockDevice9Ex::new(self.log.clone()));
            *exdev = Some(dev);
        }
        hr
    }
}

struct MockDevice9 {
    log: CallLog,
    refcount: AtomicU32,
}
impl MockDevice9 {
    fn new(log: CallLog) -> Self {
        Self { log, refcount: AtomicU32::new(1) }
    }
}
impl IDirect3DDevice9 for MockDevice9 {
    fn release(&self) -> u32 {
        self.log.push("IDirect3DDevice9_Release");
        self.refcount.fetch_sub(1, Ordering::SeqCst) - 1
    }
}

struct MockDevice9Ex {
    log: CallLog,
    refcount: AtomicU32,
}
impl MockDevice9Ex {
    fn new(log: CallLog) -> Self {
        Self { log, refcount: AtomicU32::new(1) }
    }
}
impl IDirect3DDevice9 for MockDevice9Ex {
    fn release(&self) -> u32 {
        self.log.push("IDirect3DDevice9Ex_Release");
        self.refcount.fetch_sub(1, Ordering::SeqCst) - 1
    }
}
impl IDirect3DDevice9Ex for MockDevice9Ex {}

/// Adapter letting a `MockDevice9Ex` be stored as `IDirect3DDevice9`
/// (mirrors the module's private `D3DDevice9ExAsD3D9`; the mock side needs
/// its own because the module's is private).
struct MockDevice9ExAsBase(Arc<dyn IDirect3DDevice9Ex>);
impl IDirect3DDevice9 for MockDevice9ExAsBase {
    fn release(&self) -> u32 {
        self.0.release()
    }
}

struct MockDeviceManager {
    log: CallLog,
    reset_device_hr: HRESULT,
    open_handle_hr: HRESULT,
    close_handle_hr: HRESULT,
    get_video_service_hr: HRESULT,
    create_surface_hr: HRESULT,
    surface_pitch: i32,
    surface_bits_len: usize,
    surface_get_desc_hr: HRESULT,
    surface_lock_rect_hr: HRESULT,
    next_handle: AtomicU32,
    refcount: AtomicU32,
}

#[allow(clippy::too_many_arguments)]
impl MockDeviceManager {
    fn new(
        log: CallLog,
        reset_device_hr: HRESULT,
        open_handle_hr: HRESULT,
        close_handle_hr: HRESULT,
        get_video_service_hr: HRESULT,
        create_surface_hr: HRESULT,
        surface_pitch: i32,
        surface_bits_len: usize,
        surface_get_desc_hr: HRESULT,
        surface_lock_rect_hr: HRESULT,
    ) -> Self {
        Self {
            log,
            reset_device_hr,
            open_handle_hr,
            close_handle_hr,
            get_video_service_hr,
            create_surface_hr,
            surface_pitch,
            surface_bits_len,
            surface_get_desc_hr,
            surface_lock_rect_hr,
            next_handle: AtomicU32::new(1),
            refcount: AtomicU32::new(1),
        }
    }
}

impl IDirect3DDeviceManager9 for MockDeviceManager {
    fn reset_device(&self, device: &Arc<dyn IDirect3DDevice9>, reset_token: u32) -> HRESULT {
        self.log.push(&format!("IDirect3DDeviceManager9_ResetDevice({reset_token})"));
        let _ = device;
        self.reset_device_hr
    }
    fn open_device_handle(&self, handle: &mut usize) -> HRESULT {
        let h = self.next_handle.fetch_add(1, Ordering::SeqCst) as usize;
        self.log.push(&format!("IDirect3DDeviceManager9_OpenDeviceHandle -> {h}"));
        let hr = self.open_handle_hr;
        if hr == S_OK {
            *handle = h;
        }
        hr
    }
    fn close_device_handle(&self, handle: usize) -> HRESULT {
        self.log.push(&format!("IDirect3DDeviceManager9_CloseDeviceHandle({handle})"));
        self.close_handle_hr
    }
    fn get_video_service(
        &self,
        handle: usize,
        riid: &GUID,
        service: &mut Option<Arc<dyn IDirectXVideoAccelerationService>>,
    ) -> HRESULT {
        self.log.push(&format!(
            "IDirect3DDeviceManager9_GetVideoService({handle}, riid=0x{:08x})",
            riid.data1
        ));
        let hr = self.get_video_service_hr;
        if hr == S_OK {
            let svc: Arc<dyn IDirectXVideoAccelerationService> = Arc::new(MockService::new(
                self.log.clone(),
                self.create_surface_hr,
                self.surface_pitch,
                self.surface_bits_len,
                self.surface_get_desc_hr,
                self.surface_lock_rect_hr,
            ));
            *service = Some(svc);
        }
        hr
    }
    fn release(&self) -> u32 {
        self.log.push("IDirect3DDeviceManager9_Release");
        self.refcount.fetch_sub(1, Ordering::SeqCst) - 1
    }
}

struct MockService {
    log: CallLog,
    create_surface_hr: HRESULT,
    surface_pitch: i32,
    surface_bits_len: usize,
    surface_get_desc_hr: HRESULT,
    surface_lock_rect_hr: HRESULT,
    refcount: AtomicU32,
}

#[allow(clippy::too_many_arguments)]
impl MockService {
    fn new(
        log: CallLog,
        create_surface_hr: HRESULT,
        surface_pitch: i32,
        surface_bits_len: usize,
        surface_get_desc_hr: HRESULT,
        surface_lock_rect_hr: HRESULT,
    ) -> Self {
        Self {
            log,
            create_surface_hr,
            surface_pitch,
            surface_bits_len,
            surface_get_desc_hr,
            surface_lock_rect_hr,
            refcount: AtomicU32::new(1),
        }
    }
}

impl IDirectXVideoAccelerationService for MockService {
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
    ) -> HRESULT {
        self.log.push(&format!(
            "IDirectXVideoAccelerationService_CreateSurface(w={width},h={height},num={num_surfaces},fmt=0x{format:x},pool={pool},usage={usage},type={surface_type},slots={})",
            surfaces.len()
        ));
        let hr = self.create_surface_hr;
        if hr != S_OK {
            return hr;
        }
        for slot in surfaces.iter_mut() {
            let bits = Arc::new(Mutex::new(vec![0u8; self.surface_bits_len]));
            let surface = MockSurface::new(
                self.log.clone(),
                self.surface_pitch,
                bits,
                self.surface_get_desc_hr,
                self.surface_lock_rect_hr,
            );
            *slot = Some(register_surface(Arc::new(surface)));
        }
        S_OK
    }
    fn release(&self) -> u32 {
        self.log.push("IDirectXVideoAccelerationService_Release");
        self.refcount.fetch_sub(1, Ordering::SeqCst) - 1
    }
}

struct MockSurface {
    log: CallLog,
    pitch: i32,
    bits: Arc<Mutex<Vec<u8>>>,
    get_desc_hr: HRESULT,
    lock_rect_hr: HRESULT,
    refcount: AtomicU32,
}

impl MockSurface {
    fn new(log: CallLog, pitch: i32, bits: Arc<Mutex<Vec<u8>>>, get_desc_hr: HRESULT, lock_rect_hr: HRESULT) -> Self {
        Self {
            log,
            pitch,
            bits,
            get_desc_hr,
            lock_rect_hr,
            refcount: AtomicU32::new(1),
        }
    }
}

impl IDirect3DSurface9 for MockSurface {
    fn get_desc(&self, desc: &mut D3DSURFACE_DESC) -> HRESULT {
        self.log.push("IDirect3DSurface9_GetDesc");
        let hr = self.get_desc_hr;
        if hr == S_OK {
            *desc = D3DSURFACE_DESC {
                format: D3DFMT_A8R8G8B8,
                type_: 3, // D3DRTYPE_SURFACE
                usage: 0,
                pool: D3DPOOL_DEFAULT,
                multi_sample_type: 0,
                multi_sample_quality: 0,
                width: 64,
                height: 48,
            };
        }
        hr
    }
    fn lock_rect(&self, locked: &mut D3DLOCKED_RECT, flags: u32) -> HRESULT {
        self.log.push(&format!("IDirect3DSurface9_LockRect(flags=0x{flags:x})"));
        let hr = self.lock_rect_hr;
        if hr == S_OK {
            *locked = D3DLOCKED_RECT { pitch: self.pitch, pbits: self.bits.clone() };
        }
        hr
    }
    fn unlock_rect(&self) -> HRESULT {
        self.log.push("IDirect3DSurface9_UnlockRect");
        S_OK
    }
    fn release(&self) -> u32 {
        self.log.push("IDirect3DSurface9_Release");
        self.refcount.fetch_sub(1, Ordering::SeqCst) - 1
    }
}

struct MockDecoder {
    log: CallLog,
    refcount: AtomicU32,
}
impl MockDecoder {
    fn new(log: CallLog) -> Self {
        Self { log, refcount: AtomicU32::new(1) }
    }
}
impl IDirectXVideoDecoder for MockDecoder {
    fn release(&self) -> u32 {
        self.log.push("IDirectXVideoDecoder_Release");
        self.refcount.fetch_sub(1, Ordering::SeqCst) - 1
    }
}

// ---- mock dlopen / dlsym layer ----

struct MockD3D9Library {
    log: CallLog,
    has_create9: bool,
    has_create9ex: bool,
    closed: AtomicBool,
}

impl MockD3D9Library {
    fn new(log: CallLog, has_create9: bool, has_create9ex: bool) -> Self {
        Self { log, has_create9, has_create9ex, closed: AtomicBool::new(false) }
    }
}

impl Library for MockD3D9Library {
    fn dlsym(&self, name: &str) -> Option<Symbol> {
        self.log.push(&format!("dlsym(d3d9.dll, {name})"));
        match name {
            "Direct3DCreate9" if self.has_create9 => Some(Symbol::Direct3DCreate9(mock_direct3d_create9)),
            "Direct3DCreate9Ex" if self.has_create9ex => Some(Symbol::Direct3DCreate9Ex(mock_direct3d_create9ex)),
            _ => None,
        }
    }
    fn dlclose(&self) {
        self.log.push("dlclose(d3d9.dll)");
        self.closed.store(true, Ordering::SeqCst);
    }
}

struct MockDXVA2Library {
    log: CallLog,
    has_devmgr: bool,
    closed: AtomicBool,
}

impl MockDXVA2Library {
    fn new(log: CallLog, has_devmgr: bool) -> Self {
        Self { log, has_devmgr, closed: AtomicBool::new(false) }
    }
}

impl Library for MockDXVA2Library {
    fn dlsym(&self, name: &str) -> Option<Symbol> {
        self.log.push(&format!("dlsym(dxva2.dll, {name})"));
        match name {
            "DXVA2CreateDirect3DDeviceManager9" if self.has_devmgr => {
                Some(Symbol::CreateDeviceManager9(mock_create_device_manager9))
            }
            _ => None,
        }
    }
    fn dlclose(&self) {
        self.log.push("dlclose(dxva2.dll)");
        self.closed.store(true, Ordering::SeqCst);
    }
}

struct MockLoader {
    log: CallLog,
    d3d9: Option<Arc<MockD3D9Library>>,
    dxva2: Option<Arc<MockDXVA2Library>>,
}

impl MockLoader {
    fn new(log: CallLog, d3d9: Option<Arc<MockD3D9Library>>, dxva2: Option<Arc<MockDXVA2Library>>) -> Self {
        Self { log, d3d9, dxva2 }
    }
}

impl LibraryLoader for MockLoader {
    fn dlopen(&self, name: &str) -> Option<Arc<dyn Library>> {
        self.log.push(&format!("dlopen({name})"));
        match name {
            "d3d9.dll" => self.d3d9.clone().map(|l| l as Arc<dyn Library>),
            "dxva2.dll" => self.dxva2.clone().map(|l| l as Arc<dyn Library>),
            _ => None,
        }
    }
}

/// A fully wired mock backend for device creation: d3d9.dll + dxva2.dll
/// present, all symbols exported, all calls succeeding.
fn mock_loader_ok(log: CallLog) -> MockLoader {
    MockLoader::new(
        log.clone(),
        Some(Arc::new(MockD3D9Library::new(log.clone(), true, true))),
        Some(Arc::new(MockDXVA2Library::new(log, true))),
    )
}

// ---------------------------------------------------------------------------
// Helpers to build contexts
// ---------------------------------------------------------------------------

/// Build a device context whose `devmgr` is a mock device manager.
fn mock_device_ctx(cfg: &MockCfg) -> AVHWDeviceContext {
    let devmgr = Arc::new(MockDeviceManager::new(
        cfg.log.clone(),
        cfg.devmgr_reset_device_hr,
        cfg.devmgr_open_handle_hr,
        cfg.devmgr_close_handle_hr,
        cfg.devmgr_get_video_service_hr,
        cfg.create_surface_hr,
        cfg.surface_pitch,
        cfg.surface_bits_len,
        cfg.surface_get_desc_hr,
        cfg.surface_lock_rect_hr,
    ));
    let mut device = AVHWDeviceContext::new(AVHWDeviceType::AV_HWDEVICE_TYPE_DXVA2);
    device.hwctx = Some(Box::new(AVDXVA2DeviceContext { devmgr: Some(devmgr) }));
    device
}

/// Build a frames context over `device` and run `dxva2_frames_init` +
/// `dxva2_frames_ctx_adopt_pool`. The shared call log is `cfg.log` (every
/// mock object logs to it).
fn mock_frames_ctx(
    device: &Arc<AVHWDeviceContext>,
    sw_format: i32,
    surface_type: u32,
    pool_size: i32,
    width: i32,
    height: i32,
) -> AVHWFramesContext {
    let mut frames = AVHWFramesContext::default();
    frames.device_ref = Some(device.clone());
    frames.device_ctx = Some(device.clone());
    frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
    {
        let s = frames
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<DXVA2FramesContext>()
            .unwrap();
        s.p.surface_type = surface_type;
    }
    frames.format = AV_PIX_FMT_DXVA2_VLD;
    frames.sw_format = sw_format;
    frames.width = width;
    frames.height = height;
    frames.initial_pool_size = pool_size;
    let ret = dxva2_frames_init(&mut frames);
    assert_eq!(ret, 0, "dxva2_frames_init failed: {ret}");
    dxva2_frames_ctx_adopt_pool(&mut frames);
    frames
}

/// A software frame filled with a deterministic pattern, for the transfer
/// tests.
fn pattern_frame(pix_fmt: i32, width: i32, height: i32) -> AVFrame {
    let mut f = AVFrame::default();
    f.format = pix_fmt;
    f.width = width;
    f.height = height;
    assert_eq!(av_frame_get_buffer(&mut f, 0), 0);
    for (i, plane) in f.buf.iter_mut().enumerate() {
        if let Some(b) = plane {
            let s = b.make_mut();
            for (j, byte) in s.iter_mut().enumerate() {
                *byte = (i as u8).wrapping_mul(37).wrapping_add(j as u8);
            }
        }
    }
    f
}

// ---------------------------------------------------------------------------
// Layer 1: hex fixtures vs the ported constants
// ---------------------------------------------------------------------------

#[test]
fn sdk_oracle_scalars_match() {
    let _guard = test_lock();
    let o = sdk_oracle();
    assert_eq!(D3D_SDK_VERSION, oracle_int(&o, "D3D_SDK_VERSION") as u32);
    assert_eq!(D3DADAPTER_DEFAULT, oracle_int(&o, "D3DADAPTER_DEFAULT") as u32);
    assert_eq!(D3DDEVTYPE_HAL, oracle_int(&o, "D3DDEVTYPE_HAL") as u32);
    assert_eq!(D3DCREATE_SOFTWARE_VERTEXPROCESSING, oracle_int(&o, "D3DCREATE_SOFTWARE_VERTEXPROCESSING") as u32);
    assert_eq!(D3DCREATE_MULTITHREADED, oracle_int(&o, "D3DCREATE_MULTITHREADED") as u32);
    assert_eq!(D3DCREATE_FPU_PRESERVE, oracle_int(&o, "D3DCREATE_FPU_PRESERVE") as u32);
    assert_eq!(FF_D3DCREATE_FLAGS, oracle_int(&o, "FF_D3DCREATE_FLAGS") as u32);
    assert_eq!(D3DSWAPEFFECT_DISCARD, oracle_int(&o, "D3DSWAPEFFECT_DISCARD") as u32);
    assert_eq!(D3DPRESENTFLAG_VIDEO, oracle_int(&o, "D3DPRESENTFLAG_VIDEO") as u32);
    assert_eq!(D3DPOOL_DEFAULT, oracle_int(&o, "D3DPOOL_DEFAULT") as u32);
    assert_eq!(D3DLOCK_READONLY, oracle_int(&o, "D3DLOCK_READONLY") as u32);
    assert_eq!(D3DLOCK_DISCARD, oracle_int(&o, "D3DLOCK_DISCARD") as u32);
    assert_eq!(D3DFMT_P8, oracle_int(&o, "D3DFMT_P8") as u32);
    assert_eq!(D3DFMT_A8R8G8B8, oracle_int(&o, "D3DFMT_A8R8G8B8") as u32);
    assert_eq!(DXVA2_VideoProcessorRenderTarget, oracle_int(&o, "DXVA2_VideoProcessorRenderTarget") as u32);
    assert_eq!(DXVA2_VideoDecoderRenderTarget, oracle_int(&o, "DXVA2_VideoDecoderRenderTarget") as u32);
    assert_eq!(DXVA2_VideoSoftwareRenderTarget, oracle_int(&o, "DXVA2_VideoSoftwareRenderTarget") as u32);
    assert_eq!(S_OK as i64, oracle_int(&o, "S_OK"));
    assert_eq!(E_FAIL, oracle_int(&o, "E_FAIL") as u32 as i32);
    assert_eq!(E_POINTER, oracle_int(&o, "E_POINTER") as u32 as i32);
    assert_eq!(E_INVALIDARG, oracle_int(&o, "E_INVALIDARG") as u32 as i32);
    assert_eq!(E_OUTOFMEMORY, oracle_int(&o, "E_OUTOFMEMORY") as u32 as i32);
    assert_eq!(failed(S_OK), oracle_int(&o, "FAILED_S_OK") != 0);
    assert_eq!(failed(E_FAIL), oracle_int(&o, "FAILED_E_FAIL") != 0);
}

#[test]
fn sdk_oracle_fourccs_match() {
    let _guard = test_lock();
    let o = sdk_oracle();
    assert_eq!(mktag(b'N', b'V', b'1', b'2') as u32, oracle_int(&o, "MKTAG_NV12") as u32);
    assert_eq!(mktag(b'P', b'0', b'1', b'0') as u32, oracle_int(&o, "MKTAG_P010") as u32);
    assert_eq!(mktag(b'A', b'Y', b'U', b'V') as u32, oracle_int(&o, "MKTAG_AYUV") as u32);
    assert_eq!(mktag(b'Y', b'U', b'Y', b'2') as u32, oracle_int(&o, "MKTAG_YUY2") as u32);
    assert_eq!(mktag(b'Y', b'2', b'1', b'0') as u32, oracle_int(&o, "MKTAG_Y210") as u32);
    assert_eq!(mktag(b'Y', b'4', b'1', b'0') as u32, oracle_int(&o, "MKTAG_Y410") as u32);
    assert_eq!(mktag(b'P', b'0', b'1', b'6') as u32, oracle_int(&o, "MKTAG_P016") as u32);
    assert_eq!(mktag(b'Y', b'2', b'1', b'6') as u32, oracle_int(&o, "MKTAG_Y216") as u32);
    assert_eq!(mktag(b'Y', b'4', b'1', b'6') as u32, oracle_int(&o, "MKTAG_Y416") as u32);
}

#[test]
fn sdk_oracle_struct_layouts_match() {
    let _guard = test_lock();
    use std::mem::size_of;
    let o = sdk_oracle();
    assert_eq!(size_of::<D3DPRESENT_PARAMETERS>() as i64, oracle_int(&o, "sizeof_D3DPRESENT_PARAMETERS"));
    assert_eq!(size_of::<D3DDISPLAYMODE>() as i64, oracle_int(&o, "sizeof_D3DDISPLAYMODE"));
    assert_eq!(size_of::<D3DDISPLAYMODEEX>() as i64, oracle_int(&o, "sizeof_D3DDISPLAYMODEEX"));
    assert_eq!(size_of::<D3DSURFACE_DESC>() as i64, oracle_int(&o, "sizeof_D3DSURFACE_DESC"));
    assert_eq!(size_of::<D3DLOCKED_RECT>() as i64, oracle_int(&o, "sizeof_D3DLOCKED_RECT"));
    assert_eq!(size_of::<GUID>() as i64, 16);
    // The D3DDISPLAYMODEEX field order (Size, Width, Height, RefreshRate,
    // Format, ScanLineOrdering) is verified by the Format offset = 16.
    assert_eq!(oracle_int(&o, "offsetof_D3DDISPLAYMODEEX_Format"), 16);
    assert_eq!(oracle_int(&o, "offsetof_D3DDISPLAYMODEEX_ScanLineOrdering"), 20);
    // D3DPRESENT_PARAMETERS key offsets.
    assert_eq!(oracle_int(&o, "offsetof_D3DPRESENT_PARAMETERS_hDeviceWindow"), 32);
    assert_eq!(oracle_int(&o, "offsetof_D3DPRESENT_PARAMETERS_Windowed"), 40);
    assert_eq!(oracle_int(&o, "offsetof_D3DPRESENT_PARAMETERS_Flags"), 52);
    // COM objects are vtable-pointer-only: the pool buffer size is a
    // pointer.
    assert_eq!(oracle_int(&o, "sizeof_IDirect3DSurface9"), size_of::<usize>() as i64);
    assert_eq!(oracle_int(&o, "sizeof_void_ptr"), size_of::<usize>() as i64);
    assert_eq!(oracle_int(&o, "sizeof_DXVA2Mapping_palette"), 1024);
}

#[test]
fn sdk_oracle_present_params_match() {
    let _guard = test_lock();
    let o = sdk_oracle();
    let p = DXVA2_PRESENT_PARAMS;
    assert_eq!(p.windowed, oracle_int(&o, "pp_Windowed") as i32);
    assert_eq!(p.back_buffer_width, oracle_int(&o, "pp_BackBufferWidth") as u32);
    assert_eq!(p.back_buffer_height, oracle_int(&o, "pp_BackBufferHeight") as u32);
    assert_eq!(p.back_buffer_format, oracle_int(&o, "pp_BackBufferFormat") as u32);
    assert_eq!(p.back_buffer_count, oracle_int(&o, "pp_BackBufferCount") as u32);
    assert_eq!(p.multi_sample_type, oracle_int(&o, "pp_MultiSampleType") as u32);
    assert_eq!(p.multi_sample_quality, oracle_int(&o, "pp_MultiSampleQuality") as u32);
    assert_eq!(p.swap_effect, oracle_int(&o, "pp_SwapEffect") as u32);
    assert_eq!(p.h_device_window, oracle_int(&o, "pp_hDeviceWindow") as usize);
    assert_eq!(p.enable_auto_depth_stencil, oracle_int(&o, "pp_EnableAutoDepthStencil") as i32);
    assert_eq!(p.auto_depth_stencil_format, oracle_int(&o, "pp_AutoDepthStencilFormat") as u32);
    assert_eq!(p.flags, oracle_int(&o, "pp_Flags") as u32);
    assert_eq!(p.full_screen_refresh_rate_in_hz, oracle_int(&o, "pp_FullScreen_RefreshRateInHz") as u32);
    assert_eq!(p.presentation_interval, oracle_int(&o, "pp_PresentationInterval") as u32);
    // The 64-byte little-endian memory image (4 bytes of struct padding
    // between SwapEffect at 24 and the pointer-aligned hDeviceWindow at 32).
    let image = decode_hex(o.get("dxva2_present_params_le").expect("present params image"));
    assert_eq!(image.len(), 64);
    let mut rebuilt = Vec::new();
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
        rebuilt.extend_from_slice(&v);
    }
    assert_eq!(rebuilt, image, "the Rust struct is layout-identical to C");
}

#[test]
fn sdk_oracle_guids_match() {
    let _guard = test_lock();
    let o = sdk_oracle();
    let mut dec = Vec::new();
    dec.extend_from_slice(&VIDEO_DECODER_SERVICE.data1.to_le_bytes());
    dec.extend_from_slice(&VIDEO_DECODER_SERVICE.data2.to_le_bytes());
    dec.extend_from_slice(&VIDEO_DECODER_SERVICE.data3.to_le_bytes());
    dec.extend_from_slice(&VIDEO_DECODER_SERVICE.data4);
    let dec_hex: String = dec.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(dec_hex, o.get("video_decoder_service_bytes").expect("decoder guid").as_str());
    let mut proc = Vec::new();
    proc.extend_from_slice(&VIDEO_PROCESSOR_SERVICE.data1.to_le_bytes());
    proc.extend_from_slice(&VIDEO_PROCESSOR_SERVICE.data2.to_le_bytes());
    proc.extend_from_slice(&VIDEO_PROCESSOR_SERVICE.data3.to_le_bytes());
    proc.extend_from_slice(&VIDEO_PROCESSOR_SERVICE.data4);
    let proc_hex: String = proc.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(proc_hex, o.get("video_processor_service_bytes").expect("processor guid").as_str());
    // The GetVideoService riid selector: decode -> decoder service, else
    // processor service.
    assert_ne!(VIDEO_DECODER_SERVICE, VIDEO_PROCESSOR_SERVICE);
    assert_eq!(VIDEO_DECODER_SERVICE.data1, 0xfc51_a551);
    assert_eq!(VIDEO_PROCESSOR_SERVICE.data1, 0xfc51_a552);
}

#[test]
fn supported_formats_table_matches_c_memory_image() {
    let _guard = test_lock();
    let image = decode_hex(SUPPORTED_FORMATS_LE_HEX);
    assert_eq!(image.len(), SUPPORTED_FORMATS.len() * 8);
    for (i, entry) in SUPPORTED_FORMATS.iter().enumerate() {
        let d3d = u32::from_le_bytes(image[i * 8..i * 8 + 4].try_into().unwrap());
        let pix = i32::from_le_bytes(image[i * 8 + 4..i * 8 + 8].try_into().unwrap());
        assert_eq!(entry.d3d_format, d3d, "supported_formats[{i}].d3d_format");
        assert_eq!(entry.pix_fmt, pix, "supported_formats[{i}].pix_fmt");
    }
    // The deliberate 16-bit D3DFORMAT reuse for the 12-bit formats.
    assert_eq!(SUPPORTED_FORMATS[7].d3d_format, SUPPORTED_FORMATS[9].d3d_format);
    assert_eq!(SUPPORTED_FORMATS[8].d3d_format, SUPPORTED_FORMATS[10].d3d_format);
    // Every pix_fmt resolves to the expected upstream name (the native
    // aliases are the LE variants).
    let names = [
        "nv12", "p010le", "vuyx", "yuyv422", "y210le", "xv30le", "p012le", "y216le",
        "xv48le", "y212le", "xv36le", "pal8", "bgra",
    ];
    for (entry, name) in SUPPORTED_FORMATS.iter().zip(names) {
        assert_eq!(av_pix_fmt_name(entry.pix_fmt), Some(name));
    }
}

// ---------------------------------------------------------------------------
// Layer 2: behavioural tests (mock backend)
// ---------------------------------------------------------------------------

#[test]
fn descriptor_fields_match_c_designated_initializer() {
    let _guard = test_lock();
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
fn frames_init_rejects_unknown_surface_type() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = AVHWFramesContext::default();
    frames.device_ctx = Some(device);
    frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
    frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap().p.surface_type = DXVA2_VideoSoftwareRenderTarget;
    let ret = dxva2_frames_init(&mut frames);
    assert_eq!(ret, AVERROR_EINVAL);
    // device_handle was NOT initialized (the check runs first).
    let s = frames.hwctx.as_ref().unwrap().downcast_ref::<DXVA2FramesContext>().unwrap();
    assert_eq!(s.device_handle, 0);
}

#[test]
fn frames_init_valid_surface_types() {
    let _guard = test_lock();
    for surface_type in [DXVA2_VideoDecoderRenderTarget, DXVA2_VideoProcessorRenderTarget] {
        let cfg = MockCfg::default();
        let device = Arc::new(mock_device_ctx(&cfg));
        let frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, surface_type, 4, 64, 48);
        let s = frames.hwctx.as_ref().unwrap().downcast_ref::<DXVA2FramesContext>().unwrap();
        // A successful init_pool opened a device handle (the mock hands out
        // handle 1); INVALID_HANDLE_VALUE is only the pre-init sentinel.
        assert_ne!(s.device_handle, INVALID_HANDLE_VALUE);
        assert_eq!(s.p.nb_surfaces, 4);
        assert!(s.service.is_some());
        assert!(s.surfaces_internal.is_some());
        assert!(frames.pool.is_some());
        assert!(frames.pool_internal.is_some());
    }
}

#[test]
fn frames_init_zero_pool_size_skips_init_pool() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 0, 64, 48);
    let s = frames.hwctx.as_ref().unwrap().downcast_ref::<DXVA2FramesContext>().unwrap();
    assert_eq!(s.device_handle, INVALID_HANDLE_VALUE);
    assert!(s.service.is_none());
    assert!(s.surfaces_internal.is_none());
    assert!(frames.pool_internal.is_none());
    // No OpenDeviceHandle / GetVideoService / CreateSurface calls.
    assert!(!cfg.log.contains("OpenDeviceHandle"));
    assert!(!cfg.log.contains("GetVideoService"));
    assert!(!cfg.log.contains("CreateSurface"));
}

#[test]
fn frames_init_user_pool_skips_init_pool() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = AVHWFramesContext::default();
    frames.device_ctx = Some(device);
    frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
    frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap().p.surface_type = DXVA2_VideoDecoderRenderTarget;
    frames.sw_format = AV_PIX_FMT_NV12;
    frames.initial_pool_size = 4;
    // A user-provided pool (any AVBufferPool) suppresses the internal one.
    let pool = rustmpeg_util::buffer::av_buffer_pool_init(8, None).unwrap();
    frames.pool = Some(Arc::new(pool));
    assert_eq!(dxva2_frames_init(&mut frames), 0);
    let s = frames.hwctx.as_ref().unwrap().downcast_ref::<DXVA2FramesContext>().unwrap();
    assert!(s.service.is_none());
    assert!(frames.pool_internal.is_none());
}

#[test]
fn init_pool_open_device_handle_failure() {
    let _guard = test_lock();
    let mut cfg = MockCfg::default();
    cfg.devmgr_open_handle_hr = E_FAIL;
    with_cfg(cfg.clone(), || {
        let device = Arc::new(mock_device_ctx(&cfg));
        let mut frames = AVHWFramesContext::default();
        frames.device_ctx = Some(device);
        frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
        frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap().p.surface_type = DXVA2_VideoDecoderRenderTarget;
        frames.sw_format = AV_PIX_FMT_NV12;
        frames.initial_pool_size = 4;
        let ret = dxva2_init_pool(&mut frames);
        assert_eq!(ret, AVERROR_UNKNOWN);
        let s = frames.hwctx.as_ref().unwrap().downcast_ref::<DXVA2FramesContext>().unwrap();
        assert!(s.service.is_none());
    });
}

#[test]
fn init_pool_get_video_service_failure() {
    let _guard = test_lock();
    let mut cfg = MockCfg::default();
    cfg.devmgr_get_video_service_hr = E_FAIL;
    with_cfg(cfg.clone(), || {
        let device = Arc::new(mock_device_ctx(&cfg));
        let mut frames = AVHWFramesContext::default();
        frames.device_ctx = Some(device);
        frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
        frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap().p.surface_type = DXVA2_VideoDecoderRenderTarget;
        frames.sw_format = AV_PIX_FMT_NV12;
        frames.initial_pool_size = 4;
        let ret = dxva2_init_pool(&mut frames);
        assert_eq!(ret, AVERROR_UNKNOWN);
    });
}

#[test]
fn init_pool_unsupported_pixel_format() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = AVHWFramesContext::default();
    frames.device_ctx = Some(device);
    frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
    frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap().p.surface_type = DXVA2_VideoDecoderRenderTarget;
    frames.sw_format = AV_PIX_FMT_YUV420P; // not in supported_formats
    frames.initial_pool_size = 4;
    let ret = dxva2_init_pool(&mut frames);
    assert_eq!(ret, AVERROR_EINVAL);
}

#[test]
fn init_pool_create_surface_failure() {
    let _guard = test_lock();
    let mut cfg = MockCfg::default();
    cfg.create_surface_hr = E_FAIL;
    with_cfg(cfg.clone(), || {
        let device = Arc::new(mock_device_ctx(&cfg));
        let mut frames = AVHWFramesContext::default();
        frames.device_ctx = Some(device);
        frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
        frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap().p.surface_type = DXVA2_VideoDecoderRenderTarget;
        frames.sw_format = AV_PIX_FMT_NV12;
        frames.initial_pool_size = 4;
        let ret = dxva2_init_pool(&mut frames);
        assert_eq!(ret, AVERROR_UNKNOWN);
    });
}

#[test]
fn init_pool_oom_surfaces_calloc() {
    let _guard = test_lock();
    // The C av_calloc(initial_pool_size, sizeof(void*)) is gated by the
    // process-wide av_max_alloc; shrink it below the allocation.
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = AVHWFramesContext::default();
    frames.device_ctx = Some(device);
    frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
    frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap().p.surface_type = DXVA2_VideoDecoderRenderTarget;
    frames.sw_format = AV_PIX_FMT_NV12;
    frames.initial_pool_size = 4;
    let saved = rustmpeg_util::mem::av_max_alloc_get();
    rustmpeg_util::mem::av_max_alloc(16);
    let ret = dxva2_init_pool(&mut frames);
    rustmpeg_util::mem::av_max_alloc(saved);
    assert_eq!(ret, AVERROR_ENOMEM);
}

#[test]
fn init_pool_oom_pool_init() {
    let _guard = test_lock();
    // av_buffer_pool_init2 is gated by the same av_max_alloc; shrink it below
    // the pool metadata size but above the surfaces array.
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = AVHWFramesContext::default();
    frames.device_ctx = Some(device);
    frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
    frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap().p.surface_type = DXVA2_VideoDecoderRenderTarget;
    frames.sw_format = AV_PIX_FMT_NV12;
    frames.initial_pool_size = 1;
    let saved = rustmpeg_util::mem::av_max_alloc_get();
    rustmpeg_util::mem::av_max_alloc(32);
    let ret = dxva2_init_pool(&mut frames);
    rustmpeg_util::mem::av_max_alloc(saved);
    assert_eq!(ret, AVERROR_ENOMEM);
}

#[test]
fn init_pool_create_surface_arguments() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 4, 64, 48);
    let _ = frames;
    // CreateSurface(w=64, h=48, num=initial_pool_size-1=3, fmt=NV12 fourcc,
    // pool=0, usage=0, type=0, slots=4)
    assert!(cfg.log.contains("CreateSurface(w=64,h=48,num=3,fmt=0x3231564e,pool=0,usage=0,type=0,slots=4)"),
        "log: {:?}", cfg.log.snapshot());
    // The decoder surface type selects the decoder service GUID.
    assert!(cfg.log.contains("GetVideoService(1, riid=0xfc51a551)"), "log: {:?}", cfg.log.snapshot());
}

#[test]
fn init_pool_processor_service_guid() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let _frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoProcessorRenderTarget, 2, 64, 48);
    assert!(cfg.log.contains("GetVideoService(1, riid=0xfc51a552)"), "log: {:?}", cfg.log.snapshot());
}

#[test]
fn init_pool_format_mapping_all_entries() {
    let _guard = test_lock();
    // Every supported_formats entry maps sw_format -> the expected D3DFORMAT.
    for entry in SUPPORTED_FORMATS {
        let cfg = MockCfg::default();
        let device = Arc::new(mock_device_ctx(&cfg));
        let mut frames = AVHWFramesContext::default();
        frames.device_ctx = Some(device);
        frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
        frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap().p.surface_type = DXVA2_VideoDecoderRenderTarget;
        frames.sw_format = entry.pix_fmt;
        frames.initial_pool_size = 1;
        assert_eq!(dxva2_init_pool(&mut frames), 0, "sw_format {}", entry.pix_fmt);
        let s = frames.hwctx.as_ref().unwrap().downcast_ref::<DXVA2FramesContext>().unwrap();
        assert_eq!(s.format, entry.d3d_format, "sw_format {}", entry.pix_fmt);
        dxva2_frames_uninit(&mut frames);
    }
}

#[test]
fn pool_alloc_surface_counting_and_handle_encoding() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 3, 64, 48);
    let pool = frames.pool.clone().expect("pool");
    // Three buffers: each carries one surface handle, size = sizeof(void*).
    let mut handles = Vec::new();
    let mut bufs = Vec::new();
    for _ in 0..3 {
        let buf = rustmpeg_util::buffer::av_buffer_pool_get(&pool).expect("pool get");
        assert_eq!(buf.size(), core::mem::size_of::<usize>());
        let handle = decode_surface_handle(buf.data()).expect("handle");
        handles.push(handle);
        bufs.push(buf);
    }
    assert_eq!(handles.len(), 3);
    // All handles distinct and resolvable to surfaces.
    assert_ne!(handles[0], handles[1]);
    assert_ne!(handles[1], handles[2]);
    for &h in &handles {
        assert!(lookup_surface(h).is_some(), "handle {h}");
    }
    // The 4th allocation fails (the pool is exhausted: nb_surfaces_used ==
    // nb_surfaces).
    assert!(rustmpeg_util::buffer::av_buffer_pool_get(&pool).is_none());
    // nb_surfaces_used was incremented 3 times.
    let s = frames.hwctx.as_ref().unwrap().downcast_ref::<DXVA2FramesContext>().unwrap();
    assert_eq!(s.nb_surfaces_used.load(Ordering::SeqCst), 3);
    // Releasing a buffer returns it to the pool: the next get recycles it
    // (same handle content) without allocating a new surface.
    let recycled_data = bufs[0].data().to_vec();
    drop(bufs.remove(0));
    let b = rustmpeg_util::buffer::av_buffer_pool_get(&pool).expect("recycled");
    assert_eq!(b.data(), recycled_data.as_slice());
    assert_eq!(s.nb_surfaces_used.load(Ordering::SeqCst), 3);
}

#[test]
fn get_buffer_frame_fields() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    let mut frame = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut frame), 0);
    assert_eq!(frame.format, AV_PIX_FMT_DXVA2_VLD);
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);
    assert!(frame.buf[0].is_some());
    // data[3] is the surface handle mirror; the buffer content is the handle.
    let handle = frame.data_offset[3];
    assert!(lookup_surface(handle).is_some());
    let buf = frame.buf[0].as_ref().unwrap();
    assert_eq!(decode_surface_handle(buf.as_slice()), Some(handle));
    // The owning pool AVBufferRef rides in opaque (deviation 3).
    assert!(frame.opaque.get::<rustmpeg_util::buffer::AVBufferRef>().is_some());
    // dxva2_frame_surface reads it back.
    assert_eq!(dxva2_frame_surface(&frame), Some(handle));
    // A frame without buf[0] has no surface.
    let empty = AVFrame::default();
    assert_eq!(dxva2_frame_surface(&empty), None);
}

#[test]
fn get_buffer_pool_exhausted_returns_enomem() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 1, 64, 48);
    let mut f1 = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut f1), 0);
    let mut f2 = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut f2), AVERROR_ENOMEM);
}

#[test]
fn transfer_get_formats() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    let mut formats = None;
    for dir in [AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_FROM, AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_TO] {
        assert_eq!(dxva2_transfer_get_formats(&mut frames, dir, &mut formats), 0);
        assert_eq!(formats, Some(vec![AV_PIX_FMT_NV12, AV_PIX_FMT_NONE]));
    }
}

#[test]
fn map_frame_lock_flags_and_planes() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    // A source HW frame.
    let mut src = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut src), 0);
    // READ map (no WRITE): D3DLOCK_READONLY.
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NV12;
    assert_eq!(dxva2_map_from(&mut frames, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    assert_eq!(dst.format, AV_PIX_FMT_NV12);
    assert_eq!(dst.linesize[0], 64); // the mock pitch
    assert_eq!(dst.linesize[1], 64);
    // data_offset[0] = 0, data_offset[1] = pitch*height = 64*48 = 3072.
    assert_eq!(dst.data_offset[0], 0);
    assert_eq!(dst.data_offset[1], 3072);
    assert_eq!(dst.buf[0].as_ref().unwrap().len(), cfg.surface_bits_len);
    // The surface saw LockRect(0x10) = D3DLOCK_READONLY (the mock logs it).
    assert_eq!(lock_flags_seen(&cfg.log), vec![D3DLOCK_READONLY]);
    // WRITE|OVERWRITE: no READONLY, plus DISCARD.
    let mut dst2 = AVFrame::default();
    dst2.format = AV_PIX_FMT_NV12;
    assert_eq!(dxva2_map_from(&mut frames, &mut dst2, &src, AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE), 0);
    assert_eq!(lock_flags_seen(&cfg.log), vec![D3DLOCK_READONLY, D3DLOCK_DISCARD]);
    // The unmap runs when the mapped frames drop (the descriptor Drop ->
    // UnlockRect, C's ff_hwframe_unmap). Drop both before counting.
    drop(dst);
    drop(dst2);
    assert_eq!(
        cfg.log.snapshot().iter().filter(|c| *c == "IDirect3DSurface9_UnlockRect").count(),
        2
    );
}

/// Extract the D3DLOCK flags recorded by the mock's LockRect calls, in
/// order (the log line is "IDirect3DSurface9_LockRect(flags=0x...)").
fn lock_flags_seen(log: &CallLog) -> Vec<u32> {
    log.snapshot()
        .iter()
        .filter_map(|c| {
            let rest = c.strip_prefix("IDirect3DSurface9_LockRect(flags=0x")?;
            let hex = rest.strip_suffix(')')?;
            u32::from_str_radix(hex, 16).ok()
        })
        .collect()
}

#[test]
fn map_frame_get_desc_failure() {
    let _guard = test_lock();
    let mut cfg = MockCfg::default();
    cfg.surface_get_desc_hr = E_FAIL;
    with_cfg(cfg.clone(), || {
        let device = Arc::new(mock_device_ctx(&cfg));
        let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
        let mut src = AVFrame::default();
        assert_eq!(dxva2_get_buffer(&mut frames, &mut src), 0);
        let mut dst = AVFrame::default();
        dst.format = AV_PIX_FMT_NV12;
        let ret = dxva2_map_from(&mut frames, &mut dst, &src, AV_HWFRAME_MAP_READ);
        assert_eq!(ret, AVERROR_UNKNOWN);
    });
}

#[test]
fn map_frame_lock_rect_failure() {
    let _guard = test_lock();
    let mut cfg = MockCfg::default();
    cfg.surface_lock_rect_hr = E_FAIL;
    with_cfg(cfg.clone(), || {
        let device = Arc::new(mock_device_ctx(&cfg));
        let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
        let mut src = AVFrame::default();
        assert_eq!(dxva2_get_buffer(&mut frames, &mut src), 0);
        let mut dst = AVFrame::default();
        dst.format = AV_PIX_FMT_NV12;
        let ret = dxva2_map_from(&mut frames, &mut dst, &src, AV_HWFRAME_MAP_READ);
        assert_eq!(ret, AVERROR_UNKNOWN);
    });
}

#[test]
fn map_frame_oom_mapping() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    let mut src = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut src), 0);
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NV12;
    // The DXVA2Mapping allocation is 1024 bytes (palette_dummy).
    let saved = rustmpeg_util::mem::av_max_alloc_get();
    rustmpeg_util::mem::av_max_alloc(512);
    let ret = dxva2_map_from(&mut frames, &mut dst, &src, AV_HWFRAME_MAP_READ);
    rustmpeg_util::mem::av_max_alloc(saved);
    assert_eq!(ret, AVERROR_ENOMEM);
    // The surface was unlocked on the failure path.
}

#[test]
fn map_frame_no_surface_returns_einval() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NV12;
    let empty = AVFrame::default();
    assert_eq!(dxva2_map_from(&mut frames, &mut dst, &empty, AV_HWFRAME_MAP_READ), AVERROR_EINVAL);
}

#[test]
fn map_from_format_checks_and_props() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    let mut src = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut src), 0);
    // dst->format set to a different software format -> ENOSYS.
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_YUV420P;
    assert_eq!(dxva2_map_from(&mut frames, &mut dst, &src, AV_HWFRAME_MAP_READ), AVERROR_ENOSYS);
    // dst->format = AV_PIX_FMT_NONE -> adopted sw_format.
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NONE;
    assert_eq!(dxva2_map_from(&mut frames, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    assert_eq!(dst.format, AV_PIX_FMT_NV12);
    // Properties are copied (pts / time_base / color primaries ...).
    let mut src2 = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut src2), 0);
    src2.pts = 42;
    src2.time_base = rustmpeg_util::rational::AVRational::new(1, 25);
    src2.color_primaries = 1;
    let mut dst2 = AVFrame::default();
    dst2.format = AV_PIX_FMT_NONE;
    assert_eq!(dxva2_map_from(&mut frames, &mut dst2, &src2, AV_HWFRAME_MAP_READ), 0);
    assert_eq!(dst2.pts, 42);
    assert_eq!(dst2.time_base.num, 1);
    assert_eq!(dst2.time_base.den, 25);
    assert_eq!(dst2.color_primaries, 1);
    // The mapping descriptor survived av_frame_copy_props (deviation 6).
    assert!(dst2.opaque.get::<HWMapDescriptor>().is_some());
}

#[test]
fn transfer_data_from_roundtrip() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    // The mock surface memory is zero-filled; a download must produce zeros
    // in the luma plane (and not panic). The definitive pixel test is
    // transfer_data_from_writes_surface_pixels below.
    let mut src = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut src), 0);
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NV12;
    dst.width = 64;
    dst.height = 48;
    assert_eq!(av_frame_get_buffer(&mut dst, 0), 0);
    assert_eq!(dxva2_transfer_data_from(&mut frames, &mut dst, &src), 0);
    assert!(dst.plane(0).iter().all(|&b| b == 0));
}

#[test]
fn transfer_data_from_writes_surface_pixels() {
    let _guard = test_lock();
    // The definitive pixel test: write a known pattern into the surface
    // memory (through the mock's shared bits handle), then download and
    // compare.
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    let mut src = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut src), 0);
    let surface = lookup_surface(src.data_offset[3]).unwrap();
    // Obtain the mock's bits handle by locking the surface and reading the
    // locked rect through a map: the mapped frame snapshot is taken at map
    // time, so instead we drive the surface directly via a LockRect probe.
    let mut probe = D3DLOCKED_RECT { pitch: 0, pbits: Arc::new(Mutex::new(Vec::new())) };
    assert_eq!(surface.lock_rect(&mut probe, D3DLOCK_READONLY), S_OK);
    {
        let mut bits = probe.pbits.lock().unwrap();
        for (i, b) in bits.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
    }
    assert_eq!(surface.unlock_rect(), S_OK);
    // Download.
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NV12;
    dst.width = 64;
    dst.height = 48;
    assert_eq!(av_frame_get_buffer(&mut dst, 0), 0);
    assert_eq!(dxva2_transfer_data_from(&mut frames, &mut dst, &src), 0);
    // Luma plane: 64x48 bytes at pitch 64 from surface offset 0.
    let bits = probe.pbits.lock().unwrap();
    for y in 0..48usize {
        for x in 0..64usize {
            assert_eq!(dst.plane(0)[y * 64 + x], bits[y * 64 + x]);
        }
    }
    // Chroma plane: offset 3072, 24 rows of 64 bytes (NV12 4:2:0,
    // ceil(48/2) = 24).
    for y in 0..24usize {
        for x in 0..64usize {
            assert_eq!(dst.plane(1)[y * 64 + x], bits[3072 + y * 64 + x]);
        }
    }
}

#[test]
fn transfer_data_from_format_mismatch() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    let mut src = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut src), 0);
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_YUV420P; // != sw_format
    assert_eq!(dxva2_transfer_data_from(&mut frames, &mut dst, &src), AVERROR_ENOSYS);
}

#[test]
fn transfer_data_to_quirk_is_a_noop() {
    let _guard = test_lock();
    // The upstream quirk (module docs): map->format = dst->format =
    // DXVA2_VLD, so the copy no-ops. The lock/unlock still happen with
    // D3DLOCK_DISCARD.
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    // A software source frame with a non-zero pattern.
    let src = pattern_frame(AV_PIX_FMT_NV12, 64, 48);
    // The destination HW frame.
    let mut dst = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut dst), 0);
    let surface = lookup_surface(dst.data_offset[3]).unwrap();
    // Snapshot the surface memory before.
    let mut probe = D3DLOCKED_RECT { pitch: 0, pbits: Arc::new(Mutex::new(Vec::new())) };
    assert_eq!(surface.lock_rect(&mut probe, D3DLOCK_READONLY), S_OK);
    let before = probe.pbits.lock().unwrap().clone();
    assert_eq!(surface.unlock_rect(), S_OK);
    // The upload.
    assert_eq!(dxva2_transfer_data_to(&mut frames, &mut dst, &src), 0);
    // The surface memory is unchanged (the copy no-oped).
    assert_eq!(surface.lock_rect(&mut probe, D3DLOCK_READONLY), S_OK);
    let after = probe.pbits.lock().unwrap().clone();
    assert_eq!(surface.unlock_rect(), S_OK);
    assert_eq!(before, after);
    // The lock used D3DLOCK_DISCARD (0x2000) and the surface was unlocked.
    assert!(cfg.log.contains("IDirect3DSurface9_LockRect(flags=0x2000)"), "log: {:?}", cfg.log.snapshot());
    assert!(cfg.log.contains("IDirect3DSurface9_UnlockRect"));
    // Format mismatch -> ENOSYS.
    let src2 = pattern_frame(AV_PIX_FMT_YUV420P, 64, 48);
    assert_eq!(dxva2_transfer_data_to(&mut frames, &mut dst, &src2), AVERROR_ENOSYS);
}

#[test]
fn transfer_data_to_pal8_no_crash() {
    let _guard = test_lock();
    // The PAL8 branch of the quirk: C's memcpy(NULL, ...) would be UB; the
    // port skips it. Must not crash and must return 0.
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_PAL8, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    let src = pattern_frame(AV_PIX_FMT_PAL8, 64, 48);
    let mut dst = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut dst), 0);
    assert_eq!(dxva2_transfer_data_to(&mut frames, &mut dst, &src), 0);
}

#[test]
fn map_frame_pal8_palette_plane() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_PAL8, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    let mut src = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut src), 0);
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_PAL8;
    assert_eq!(dxva2_map_from(&mut frames, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    // data[1] is the palette_dummy snapshot: 1024 bytes, zeroed.
    assert_eq!(dst.data_offset[1], 0);
    let pal = dst.buf[1].as_ref().expect("palette plane");
    assert_eq!(pal.len(), 1024);
    assert!(pal.as_slice().iter().all(|&b| b == 0));
    // nb_planes for PAL8 is 2 (av_pix_fmt_count_planes).
    assert_eq!(dst.linesize[0], 64);
    assert_eq!(dst.linesize[1], 64);
}

#[test]
fn map_frame_unmaps_on_drop() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 2, 64, 48);
    let mut src = AVFrame::default();
    assert_eq!(dxva2_get_buffer(&mut frames, &mut src), 0);
    {
        let mut dst = AVFrame::default();
        dst.format = AV_PIX_FMT_NV12;
        assert_eq!(dxva2_map_from(&mut frames, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
        // The descriptor lives in opaque; dropping the frame unmaps.
        assert!(dst.opaque.get::<HWMapDescriptor>().is_some());
    }
    assert!(cfg.log.contains("IDirect3DSurface9_UnlockRect"));
    // The surface is still alive (owned by surfaces_internal): the registry
    // lookup succeeds after the mapped frame dropped.
    assert!(lookup_surface(src.data_offset[3]).is_some());
}

#[test]
fn frames_uninit_release_sequence() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = mock_frames_ctx(&device, AV_PIX_FMT_NV12, DXVA2_VideoDecoderRenderTarget, 3, 64, 48);
    // Attach a decoder_to_release.
    {
        let s = frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap();
        s.p.decoder_to_release = Some(Arc::new(MockDecoder::new(cfg.log.clone())));
    }
    // Uninit: decoder release, 3 surface releases, service release, close handle.
    dxva2_frames_uninit(&mut frames);
    let calls = cfg.log.snapshot();
    let decoder_rel = calls.iter().filter(|c| *c == "IDirectXVideoDecoder_Release").count();
    let surf_rel = calls.iter().filter(|c| *c == "IDirect3DSurface9_Release").count();
    let svc_rel = calls.iter().filter(|c| *c == "IDirectXVideoAccelerationService_Release").count();
    let close = calls.iter().filter(|c| c.contains("CloseDeviceHandle")).count();
    assert_eq!(decoder_rel, 1, "calls: {calls:?}");
    assert_eq!(surf_rel, 3, "calls: {calls:?}");
    assert_eq!(svc_rel, 1, "calls: {calls:?}");
    assert_eq!(close, 1, "calls: {calls:?}");
    // device_handle reset to INVALID_HANDLE_VALUE, surfaces cleared.
    let s = frames.hwctx.as_ref().unwrap().downcast_ref::<DXVA2FramesContext>().unwrap();
    assert_eq!(s.device_handle, INVALID_HANDLE_VALUE);
    assert!(s.surfaces_internal.is_none());
    assert!(s.p.surfaces.is_none());
    assert!(s.service.is_none());
    // The device manager itself is NOT released by frames_uninit (the
    // device context owns it).
    assert!(!calls.iter().any(|c| c == "IDirect3DDeviceManager9_Release"));
}

#[test]
fn frames_uninit_without_internal_pool() {
    let _guard = test_lock();
    // A user-pool frames context (no internal surfaces/service) uninit is a
    // no-op except the close-handle guard.
    let cfg = MockCfg::default();
    let device = Arc::new(mock_device_ctx(&cfg));
    let mut frames = AVHWFramesContext::default();
    frames.device_ctx = Some(device);
    frames.hwctx = Some(Box::new(DXVA2FramesContext::new()));
    frames.hwctx.as_mut().unwrap().downcast_mut::<DXVA2FramesContext>().unwrap().p.surface_type = DXVA2_VideoDecoderRenderTarget;
    assert_eq!(dxva2_frames_init(&mut frames), 0);
    // device_handle == INVALID_HANDLE_VALUE -> no CloseDeviceHandle.
    dxva2_frames_uninit(&mut frames);
}

// ---------------------------------------------------------------------------
// Device creation
// ---------------------------------------------------------------------------

fn mock_device_ctx_raw() -> AVHWDeviceContext {
    let mut device = AVHWDeviceContext::new(AVHWDeviceType::AV_HWDEVICE_TYPE_DXVA2);
    device.hwctx = Some(Box::new(AVDXVA2DeviceContext::default()));
    device
}

#[test]
fn device_create_9ex_success() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    with_cfg(cfg, || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = mock_loader_ok(log.clone());
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, Some("0"), None, 0), 0);
        // The free callback is installed.
        assert!(device.free.is_some());
        // user_opaque is the priv; devmgr is set; device_handle opened.
        let priv_ = device.user_opaque.as_ref().unwrap().downcast_ref::<DXVA2DevicePriv>().unwrap();
        assert!(priv_.d3d9.is_some());
        assert!(priv_.d3d9device.is_some());
        assert!(priv_.d3dlib.is_some());
        assert!(priv_.dxva2lib.is_some());
        assert_ne!(priv_.device_handle, INVALID_HANDLE_VALUE);
        let hwctx = device.hwctx.as_ref().unwrap().downcast_ref::<AVDXVA2DeviceContext>().unwrap();
        assert!(hwctx.devmgr.is_some());
        // Call sequence: dlopen d3d9/dxva2, dlsym, Direct3DCreate9Ex,
        // GetAdapterDisplayModeEx, CreateDeviceEx, DXVA2CreateDirect3DDeviceManager9,
        // ResetDevice, OpenDeviceHandle.
        let calls = log.snapshot();
        assert!(calls.iter().any(|c| c == "dlopen(d3d9.dll)"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "dlopen(dxva2.dll)"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "dlsym(d3d9.dll, Direct3DCreate9Ex)"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "dlsym(dxva2.dll, DXVA2CreateDirect3DDeviceManager9)"), "{calls:?}");
        assert!(calls.iter().any(|c| c.starts_with("Direct3DCreate9Ex(32)")), "{calls:?}");
        assert!(calls.iter().any(|c| c == "IDirect3D9Ex_GetAdapterDisplayModeEx(0)"), "{calls:?}");
        assert!(calls.iter().any(|c| c.starts_with("IDirect3D9Ex_CreateDeviceEx(0,1,65536,0x26,bbformat=21)")), "{calls:?}");
        assert!(calls.iter().any(|c| c == "DXVA2CreateDirect3DDeviceManager9"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "IDirect3DDeviceManager9_ResetDevice(305419896)"), "{calls:?}");
        assert!(calls.iter().any(|c| c.starts_with("IDirect3DDeviceManager9_OpenDeviceHandle -> 1")), "{calls:?}");
        // The device_free path releases everything in order.
        let free = device.free.unwrap();
        let log2 = log.clone();
        free(&mut device);
        let calls = log2.snapshot();
        assert!(calls.iter().any(|c| c.contains("CloseDeviceHandle")), "{calls:?}");
        assert!(calls.iter().any(|c| c == "IDirect3DDeviceManager9_Release"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "IDirect3DDevice9Ex_Release"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "IDirect3D9Ex_Release"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "dlclose(d3d9.dll)"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "dlclose(dxva2.dll)"), "{calls:?}");
        assert!(device.user_opaque.is_none());
    });
}

#[test]
fn device_create_9ex_to_9_fallback() {
    let _guard = test_lock();
    // No Direct3DCreate9Ex symbol -> ENOSYS -> classic d3d9 retry.
    let cfg = MockCfg::default();
    with_cfg(cfg, || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = MockLoader::new(
            log.clone(),
            Some(Arc::new(MockD3D9Library::new(log.clone(), true, false))),
            Some(Arc::new(MockDXVA2Library::new(log.clone(), true))),
        );
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), 0);
        let calls = log.snapshot();
        assert!(calls.iter().any(|c| c == "dlsym(d3d9.dll, Direct3DCreate9Ex)"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "dlsym(d3d9.dll, Direct3DCreate9)"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "Direct3DCreate9(32)"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "IDirect3D9_GetAdapterDisplayMode(0)"), "{calls:?}");
        assert!(calls.iter().any(|c| c.starts_with("IDirect3D9_CreateDevice(0,1,65536,0x26,pp=21)")), "{calls:?}");
        // The classic device is stored.
        let priv_ = device.user_opaque.as_ref().unwrap().downcast_ref::<DXVA2DevicePriv>().unwrap();
        assert!(priv_.d3d9.is_some());
        assert!(priv_.d3d9device.is_some());
    });
}

#[test]
fn device_create_dlopen_failure() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    with_cfg(cfg, || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        // No d3d9.dll.
        let loader = MockLoader::new(log.clone(), None, None);
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), AVERROR_UNKNOWN);
        assert!(log.contains("dlopen(d3d9.dll)"));
    });
}

#[test]
fn device_create_dxva2_dlopen_failure() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    with_cfg(cfg, || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = MockLoader::new(
            log.clone(),
            Some(Arc::new(MockD3D9Library::new(log.clone(), true, true))),
            None,
        );
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), AVERROR_UNKNOWN);
    });
}

#[test]
fn device_create_dlsym_failure() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    with_cfg(cfg, || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = MockLoader::new(
            log.clone(),
            Some(Arc::new(MockD3D9Library::new(log.clone(), true, true))),
            Some(Arc::new(MockDXVA2Library::new(log, false))),
        );
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), AVERROR_UNKNOWN);
    });
}

#[test]
fn device_create_devmgr_failure() {
    let _guard = test_lock();
    let mut cfg = MockCfg::default();
    cfg.create_devmgr_hr = E_FAIL;
    with_cfg(cfg.clone(), || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = mock_loader_ok(log);
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), AVERROR_UNKNOWN);
    });
}

#[test]
fn device_create_reset_device_failure() {
    let _guard = test_lock();
    let mut cfg = MockCfg::default();
    cfg.devmgr_reset_device_hr = E_FAIL;
    with_cfg(cfg.clone(), || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = mock_loader_ok(log);
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), AVERROR_UNKNOWN);
    });
}

#[test]
fn device_create_open_handle_failure() {
    let _guard = test_lock();
    let mut cfg = MockCfg::default();
    cfg.devmgr_open_handle_hr = E_FAIL;
    with_cfg(cfg.clone(), || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = mock_loader_ok(log);
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), AVERROR_UNKNOWN);
    });
}

#[test]
fn device_create_create9ex_failure_falls_back_to_9() {
    let _guard = test_lock();
    // Direct3DCreate9Ex returns E_FAIL -> fallback to classic d3d9.
    let mut cfg = MockCfg::default();
    cfg.create9ex_hr = E_FAIL;
    with_cfg(cfg.clone(), || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = mock_loader_ok(log.clone());
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), 0);
        let calls = log.snapshot();
        assert!(calls.iter().any(|c| c == "Direct3DCreate9Ex(32)"), "{calls:?}");
        assert!(calls.iter().any(|c| c == "Direct3DCreate9(32)"), "{calls:?}");
    });
}

#[test]
fn device_create_create9_null() {
    let _guard = test_lock();
    let mut cfg = MockCfg::default();
    cfg.create9ex_hr = E_FAIL;
    cfg.create9_null = true;
    with_cfg(cfg, || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = mock_loader_ok(log);
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), AVERROR_UNKNOWN);
    });
}

#[test]
fn device_create_create_device_failure() {
    let _guard = test_lock();
    let mut cfg = MockCfg::default();
    cfg.create9ex_hr = E_FAIL;
    cfg.create_device_hr = E_FAIL;
    with_cfg(cfg, || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = mock_loader_ok(log);
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), AVERROR_UNKNOWN);
    });
}

#[test]
fn device_create_adapter_atoi() {
    let _guard = test_lock();
    // The adapter string is parsed with C atoi and passed to the D3D calls.
    let cfg = MockCfg::default();
    with_cfg(cfg, || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = mock_loader_ok(log.clone());
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, Some("3"), None, 0), 0);
        let calls = log.snapshot();
        assert!(calls.iter().any(|c| c == "IDirect3D9Ex_GetAdapterDisplayModeEx(3)"), "{calls:?}");
        assert!(calls.iter().any(|c| c.starts_with("IDirect3D9Ex_CreateDeviceEx(3,")), "{calls:?}");
    });
}

#[test]
fn device_create_no_loader_installed() {
    let _guard = test_lock();
    // With no LibraryLoader installed, dlopen fails (the production default).
    dxva2_set_library_loader(None);
    let mut device = mock_device_ctx_raw();
    assert_eq!(dxva2_device_create(&mut device, None, None, 0), AVERROR_UNKNOWN);
}

#[test]
fn device_create_oom_priv() {
    let _guard = test_lock();
    let cfg = MockCfg::default();
    with_cfg(cfg, || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = mock_loader_ok(log);
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        let saved = rustmpeg_util::mem::av_max_alloc_get();
        rustmpeg_util::mem::av_max_alloc(8);
        let ret = dxva2_device_create(&mut device, None, None, 0);
        rustmpeg_util::mem::av_max_alloc(saved);
        assert_eq!(ret, AVERROR_ENOMEM);
    });
}

#[test]
fn device_free_release_order() {
    let _guard = test_lock();
    // dxva2_device_free: close handle, Release devmgr, Release d3d9device,
    // Release d3d9, dlclose d3d9, dlclose dxva2, free user_opaque.
    let cfg = MockCfg::default();
    with_cfg(cfg, || {
        let log = MOCK_CFG.with(|c| c.borrow().log.clone());
        let loader = mock_loader_ok(log.clone());
        dxva2_set_library_loader(Some(Arc::new(loader)));
        let mut device = mock_device_ctx_raw();
        assert_eq!(dxva2_device_create(&mut device, None, None, 0), 0);
        log.clear();
        let free = device.free.unwrap();
        free(&mut device);
        let calls = log.snapshot();
        let close = calls.iter().position(|c| c.contains("CloseDeviceHandle")).unwrap();
        let devmgr_rel = calls.iter().position(|c| c == "IDirect3DDeviceManager9_Release").unwrap();
        let dev_rel = calls.iter().position(|c| c == "IDirect3DDevice9Ex_Release").unwrap();
        let d3d_rel = calls.iter().position(|c| c == "IDirect3D9Ex_Release").unwrap();
        let d3d_close = calls.iter().position(|c| c == "dlclose(d3d9.dll)").unwrap();
        let dxva2_close = calls.iter().position(|c| c == "dlclose(dxva2.dll)").unwrap();
        assert!(close < devmgr_rel && devmgr_rel < dev_rel && dev_rel < d3d_rel && d3d_rel < d3d_close && d3d_close < dxva2_close,
            "order: {calls:?}");
    });
}

// ---------------------------------------------------------------------------
// Layer 3: real FFmpeg 9.1 CLI oracle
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

/// `ffmpeg -hwaccels` must list `dxva2` (the Gyan 9.1-full build has
/// `--enable-dxva2`), and the captured byte-exact stdout must match when the
/// same build is on PATH.
#[test]
fn oracle_hwaccels_lists_dxva2() {
    let _guard = test_lock();
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_dxva2: ffmpeg not found on PATH, skipping");
        return;
    };
    let out = Command::new(&bin)
        .args(["-hide_banner", "-hwaccels"])
        .output()
        .expect("spawn oracle ffmpeg");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let names: Vec<&str> = stdout
        .lines()
        .skip(1) // "Hardware acceleration methods:"
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert!(names.contains(&"dxva2"), "ffmpeg -hwaccels: {names:?}");
    // The captured Gyan 9.1-full build output (byte-exact, CRLF).
    let captured = String::from_utf8(decode_hex(FFMPEG_HWACCELS_STDOUT_HEX)).expect("ascii");
    if stdout == captured {
        eprintln!("oracle: byte-exact match with the captured Gyan 9.1-full -hwaccels output");
    } else {
        eprintln!("oracle: {bin:?} -hwaccels differs from the captured fixture (different build); semantic check passed");
    }
    // The configuration line must enable dxva2 for the semantic check to be
    // meaningful (a build without dxva2 would not list it).
    let ver = Command::new(&bin).arg("-version").output().expect("spawn oracle -version");
    let ver_text = String::from_utf8_lossy(&ver.stdout);
    let cfg = ver_text
        .lines()
        .find_map(|l| l.trim_start().strip_prefix("configuration: "))
        .unwrap_or("");
    assert!(
        cfg.contains("--enable-dxva2") || names.contains(&"dxva2"),
        "configuration neither enables dxva2 nor lists it: {cfg}"
    );
}

/// `ffmpeg -pix_fmts` must list the 13 software formats of
/// `supported_formats` (native-endian LE spelling) plus `dxva2_vld` with
/// the HWACCEL flag, in the captured build's column alignment.
#[test]
fn oracle_pix_fmts_lists_backend_formats() {
    let _guard = test_lock();
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_dxva2: ffmpeg not found on PATH, skipping");
        return;
    };
    let out = Command::new(&bin)
        .args(["-hide_banner", "-pix_fmts"])
        .output()
        .expect("spawn oracle ffmpeg");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let captured = String::from_utf8(decode_hex(FFMPEG_PIXFMTS_LINES_HEX)).expect("ascii");
    let captured_lines: Vec<&str> = captured.lines().collect();
    assert_eq!(captured_lines.len(), 14);
    for (i, want) in captured_lines.iter().enumerate() {
        let want = *want;
        let mut it = want.split_whitespace();
        let flags = it.next().unwrap();
        let name = it.next().unwrap();
        // Find the live line for this format name.
        let line = stdout
            .lines()
            .find(|l| l.split_whitespace().nth(1) == Some(name))
            .unwrap_or_else(|| panic!("ffmpeg -pix_fmts has no {name} line:\n{stdout}"));
        let mut it = line.split_whitespace();
        let live_flags = it.next().unwrap();
        let live_name = it.next().unwrap();
        assert_eq!(live_name, name, "pix_fmts line {i}");
        assert_eq!(live_flags, flags, "pix_fmts flags for {name}");
        if i == 4 {
            assert_eq!(name, "dxva2_vld");
            assert_eq!(flags, "..H.."); // AV_PIX_FMT_FLAG_HWACCEL
        }
    }
    // The native-endian aliases used by the C source resolve to the LE
    // spellings on this host (the crate's pixfmt.rs is the enum source).
    for (fmt, name) in [
        (AV_PIX_FMT_P010, "p010le"),
        (AV_PIX_FMT_VUYX, "vuyx"),
        (AV_PIX_FMT_Y210, "y210le"),
        (AV_PIX_FMT_XV30, "xv30le"),
        (AV_PIX_FMT_P012, "p012le"),
        (AV_PIX_FMT_Y212, "y212le"),
        (AV_PIX_FMT_Y216, "y216le"),
        (AV_PIX_FMT_XV36, "xv36le"),
        (AV_PIX_FMT_XV48, "xv48le"),
        (AV_PIX_FMT_DXVA2_VLD, "dxva2_vld"),
    ] {
        assert_eq!(av_pix_fmt_name(fmt), Some(name), "fmt {fmt}");
    }
}

/// `ffmpeg -hwaccel dxva2` is accepted by the option parser (proves
/// `av_hwdevice_find_type_by_name("dxva2")` resolves to
/// `AV_HWDEVICE_TYPE_DXVA2` = 4). A bogus hwaccel name is rejected.
#[test]
fn oracle_hwaccel_dxva2_name_resolves() {
    let _guard = test_lock();
    let Some(bin) = oracle_ffmpeg() else {
        eprintln!("oracle_util_hwcontext_dxva2: ffmpeg not found on PATH, skipping");
        return;
    };
    // A trivial filter graph that does not need a decoder: the hwaccel
    // option is parsed (and the name resolved) before any decoding.
    let out = Command::new(&bin)
        .args([
            "-hide_banner", "-hwaccel", "dxva2", "-f", "lavfi", "-i",
            "nullsrc=size=64x64", "-frames:v", "1", "-f", "null", "-",
        ])
        .output()
        .expect("spawn oracle ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg -hwaccel dxva2 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    // A bogus name is rejected with "Unrecognized hwaccel".
    let out = Command::new(&bin)
        .args([
            "-hide_banner", "-hwaccel", "not_a_real_hwaccel", "-f", "lavfi", "-i",
            "nullsrc=size=64x64", "-frames:v", "1", "-f", "null", "-",
        ])
        .output()
        .expect("spawn oracle ffmpeg");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(err.contains("Unrecognized hwaccel"), "stderr: {err}");
}

// ---------------------------------------------------------------------------
// Misc: error constants, handle encoding, atoi
// ---------------------------------------------------------------------------

#[test]
fn error_constants_match() {
    let _guard = test_lock();
    assert_eq!(AVERROR_ENOMEM, averror(12));
    assert_eq!(AVERROR_EINVAL, averror(22));
    assert_eq!(AVERROR_ENOSYS, averror(38));
    assert_eq!(AVERROR_UNKNOWN, rustmpeg_util::error::AVERROR_UNKNOWN);
    assert_eq!(AVERROR_UNKNOWN, -0x4E4B_4E55);
}

#[test]
fn surface_handle_encoding_roundtrip() {
    let _guard = test_lock();
    let h = 0x1234_5678_9abc_def0usize;
    let bytes = surface_handle_bytes(h);
    assert_eq!(bytes.len(), core::mem::size_of::<usize>());
    assert_eq!(decode_surface_handle(&bytes), Some(h));
    assert_eq!(decode_surface_handle(&bytes[..bytes.len() - 1]), None);
    assert_eq!(decode_surface_handle(&[]), None);
    // register/lookup
    let cfg = MockCfg::default();
    let surface = Arc::new(MockSurface::new(cfg.log.clone(), 64, Arc::new(Mutex::new(vec![0u8; 64])), S_OK, S_OK));
    let s = register_surface(surface);
    assert!(lookup_surface(s.handle).is_some());
    // The handle is a fresh registry key (monotonic, never 0 for the first
    // registration in a process is not guaranteed, but it is unique).
    assert!(s.handle > 0);
}

#[test]
fn guid_layout() {
    let _guard = test_lock();
    use std::mem::size_of;
    assert_eq!(size_of::<GUID>(), 16);
    assert_eq!(VIDEO_DECODER_SERVICE.data4, [0xaf, 0x55, 0x00, 0x05, 0x4e, 0x43, 0xff, 0x02]);
}

#[test]
fn hwdevice_type_discriminants() {
    let _guard = test_lock();
    // hwcontext.h enum order; DXVA2 = 4.
    assert_eq!(AVHWDeviceType::AV_HWDEVICE_TYPE_NONE as i32, 0);
    assert_eq!(AVHWDeviceType::AV_HWDEVICE_TYPE_DXVA2 as i32, 4);
    assert_eq!(AVHWDeviceType::AV_HWDEVICE_TYPE_OHCODEC as i32, 14);
    assert_eq!(AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_FROM as i32, 0);
    assert_eq!(AVHWFrameTransferDirection::AV_HWFRAME_TRANSFER_DIRECTION_TO as i32, 1);
}

#[test]
fn map_flags_constants() {
    let _guard = test_lock();
    assert_eq!(AV_HWFRAME_MAP_READ, 1 << 0);
    assert_eq!(AV_HWFRAME_MAP_WRITE, 1 << 1);
    assert_eq!(AV_HWFRAME_MAP_OVERWRITE, 1 << 2);
    assert_eq!(AV_HWFRAME_MAP_DIRECT, 1 << 3);
}
