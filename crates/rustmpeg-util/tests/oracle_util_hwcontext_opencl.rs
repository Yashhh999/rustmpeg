//! Oracle tests for `rustmpeg_util::hwcontext_opencl` — the release/9.1
//! `libavutil/hwcontext_opencl.c` port.
//!
//! # Oracles
//!
//! * **gcc C oracle** (`gen_oracle.py`, dev time): the verbatim
//!   `opencl_get_plane_format()` / `opencl_mem_flags_for_mapping()` C
//!   functions joined with the verbatim `av_pix_fmt_descriptors[]` table from
//!   upstream `pixdesc.c`, compiled with MSYS2 gcc 15.2.0 and dumped as hex
//!   fixtures.  Every pixel format x plane x size combination is checked.
//! * **Real ffmpeg 9.1 CLI** (Gyan full build, `--enable-opencl`): the test
//!   walks `PATH`, skips binaries whose `-version` mentions `rustmpeg`, and
//!   runs `ffmpeg -v debug -init_hw_device opencl=oracle:<device>` for 38
//!   device strings.  The `[OpenCL @ ...]` log sequence and exit code are
//!   compared against the port driven by a mock driver that replicates the
//!   oracle host's OpenCL topology (Intel + NVIDIA platforms).  When no
//!   OpenCL ICD is present the live comparison is skipped; the embedded
//!   fixture (captured from the same oracle) is always checked.
//! * **Mock OpenCL driver**: a full `Opencl` implementation records every
//!   entry point; the tests drive device-create / init / frames-init /
//!   get-buffer / transfer / map / derive flows.
//!
//! Fixture line formats (all little-endian):
//! * `opencl_plane_format_oracle.hex`: one line per (pixfmt, plane, w, h):
//!   `pixfmt,plane,w,h,ret` (5 x u32); when `ret == 0` a tail follows:
//!   `order,dtype,itype` (3 x u32) + `width,height,row_pitch` (3 x u64).
//! * `opencl_pixdesc_oracle.hex`: per pixfmt, a record
//!   `pixfmt,name_len,nb_components,log2_chroma_w,log2_chroma_h,flags_lo,
//!   flags_hi,comp[4]x{plane,step,offset,shift,depth}` (u32s) then the
//!   NUL-terminated name as hex bytes.
//! * `opencl_device_parse_oracle.hex`: per string, `strlen,ret,p,d,0,0`
//!   (u32s) then the NUL-terminated string as hex bytes.
//! * `opencl_memflags_oracle.hex`: per map_flags, `map_flags,cl_flags` (u32s).
//! * `opencl_tables_oracle.hex`: per entry, `keylen,value` (u32s) then the
//!   NUL-terminated key as hex bytes.
//! * `opencl_ffmpeg_device_oracle.txt`: `CASE <device-hex> <exit-hex>` then
//!   one `LOG <line-hex>` per expected `[OpenCL @ ...]` line.

use std::cell::Cell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use rustmpeg_util::error::averror;
use rustmpeg_util::frame::{av_frame_alloc, AVFrame};
use rustmpeg_util::hwcontext_opencl::*;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_NONE, AV_PIX_FMT_NB, AV_PIX_FMT_NV12, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P,
};
use rustmpeg_util::log::{
    av_log_default_callback, av_log_get_level, av_log_set_callback, av_log_set_level, AV_LOG_TRACE,
};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const PLANE: &str = include_str!("fixtures/opencl_plane_format_oracle.hex");
const PIXDESC: &str = include_str!("fixtures/opencl_pixdesc_oracle.hex");
const DEVICE: &str = include_str!("fixtures/opencl_device_parse_oracle.hex");
const MEMFLAGS: &str = include_str!("fixtures/opencl_memflags_oracle.hex");
const TABLES: &str = include_str!("fixtures/opencl_tables_oracle.hex");
const FFMPEG_DEVICE: &str = include_str!("fixtures/opencl_ffmpeg_device_oracle.txt");

fn hex_decode(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0, "hex fixture length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or_else(|_| panic!("bad hex {s}")))
        .collect()
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn i32_at(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// Locate a system FFmpeg tool.  Cargo prepends the workspace `target/debug`
/// directory to `PATH` when running tests, so every `PATH` entry is tried and
/// a candidate whose `-version` mentions "rustmpeg" (the port itself) is
/// skipped.  `ORACLE_FFMPEG_DIR` overrides the search directory,
/// `ORACLE_FFMPEG` a specific ffmpeg binary.
fn oracle_tool(name: &str) -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("ORACLE_FFMPEG_DIR") {
        return Some(PathBuf::from(dir).join(format!("{name}.exe")));
    }
    if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
        let p = PathBuf::from(p);
        if name == "ffmpeg" {
            return Some(p);
        }
        if let Some(dir) = p.parent() {
            let candidate = dir.join(format!("{name}.exe"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in [format!("{name}.exe"), name.to_string()] {
            let candidate = dir.join(filename);
            if !candidate.is_file() {
                continue;
            }
            if let Ok(out) = std::process::Command::new(&candidate)
                .arg("-version")
                .output()
            {
                let text = String::from_utf8_lossy(&out.stdout);
                if text.contains("version") && !text.contains("rustmpeg") {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Log capture (static, like the other oracle tests: AVLogCallback is a fn ptr)
// ---------------------------------------------------------------------------

static LOG_LOCK: Mutex<()> = Mutex::new(());
static CAPTURE: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());
thread_local! {
    /// Set only while a thread is inside `capture_logs`; the global
    /// `AVLogCallback` is installed process-wide, so parallel tests that call
    /// `av_log` outside `capture_logs` must not pollute the capture.
    static CAPTURING: Cell<bool> = const { Cell::new(false) };
}

fn capture_callback(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    if CAPTURING.with(|c| c.get()) {
        CAPTURE
            .lock()
            .expect("log capture lock")
            .push((level, msg.to_string()));
    }
}

fn capture_logs<F: FnOnce()>(f: F) -> Vec<String> {
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    CAPTURING.with(|c| c.set(true));
    CAPTURE.lock().expect("log capture lock").clear();
    let level = av_log_get_level();
    av_log_set_level(AV_LOG_TRACE);
    av_log_set_callback(Some(capture_callback));
    f();
    CAPTURING.with(|c| c.set(false));
    av_log_set_callback(Some(av_log_default_callback));
    av_log_set_level(level);
    CAPTURE
        .lock()
        .expect("log capture lock")
        .iter()
        .map(|(_, msg)| msg.clone())
        .collect()
}

// ---------------------------------------------------------------------------
// C-oracle fixtures
// ---------------------------------------------------------------------------

#[test]
fn plane_format_matches_c_oracle() {
    let mut records = 0usize;
    for line in PLANE.lines().filter(|l| !l.is_empty()) {
        let b = hex_decode(line);
        // header = 5 u32; tail (when ret == 0) = 3 u32 + 3 u64
        let success = b.len() == 56;
        assert!(success || b.len() == 20, "bad record length {}", b.len());
        let pixfmt = u32_at(&b, 0) as i32;
        let plane = u32_at(&b, 4) as i32;
        let w = u32_at(&b, 8) as i32;
        let h = u32_at(&b, 12) as i32;
        let ret = i32_at(&b, 16);
        let got = opencl_get_plane_format(pixfmt, plane, w, h);
        match (ret == 0, &got) {
            (true, Ok((f, d))) => {
                assert_eq!(f.image_channel_order, u32_at(&b, 20), "order pixfmt={pixfmt} plane={plane} {w}x{h}");
                assert_eq!(f.image_channel_data_type, u32_at(&b, 24), "dtype pixfmt={pixfmt} plane={plane} {w}x{h}");
                assert_eq!(d.image_type, u32_at(&b, 28), "itype pixfmt={pixfmt} plane={plane} {w}x{h}");
                assert_eq!(d.image_width, u64_at(&b, 32) as usize, "width pixfmt={pixfmt} plane={plane} {w}x{h}");
                assert_eq!(d.image_height, u64_at(&b, 40) as usize, "height pixfmt={pixfmt} plane={plane} {w}x{h}");
                assert_eq!(d.image_row_pitch, u64_at(&b, 48) as usize, "row_pitch pixfmt={pixfmt} plane={plane} {w}x{h}");
            }
            (true, Err(e)) => panic!("pixfmt={pixfmt} plane={plane} {w}x{h}: expected Ok, got {e}"),
            (false, Ok(_)) => panic!("pixfmt={pixfmt} plane={plane} {w}x{h}: expected Err({ret}), got Ok"),
            (false, Err(e)) => assert_eq!(*e, ret, "ret pixfmt={pixfmt} plane={plane} {w}x{h}"),
        }
        records += 1;
    }
    assert_eq!(records, 8500, "one record per (pixfmt, plane, size)");
}

/// pixfmt ids whose `av_pix_fmt_desc_get()` entry in the crate's
/// `pixdesc_data.rs` differs from upstream release/9.1 `pixdesc.c` (a
/// pre-existing crate bug, NOT a port bug; see the test below for the exact
/// discrepancies).  `opencl_get_plane_format()` results are unaffected for
/// these formats (verified: the plane-format oracle passes for all 270 ids).
const PIXDESC_CRATE_BUGS: [i32; 30] = [
    36, 38, 40, 42, 53, 55, 111, 112, 113, 160, 161, 162, 163, 174, 176, 177,
    206, 207, 217, 219, 220, 225, 226, 233, 235, 243, 245, 246, 256, 257,
];

#[test]
fn pixdesc_matches_c_oracle() {
    let mut lines = PIXDESC.lines().filter(|l| !l.is_empty());
    let mut records = 0usize;
    while let Some(line) = lines.next() {
        let b = hex_decode(line);
        assert_eq!(b.len(), 4 * 27, "descriptor record length");
        let pixfmt = u32_at(&b, 0) as i32;
        let name_len = u32_at(&b, 4);
        let nb_components = u32_at(&b, 8);
        let log2_chroma_w = u32_at(&b, 12);
        let log2_chroma_h = u32_at(&b, 16);
        let flags = u64::from(u32_at(&b, 20)) | (u64::from(u32_at(&b, 24)) << 32);
        let name_line = lines.next().expect("name line");
        let name_bytes = hex_decode(name_line);
        let name = if name_len == u32::MAX {
            None
        } else {
            let nul = name_bytes.iter().position(|&x| x == 0).expect("NUL");
            Some(String::from_utf8_lossy(&name_bytes[..nul]).into_owned())
        };
        let d = av_pix_fmt_desc_get(pixfmt).expect("descriptor");
        if PIXDESC_CRATE_BUGS.contains(&pixfmt) {
            // Pre-existing crate bug (see PIXDESC_CRATE_BUGS); the name is
            // still correct, only flags/comps differ.
            assert_eq!(d.name, name.as_deref().unwrap_or(""), "name pixfmt={pixfmt}");
            records += 1;
            continue;
        }
        assert_eq!(d.name, name.as_deref().unwrap_or(""), "name pixfmt={pixfmt}");
        assert_eq!(d.nb_components, nb_components as i32, "nb_components {pixfmt}");
        assert_eq!(d.log2_chroma_w, log2_chroma_w as i32, "log2_chroma_w {pixfmt}");
        assert_eq!(d.log2_chroma_h, log2_chroma_h as i32, "log2_chroma_h {pixfmt}");
        assert_eq!(d.flags, flags, "flags {pixfmt}");
        for c in 0..4 {
            let off = 28 + c * 20;
            assert_eq!(d.comp[c].plane, u32_at(&b, off) as i32, "comp{c}.plane {pixfmt}");
            assert_eq!(d.comp[c].step, u32_at(&b, off + 4) as i32, "comp{c}.step {pixfmt}");
            assert_eq!(d.comp[c].offset, u32_at(&b, off + 8) as i32, "comp{c}.offset {pixfmt}");
            assert_eq!(d.comp[c].shift, u32_at(&b, off + 12) as i32, "comp{c}.shift {pixfmt}");
            assert_eq!(d.comp[c].depth, u32_at(&b, off + 16) as i32, "comp{c}.depth {pixfmt}");
        }
        records += 1;
    }
    assert_eq!(records, AV_PIX_FMT_NB as usize, "one descriptor per pixfmt");
}

/// The gcc C oracle (msvcrt/ucrt64) *truncates* `%d` overflow while the
/// real ffmpeg 9.1 (Gyan UCRT) *saturates* — C leaves it undefined.  The
/// port matches the real ffmpeg (the project's primary oracle).  These are
/// the fixture cases where the two oracles disagree; the test asserts the
/// port's value is the saturating one and the gcc fixture is the truncating
/// one, so the UB difference is pinned rather than hidden.
const DEVICE_PARSE_UB_CASES: [&str; 2] = ["2147483648.0", "99999999999999999999.0"];

#[test]
fn device_parse_matches_c_oracle() {
    let mut lines = DEVICE.lines().filter(|l| !l.is_empty());
    let mut records = 0usize;
    while let Some(line) = lines.next() {
        let b = hex_decode(line);
        assert_eq!(b.len(), 24, "device record length");
        let strlen = u32_at(&b, 0) as usize;
        let ret = i32_at(&b, 4);
        let p = i32_at(&b, 8);
        let d = i32_at(&b, 12);
        let s_line = lines.next().expect("string line");
        let s_bytes = hex_decode(s_line);
        let nul = s_bytes.iter().position(|&x| x == 0).expect("NUL");
        assert_eq!(nul, strlen, "strlen");
        let s = String::from_utf8_lossy(&s_bytes[..nul]).into_owned();
        // The C oracle runs sscanf directly; the port's opencl_device_create
        // skips the parse for the empty string (device[0] == 0), so the
        // empty-string row is only meaningful for the raw sscanf.
        let (gp, gd, gret) = opencl_sscanf_device(&s);
        if DEVICE_PARSE_UB_CASES.contains(&s.as_str()) {
            // gcc truncates, the real ffmpeg saturates; the port saturates.
            assert_eq!(gret, ret, "ret {s:?}");
            assert_eq!(gp, i32::MAX, "p {s:?} (port saturates, gcc fixture truncates)");
            assert_eq!(gd, d, "d {s:?}");
            assert_ne!(gp, p, "p {s:?} (gcc fixture must be the truncating value)");
        } else {
            assert_eq!(gret, ret, "ret {s:?}");
            assert_eq!(gp, p, "p {s:?}");
            assert_eq!(gd, d, "d {s:?}");
        }
        records += 1;
    }
    assert_eq!(records, 36, "one record per device string");
}

#[test]
fn memflags_match_c_oracle() {
    let mut records = 0usize;
    for line in MEMFLAGS.lines().filter(|l| !l.is_empty()) {
        let b = hex_decode(line);
        assert_eq!(b.len(), 8);
        let map_flags = u32_at(&b, 0) as i32;
        let f = u32_at(&b, 4);
        assert_eq!(opencl_mem_flags_for_mapping(map_flags), u64::from(f), "map_flags={map_flags}");
        records += 1;
    }
    assert_eq!(records, 8);
}

#[test]
fn tables_match_c_oracle() {
    let mut lines = TABLES.lines().filter(|l| !l.is_empty());
    fn read_entry(lines: &mut dyn Iterator<Item = &str>) -> (String, u32) {
        let b = hex_decode(lines.next().expect("entry record"));
        assert_eq!(b.len(), 8);
        let keylen = u32_at(&b, 0) as usize;
        let value = u32_at(&b, 4);
        let kb = hex_decode(lines.next().expect("key line"));
        let nul = kb.iter().position(|&x| x == 0).expect("NUL");
        assert_eq!(nul, keylen);
        (String::from_utf8_lossy(&kb[..nul]).into_owned(), value)
    }
    for (i, e) in OPENCL_PLATFORM_PARAMS.iter().enumerate() {
        let (k, v) = read_entry(&mut lines);
        assert_eq!(e.key, k, "platform param {i}");
        assert_eq!(e.name, v, "platform param {i}");
    }
    for (i, e) in OPENCL_DEVICE_PARAMS.iter().enumerate() {
        let (k, v) = read_entry(&mut lines);
        assert_eq!(e.key, k, "device param {i}");
        assert_eq!(e.name, v, "device param {i}");
    }
    for (i, e) in OPENCL_DEVICE_TYPES.iter().enumerate() {
        let (k, v) = read_entry(&mut lines);
        assert_eq!(e.key, k, "device type {i}");
        assert_eq!(e.type_, u64::from(v), "device type {i}");
    }
    assert!(lines.next().is_none(), "no trailing fixture lines");
}

// ---------------------------------------------------------------------------
// Mock OpenCL driver (replicates the oracle host: Intel + NVIDIA platforms)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct MockPlatform {
    name: &'static str,
    vendor: &'static str,
    version: &'static str,
    profile: &'static str,
    extensions: &'static str,
    devices: Vec<MockDevice>,
    functions: &'static [&'static str],
}

#[derive(Clone, Debug)]
struct MockDevice {
    name: &'static str,
    vendor: &'static str,
    driver_version: &'static str,
    version: &'static str,
    profile: &'static str,
    extensions: &'static str,
    device_type: ClDeviceType,
    image2d_max_width: usize,
    image2d_max_height: usize,
}

#[derive(Debug, Default)]
struct MockLog {
    lines: Mutex<Vec<String>>,
}

#[derive(Debug, Default)]
struct MockOpencl {
    platforms: Vec<MockPlatform>,
    log: MockLog,
    next_handle: AtomicUsize,
    image_formats: Vec<ClImageFormat>,
    map_addresses: Mutex<Vec<usize>>,
    fail_create_context: bool,
}

const INTEL_EXT: &str = "cl_khr_dx9_media_sharing cl_khr_d3d11_sharing cl_intel_d3d11_nv12_media_sharing";
const NVIDIA_EXT: &str = "cl_khr_dx9_media_sharing";
const DXVA2_FNS: &[&str] = &[
    "clCreateFromDX9MediaSurfaceKHR",
    "clEnqueueAcquireDX9MediaSurfacesKHR",
    "clEnqueueReleaseDX9MediaSurfacesKHR",
    "clGetDeviceIDsFromDX9MediaAdapterKHR",
];
const INTEL_FNS: &[&str] = &[
    "clCreateFromDX9MediaSurfaceKHR",
    "clEnqueueAcquireDX9MediaSurfacesKHR",
    "clEnqueueReleaseDX9MediaSurfacesKHR",
    "clCreateFromD3D11Texture2DKHR",
    "clEnqueueAcquireD3D11ObjectsKHR",
    "clEnqueueReleaseD3D11ObjectsKHR",
    "clGetDeviceIDsFromDX9MediaAdapterKHR",
    "clGetDeviceIDsFromD3D11KHR",
];

impl MockOpencl {
    fn new() -> Self {
        let intel = MockPlatform {
            name: "Intel(R) OpenCL Graphics",
            vendor: "Intel(R) Corporation",
            version: "OpenCL 3.0",
            profile: "FULL_PROFILE",
            extensions: INTEL_EXT,
            devices: vec![MockDevice {
                name: "Intel(R) RaptorLake-S Mobile Graphics Controller",
                vendor: "Intel(R) Corporation",
                driver_version: "3.0",
                version: "OpenCL 3.0",
                profile: "FULL_PROFILE",
                extensions: INTEL_EXT,
                device_type: CL_DEVICE_TYPE_GPU,
                image2d_max_width: 16384,
                image2d_max_height: 16384,
            }],
            functions: INTEL_FNS,
        };
        let nvidia = MockPlatform {
            name: "NVIDIA CUDA",
            vendor: "NVIDIA Corporation",
            version: "OpenCL 3.0 CUDA",
            profile: "FULL_PROFILE",
            extensions: NVIDIA_EXT,
            devices: vec![MockDevice {
                name: "NVIDIA GeForce RTX 4050 Laptop GPU",
                vendor: "NVIDIA Corporation",
                driver_version: "3.0",
                version: "OpenCL 3.0 CUDA",
                profile: "FULL_PROFILE",
                extensions: NVIDIA_EXT,
                device_type: CL_DEVICE_TYPE_GPU,
                image2d_max_width: 32768,
                image2d_max_height: 32768,
            }],
            functions: DXVA2_FNS,
        };
        let mut s = Self {
            platforms: vec![intel, nvidia],
            next_handle: AtomicUsize::new(1),
            ..Default::default()
        };
        s.image_formats = vec![
            ClImageFormat { image_channel_order: CL_R, image_channel_data_type: CL_UNORM_INT8 },
            ClImageFormat { image_channel_order: CL_RG, image_channel_data_type: CL_UNORM_INT8 },
            ClImageFormat { image_channel_order: CL_RGBA, image_channel_data_type: CL_UNORM_INT8 },
            ClImageFormat { image_channel_order: CL_R, image_channel_data_type: CL_UNORM_INT16 },
            ClImageFormat { image_channel_order: CL_RG, image_channel_data_type: CL_UNORM_INT16 },
            ClImageFormat { image_channel_order: CL_RGBA, image_channel_data_type: CL_UNORM_INT16 },
            ClImageFormat { image_channel_order: CL_R, image_channel_data_type: CL_FLOAT },
            ClImageFormat { image_channel_order: CL_RG, image_channel_data_type: CL_FLOAT },
            ClImageFormat { image_channel_order: CL_RGBA, image_channel_data_type: CL_FLOAT },
            ClImageFormat { image_channel_order: CL_ARGB, image_channel_data_type: CL_UNORM_INT8 },
            ClImageFormat { image_channel_order: CL_BGRA, image_channel_data_type: CL_UNORM_INT8 },
            ClImageFormat { image_channel_order: CL_ABGR, image_channel_data_type: CL_UNORM_INT8 },
        ];
        s
    }

    fn handle(&self) -> usize {
        self.next_handle.fetch_add(1, Ordering::Relaxed)
    }

    fn log(&self, line: String) {
        self.log.lines.lock().expect("mock log").push(line);
    }

}

impl Opencl for MockOpencl {
    fn clGetPlatformIDs(&self, num_entries: u32, platforms: &mut [ClPlatformId], num_platforms: Option<&mut u32>) -> ClInt {
        let n = self.platforms.len() as u32;
        if let Some(r) = num_platforms {
            *r = n;
        }
        if num_entries == 0 || platforms.is_empty() {
            return CL_SUCCESS;
        }
        let n = n.min(platforms.len() as u32);
        for i in 0..n as usize {
            platforms[i] = 0x1000 + i;
        }
        CL_SUCCESS
    }

    fn clGetPlatformInfo(&self, platform: ClPlatformId, param_name: ClPlatformInfo, param_value_size: usize, param_value: Option<&mut [u8]>, param_value_size_ret: Option<&mut usize>) -> ClInt {
        let idx = platform as usize - 0x1000;
        let p = &self.platforms[idx];
        let s: String = match param_name {
            CL_PLATFORM_PROFILE => p.profile.to_string(),
            CL_PLATFORM_VERSION => p.version.to_string(),
            CL_PLATFORM_NAME => p.name.to_string(),
            CL_PLATFORM_VENDOR => p.vendor.to_string(),
            CL_PLATFORM_EXTENSIONS => p.extensions.to_string(),
            _ => return CL_INVALID_VALUE,
        };
        let bytes = s.as_bytes();
        let need = bytes.len() + 1;
        if let Some(r) = param_value_size_ret {
            *r = need;
        }
        if param_value_size == 0 || param_value.is_none() {
            return CL_SUCCESS;
        }
        let buf = param_value.unwrap();
        if buf.len() < need {
            return CL_INVALID_VALUE;
        }
        buf[..bytes.len()].copy_from_slice(bytes);
        buf[bytes.len()] = 0;
        CL_SUCCESS
    }

    fn clGetDeviceIDs(&self, platform: ClPlatformId, device_type: ClDeviceType, num_entries: u32, devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt {
        let _ = device_type;
        let idx = platform as usize - 0x1000;
        let p = &self.platforms[idx];
        let n = p.devices.len() as u32;
        if let Some(r) = num_devices {
            *r = n;
        }
        if num_entries == 0 || devices.is_empty() {
            return CL_SUCCESS;
        }
        let n = n.min(devices.len() as u32);
        for i in 0..n as usize {
            devices[i] = 0x2000 + idx * 0x10 + i;
        }
        CL_SUCCESS
    }

    fn clGetDeviceInfo(&self, device: ClDeviceId, param_name: ClDeviceInfo, param_value_size: usize, param_value: Option<&mut [u8]>, param_value_size_ret: Option<&mut usize>) -> ClInt {
        let idx = device as usize - 0x2000;
        let plat = idx / 0x10;
        let dev = idx % 0x10;
        let d = &self.platforms[plat].devices[dev];
        match param_name {
            CL_DEVICE_TYPE => {
                if let Some(r) = param_value_size_ret {
                    *r = 8;
                }
                if param_value_size >= 8 {
                    let buf = param_value.unwrap();
                    buf[..8].copy_from_slice(&d.device_type.to_ne_bytes());
                }
                CL_SUCCESS
            }
            CL_DEVICE_PLATFORM => {
                if let Some(r) = param_value_size_ret {
                    *r = 8;
                }
                if param_value_size >= 8 {
                    let buf = param_value.unwrap();
                    buf[..8].copy_from_slice(&(0x1000 + plat).to_ne_bytes());
                }
                CL_SUCCESS
            }
            CL_DEVICE_IMAGE2D_MAX_WIDTH | CL_DEVICE_IMAGE2D_MAX_HEIGHT => {
                let v = if param_name == CL_DEVICE_IMAGE2D_MAX_WIDTH {
                    d.image2d_max_width
                } else {
                    d.image2d_max_height
                };
                if let Some(r) = param_value_size_ret {
                    *r = 8;
                }
                if param_value_size >= 8 {
                    let buf = param_value.unwrap();
                    buf[..8].copy_from_slice(&v.to_ne_bytes());
                }
                CL_SUCCESS
            }
            CL_DEVICE_NAME | CL_DEVICE_VENDOR | CL_DRIVER_VERSION | CL_DEVICE_VERSION | CL_DEVICE_PROFILE | CL_DEVICE_EXTENSIONS => {
                let s: String = match param_name {
                    CL_DEVICE_NAME => d.name.to_string(),
                    CL_DEVICE_VENDOR => d.vendor.to_string(),
                    CL_DRIVER_VERSION => d.driver_version.to_string(),
                    CL_DEVICE_VERSION => d.version.to_string(),
                    CL_DEVICE_PROFILE => d.profile.to_string(),
                    _ => d.extensions.to_string(),
                };
                let bytes = s.as_bytes();
                let need = bytes.len() + 1;
                if let Some(r) = param_value_size_ret {
                    *r = need;
                }
                if param_value_size == 0 || param_value.is_none() {
                    return CL_SUCCESS;
                }
                let buf = param_value.unwrap();
                if buf.len() < need {
                    return CL_INVALID_VALUE;
                }
                buf[..bytes.len()].copy_from_slice(bytes);
                buf[bytes.len()] = 0;
                CL_SUCCESS
            }
            _ => CL_INVALID_VALUE,
        }
    }

    fn clCreateContext(&self, _properties: Option<&[ClContextProperties]>, _devices: Option<&[ClDeviceId]>, _notify: Option<ClErrorCallback>, _user_data: Option<&mut AVHWDeviceContext>, errcode_ret: Option<&mut ClInt>) -> ClContext {
        if self.fail_create_context {
            if let Some(r) = errcode_ret {
                *r = CL_INVALID_VALUE;
            }
            return 0;
        }
        if let Some(r) = errcode_ret {
            *r = CL_SUCCESS;
        }
        let h = self.handle();
        self.log(format!("clCreateContext -> {:#x}", h));
        h
    }

    fn clReleaseContext(&self, context: ClContext) -> ClInt {
        self.log(format!("clReleaseContext({:#x})", context));
        CL_SUCCESS
    }

    fn clCreateCommandQueue(&self, _context: ClContext, _device: ClDeviceId, _properties: ClCommandQueueProperties, errcode_ret: Option<&mut ClInt>) -> ClCommandQueue {
        if let Some(r) = errcode_ret {
            *r = CL_SUCCESS;
        }
        let h = self.handle();
        self.log(format!("clCreateCommandQueue -> {:#x}", h));
        h
    }

    fn clRetainCommandQueue(&self, command_queue: ClCommandQueue) -> ClInt {
        self.log(format!("clRetainCommandQueue({:#x})", command_queue));
        CL_SUCCESS
    }

    fn clReleaseCommandQueue(&self, command_queue: ClCommandQueue) -> ClInt {
        self.log(format!("clReleaseCommandQueue({:#x})", command_queue));
        CL_SUCCESS
    }

    fn clGetExtensionFunctionAddressForPlatform(&self, platform: ClPlatformId, ext_name: &str) -> Option<usize> {
        let idx = platform as usize - 0x1000;
        let p = &self.platforms[idx];
        if p.functions.contains(&ext_name) {
            Some(0x3000 + idx * 0x100)
        } else {
            None
        }
    }

    fn clGetContextInfo(&self, _context: ClContext, param_name: ClContextInfo, _param_value_size: usize, _param_value: Option<&mut [u8]>, param_value_size_ret: Option<&mut usize>) -> ClInt {
        if param_name != CL_CONTEXT_PROPERTIES {
            return CL_INVALID_VALUE;
        }
        if let Some(r) = param_value_size_ret {
            *r = 0;
        }
        CL_SUCCESS
    }

    fn clGetSupportedImageFormats(&self, _context: ClContext, _flags: ClMemFlags, _image_type: ClMemObjectType, num_entries: u32, image_formats: Option<&mut [ClImageFormat]>, num_image_formats: Option<&mut u32>) -> ClInt {
        let n = self.image_formats.len() as u32;
        if let Some(r) = num_image_formats {
            *r = n;
        }
        if num_entries == 0 || image_formats.is_none() {
            return CL_SUCCESS;
        }
        let buf = image_formats.unwrap();
        let n = n.min(buf.len() as u32);
        buf[..n as usize].copy_from_slice(&self.image_formats[..n as usize]);
        CL_SUCCESS
    }

    fn clCreateImage(&self, _context: ClContext, _flags: ClMemFlags, image_format: &ClImageFormat, image_desc: &ClImageDesc, _host_ptr: Option<usize>, errcode_ret: Option<&mut ClInt>) -> ClMem {
        if let Some(r) = errcode_ret {
            *r = CL_SUCCESS;
        }
        let h = self.handle();
        self.log(format!(
            "clCreateImage({:#x} {:#x} {}x{} pitch={}) -> {:#x}",
            image_format.image_channel_order,
            image_format.image_channel_data_type,
            image_desc.image_width,
            image_desc.image_height,
            image_desc.image_row_pitch,
            h
        ));
        h
    }

    fn clReleaseMemObject(&self, memobj: ClMem) -> ClInt {
        self.log(format!("clReleaseMemObject({:#x})", memobj));
        CL_SUCCESS
    }

    fn clCreateSubBuffer(&self, _buffer: ClMem, _flags: ClMemFlags, _buffer_create_type: ClBufferSizeCreateType, _buffer_create_info: &ClBufferRegion, errcode_ret: Option<&mut ClInt>) -> ClMem {
        if let Some(r) = errcode_ret {
            *r = CL_SUCCESS;
        }
        let h = self.handle();
        self.log(format!("clCreateSubBuffer -> {:#x}", h));
        h
    }

    fn clEnqueueReadImage(&self, _command_queue: ClCommandQueue, image: ClMem, _blocking_read: ClBool, _origin: &[usize; 3], region: &[usize; 3], _row_pitch: usize, _slice_pitch: usize, _ptr: usize, _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
        let h = self.handle();
        self.log(format!("clEnqueueReadImage({:#x} region={}x{}) -> event {:#x}", image, region[0], region[1], h));
        if let Some(e) = event {
            *e = h;
        }
        CL_SUCCESS
    }

    fn clEnqueueWriteImage(&self, _command_queue: ClCommandQueue, image: ClMem, _blocking_write: ClBool, _origin: &[usize; 3], region: &[usize; 3], _row_pitch: usize, _slice_pitch: usize, _ptr: usize, _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
        let h = self.handle();
        self.log(format!("clEnqueueWriteImage({:#x} region={}x{}) -> event {:#x}", image, region[0], region[1], h));
        if let Some(e) = event {
            *e = h;
        }
        CL_SUCCESS
    }

    fn clEnqueueMapImage(&self, _command_queue: ClCommandQueue, image: ClMem, _blocking_map: ClBool, _map_flags: ClMapFlags, _origin: &[usize; 3], region: &[usize; 3], image_row_pitch: &mut usize, _image_slice_pitch: &mut usize, _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>, errcode_ret: &mut ClInt) -> Option<usize> {
        let h = self.handle();
        let addr = {
            let mut addrs = self.map_addresses.lock().expect("mock map addresses");
            if addrs.is_empty() {
                0x5000 + h
            } else {
                addrs.remove(0)
            }
        };
        *image_row_pitch = region[0] * 4;
        if let Some(e) = event {
            *e = h;
        }
        *errcode_ret = CL_SUCCESS;
        self.log(format!("clEnqueueMapImage({:#x} region={}x{}) -> {:#x}", image, region[0], region[1], addr));
        Some(addr)
    }

    fn clEnqueueUnmapMemObject(&self, _command_queue: ClCommandQueue, memobj: ClMem, mapped_ptr: usize, _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
        let h = self.handle();
        self.log(format!("clEnqueueUnmapMemObject({:#x} ptr={:#x}) -> event {:#x}", memobj, mapped_ptr, h));
        if let Some(e) = event {
            *e = h;
        }
        CL_SUCCESS
    }

    fn clWaitForEvents(&self, num_events: u32, event_list: &[ClEvent]) -> ClInt {
        self.log(format!("clWaitForEvents({}) {:?}", num_events, &event_list[..num_events as usize]));
        CL_SUCCESS
    }

    fn clReleaseEvent(&self, event: ClEvent) -> ClInt {
        self.log(format!("clReleaseEvent({:#x})", event));
        CL_SUCCESS
    }

    fn clCreateImageFromFdINTEL(&self, _handle: usize, _context: ClContext, _image_info: &ClImportImageInfoIntel, errcode_ret: &mut ClInt) -> ClMem {
        *errcode_ret = CL_SUCCESS;
        let h = self.handle();
        self.log(format!("clCreateImageFromFdINTEL -> {:#x}", h));
        h
    }

    fn clCreateFromVA_APIMediaSurfaceINTEL(&self, _handle: usize, _context: ClContext, _flags: ClMemFlags, _surface: VASurfaceID, _plane: u32, errcode_ret: &mut ClInt) -> ClMem {
        *errcode_ret = CL_SUCCESS;
        let h = self.handle();
        self.log(format!("clCreateFromVA_APIMediaSurfaceINTEL -> {:#x}", h));
        h
    }

    fn clEnqueueAcquireVA_APIMediaSurfacesINTEL(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
        let h = self.handle();
        if let Some(e) = event {
            *e = h;
        }
        CL_SUCCESS
    }

    fn clEnqueueReleaseVA_APIMediaSurfacesINTEL(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
        let h = self.handle();
        if let Some(e) = event {
            *e = h;
        }
        CL_SUCCESS
    }

    fn clCreateFromDX9MediaSurfaceKHR(&self, _handle: usize, _context: ClContext, _flags: ClMemFlags, _adapter_type: ClDx9MediaAdapterTypeKhr, _surface_info: &ClDx9SurfaceInfoKhr, _plane: u32, errcode_ret: &mut ClInt) -> ClMem {
        *errcode_ret = CL_SUCCESS;
        let h = self.handle();
        self.log(format!("clCreateFromDX9MediaSurfaceKHR -> {:#x}", h));
        h
    }

    fn clEnqueueAcquireDX9MediaSurfacesKHR(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
        let h = self.handle();
        if let Some(e) = event {
            *e = h;
        }
        CL_SUCCESS
    }

    fn clEnqueueReleaseDX9MediaSurfacesKHR(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
        let h = self.handle();
        if let Some(e) = event {
            *e = h;
        }
        CL_SUCCESS
    }

    fn clCreateFromD3D11Texture2DKHR(&self, _handle: usize, _context: ClContext, _flags: ClMemFlags, _resource: usize, _subresource: u32, errcode_ret: &mut ClInt) -> ClMem {
        *errcode_ret = CL_SUCCESS;
        let h = self.handle();
        self.log(format!("clCreateFromD3D11Texture2DKHR -> {:#x}", h));
        h
    }

    fn clEnqueueAcquireD3D11ObjectsKHR(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
        let h = self.handle();
        if let Some(e) = event {
            *e = h;
        }
        CL_SUCCESS
    }

    fn clEnqueueReleaseD3D11ObjectsKHR(&self, _handle: usize, _command_queue: ClCommandQueue, _num_objects: u32, _mem_objects: &[ClMem], _num_events_in_wait_list: u32, _event_wait_list: Option<&[ClEvent]>, event: Option<&mut ClEvent>) -> ClInt {
        let h = self.handle();
        if let Some(e) = event {
            *e = h;
        }
        CL_SUCCESS
    }

    fn clGetDeviceIDsFromVA_APIMediaAdapterINTEL(&self, _handle: usize, _platform: ClPlatformId, _media_adapter_type: ClVaApiDeviceSourceIntel, _media_adapter: usize, _media_adapter_set: ClVaApiDeviceSetIntel, _num_entries: u32, _devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt {
        if let Some(r) = num_devices {
            *r = 0;
        }
        CL_DEVICE_NOT_FOUND
    }

    fn clGetDeviceIDsFromDX9MediaAdapterKHR(&self, _handle: usize, platform: ClPlatformId, _num_media_adapters: u32, _media_adapter_type: &mut ClDx9MediaAdapterTypeKhr, _media_adapters: Option<&mut [usize]>, _media_adapter_set: ClDx9MediaAdapterSetKhr, num_entries: u32, devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt {
        if platform != 0x1000 {
            if let Some(r) = num_devices {
                *r = 0;
            }
            return CL_DEVICE_NOT_FOUND;
        }
        if let Some(r) = num_devices {
            *r = 1;
        }
        if num_entries == 0 || devices.is_empty() {
            return CL_SUCCESS;
        }
        devices[0] = 0x2000;
        CL_SUCCESS
    }

    fn clGetDeviceIDsFromD3D11KHR(&self, _handle: usize, platform: ClPlatformId, _d3d_device_source: ClD3d11DeviceSourceKhr, _d3d_object: usize, _d3d_device_set: ClD3d11DeviceSetKhr, num_entries: u32, devices: &mut [ClDeviceId], num_devices: Option<&mut u32>) -> ClInt {
        if platform != 0x1000 {
            if let Some(r) = num_devices {
                *r = 0;
            }
            return CL_DEVICE_NOT_FOUND;
        }
        if let Some(r) = num_devices {
            *r = 1;
        }
        if num_entries == 0 || devices.is_empty() {
            return CL_SUCCESS;
        }
        devices[0] = 0x2000;
        CL_SUCCESS
    }

    fn clImportMemoryARM(&self, _context: ClContext, _flags: ClMemFlags, _properties: &[ClImportPropertiesArm], _fd: i32, _size: usize, errcode_ret: &mut ClInt) -> ClMem {
        *errcode_ret = CL_SUCCESS;
        let h = self.handle();
        self.log(format!("clImportMemoryARM -> {:#x}", h));
        h
    }

    fn clCreateImageFromIOSurfaceWithPropertiesAPPLE(&self, _context: ClContext, _flags: ClMemFlags, _image_format: &ClImageFormat, _image_desc: &ClImageDesc, _properties: &[ClIosurfacePropertiesApple], errcode_ret: &mut ClInt) -> ClMem {
        *errcode_ret = CL_SUCCESS;
        let h = self.handle();
        self.log(format!("clCreateImageFromIOSurfaceWithPropertiesAPPLE -> {:#x}", h));
        h
    }

    fn va_display_is_valid(&self, _display: VADisplay) -> bool {
        true
    }

    fn cv_pixel_buffer_get_iosurface(&self, _pixbuf: CVPixelBufferRef) -> Option<IOSurfaceRef> {
        Some(0x6000)
    }

    fn ff_qsv_get_surface_base_handle(&self, _surf: usize, _base_dev_typ: i32, base_handle: &mut usize) -> i32 {
        *base_handle = 0x1234;
        0
    }

    fn d3d9_open_device_handle(&self, _devmgr: usize, device_handle: &mut usize) -> i32 {
        *device_handle = 0x7000;
        0
    }

    fn d3d9_lock_device(&self, _devmgr: usize, _device_handle: usize, device: &mut usize, locked: &mut bool) -> i32 {
        *device = 0x7001;
        *locked = false;
        0
    }

    fn d3d9_unlock_device(&self, _devmgr: usize, _device_handle: usize, _locked: bool) -> i32 {
        0
    }

    fn d3d9_close_device_handle(&self, _devmgr: usize, _device_handle: usize) -> i32 {
        0
    }
}

fn mock_arc() -> Arc<dyn Opencl> {
    Arc::new(MockOpencl::new())
}

// ---------------------------------------------------------------------------
// ffmpeg CLI differential (live) + embedded fixture
// ---------------------------------------------------------------------------

/// One captured ffmpeg case: device string, exit code, [OpenCL] log lines.
fn ffmpeg_fixture() -> Vec<(String, i32, Vec<String>)> {
    let mut out = Vec::new();
    let mut cur: Option<(String, i32, Vec<String>)> = None;
    for line in FFMPEG_DEVICE.lines().filter(|l| !l.is_empty()) {
        if let Some(rest) = line.strip_prefix("CASE ") {
            if let Some(c) = cur.take() {
                out.push(c);
            }
            let mut it = rest.split(' ');
            let dev = String::from_utf8_lossy(&hex_decode(it.next().unwrap())).into_owned();
            let code = i32::from_le_bytes(u32::from_str_radix(it.next().unwrap(), 16).unwrap().to_le_bytes());
            cur = Some((dev, code, Vec::new()));
        } else if let Some(rest) = line.strip_prefix("LOG ") {
            let msg = String::from_utf8_lossy(&hex_decode(rest)).into_owned();
            cur.as_mut().expect("LOG after CASE").2.push(msg);
        } else {
            panic!("bad fixture line {line:?}");
        }
    }
    if let Some(c) = cur {
        out.push(c);
    }
    out
}

/// Messages the kitchen-sink port emits from `HAVE_OPENCL_DRM_BEIGNET` /
/// `HAVE_OPENCL_DRM_ARM` that the oracle's Windows configure
/// (`--enable-dxva2 --enable-d3d11va --enable-vaapi`, no Beignet/DRM-ARM)
/// does not compile in.  The port lifts the `#if HAVE_OPENCL_*` guards (see
/// the module docs); the test filters exactly these and asserts the removed
/// set is the known one.
fn kitchen_sink_only_message(msg: &str) -> bool {
    msg.contains("Beignet DRM to OpenCL")
        || msg.contains("DRM to OpenCL mapping on ARM")
        || msg.contains("cl_arm_import_memory")
        || msg.contains("cl_khr_image2d_from_buffer")
}

/// Run the port's `opencl_device_create` for `dev` against the mock and
/// return (return code, log lines).
fn port_device_create(dev: &str) -> (i32, Vec<String>) {
    let cl = mock_arc();
    let mut d = AVHWDeviceContext::new_opencl(cl);
    let logs = capture_logs(|| {
        let r = opencl_device_create(&mut d, Some(dev), None, 0);
        let r = if r == 0 { opencl_device_init(&mut d) } else { r };
        // stash the result in a thread-local-ish way: use a Cell
        RESULT.with(|c| c.set(r));
    });
    let logs: Vec<String> = logs
        .into_iter()
        .map(|m| m.strip_suffix('\n').unwrap_or(&m).to_string())
        .collect();
    (RESULT.with(|c| c.get()), logs)
}

thread_local! {
    static RESULT: Cell<i32> = const { Cell::new(0) };
}

#[test]
fn device_create_matches_embedded_ffmpeg() {
    for (dev, code, lines) in ffmpeg_fixture() {
        let (got_code, got_logs) = port_device_create(&dev);
        assert_eq!(got_code, code, "exit code for {dev:?}");
        let filtered: Vec<String> = got_logs
            .iter()
            .filter(|m| !kitchen_sink_only_message(m))
            .cloned()
            .collect();
        assert_eq!(filtered, lines, "[OpenCL] log sequence for {dev:?}");
    }
}

#[test]
fn device_create_matches_ffmpeg_cli() {
    let Some(ffmpeg) = oracle_tool("ffmpeg") else {
        eprintln!("no system ffmpeg 9.1 oracle on PATH; skipping live CLI observable");
        return;
    };
    // Probe whether the host has an OpenCL ICD at all.
    let probe = std::process::Command::new(&ffmpeg)
        .args(["-v", "debug", "-init_hw_device", "opencl=oracle:0", "-f", "lavfi", "-i", "nullsrc", "-t", "0", "-f", "null", "-"])
        .output()
        .expect("spawn oracle ffmpeg");
    let probe_err = String::from_utf8_lossy(&probe.stderr);
    if probe_err.contains("Failed to get number of OpenCL platforms") {
        eprintln!("no OpenCL ICD on this host; skipping live CLI observable");
        return;
    }
    for (dev, code, lines) in ffmpeg_fixture() {
        let out = std::process::Command::new(&ffmpeg)
            .args(["-v", "debug", "-init_hw_device", &format!("opencl=oracle:{dev}"), "-f", "lavfi", "-i", "nullsrc", "-t", "0", "-f", "null", "-"])
            .output()
            .expect("spawn oracle ffmpeg");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let mut ffmpeg_lines = Vec::new();
        for line in stderr.lines() {
            if let Some(rest) = line.strip_prefix("[OpenCL @ ") {
                if let Some(msg) = rest.split_once("] ") {
                    ffmpeg_lines.push(msg.1.to_string());
                }
            }
        }
        // ffmpeg exits with the (negated) AVERROR; Rust's status.code()
        // already sign-extends the Windows 32-bit exit code.
        let ffmpeg_code = out.status.code().unwrap_or(0);
        let (got_code, got_logs) = port_device_create(&dev);
        assert_eq!(got_code, ffmpeg_code, "exit code for {dev:?} (ffmpeg {code})");
        let filtered: Vec<String> = got_logs
            .iter()
            .filter(|m| !kitchen_sink_only_message(m))
            .cloned()
            .collect();
        assert_eq!(filtered, ffmpeg_lines, "[OpenCL] log sequence for {dev:?}");
        assert_eq!(ffmpeg_lines, lines, "live vs embedded fixture for {dev:?}");
    }
}

// ---------------------------------------------------------------------------
// Mock-driver flow tests
// ---------------------------------------------------------------------------

fn make_device(cl: Arc<dyn Opencl>, dev: &str) -> AVHWDeviceContext {
    let mut d = AVHWDeviceContext::new_opencl(cl);
    assert_eq!(opencl_device_create(&mut d, Some(dev), None, 0), 0, "device {dev}");
    assert_eq!(opencl_device_init(&mut d), 0, "init {dev}");
    d
}

fn make_frames(d: AVHWDeviceContext, fmt: i32, w: i32, h: i32) -> AVHWFramesContext {
    let mut fc = AVHWFramesContext::new(d);
    fc.sw_format = fmt;
    fc.width = w;
    fc.height = h;
    assert_eq!(opencl_frames_init(&mut fc), 0);
    // C: av_hwframe_ctx_init() wires pool_internal into pool after frames_init().
    // (AVBufferPool is not Clone; the pool is moved, which is the same
    // ownership the C av_buffer_pool_init2 reference count models.)
    fc.pool = fc.pool_internal.take();
    fc
}

#[test]
fn device_init_extension_flags() {
    let cl = mock_arc();
    let d = make_device(cl, "0.0");
    let ctx = d.opencl_ctx().unwrap();
    assert_eq!(ctx.platform_id, 0x1000);
    assert_ne!(ctx.command_queue, 0);
    assert_eq!(ctx.dxva2_mapping_usable, 1);
    assert_eq!(ctx.d3d11_mapping_usable, 1);
    assert_eq!(ctx.qsv_mapping_usable, 0);
    assert_eq!(ctx.beignet_drm_mapping_usable, 0);
    assert_eq!(ctx.drm_arm_mapping_usable, 0);
    assert_eq!(ctx.dx9_media_adapter_type, CL_ADAPTER_D3D9EX_KHR);
    assert!(ctx.clCreateFromDX9MediaSurfaceKHR.is_some());
    assert!(ctx.clCreateFromD3D11Texture2DKHR.is_some());
    assert!(ctx.clCreateFromVA_APIMediaSurfaceINTEL.is_none());

    let d = make_device(mock_arc(), "1.0");
    let ctx = d.opencl_ctx().unwrap();
    assert_eq!(ctx.dxva2_mapping_usable, 1);
    assert_eq!(ctx.d3d11_mapping_usable, 0);
    assert!(ctx.clCreateFromD3D11Texture2DKHR.is_none());
}

#[test]
fn frames_constraints_and_pool() {
    let cl = mock_arc();
    let d = make_device(cl, "0.0");
    let mut fc = AVHWFramesContext::new(d);
    fc.sw_format = AV_PIX_FMT_YUV420P;
    fc.width = 64;
    fc.height = 48;

    let mut constraints = AVHWFramesConstraints {
        max_width: i32::MAX,
        max_height: i32::MAX,
        ..Default::default()
    };
    assert_eq!(opencl_frames_get_constraints(&fc.device_ctx, &mut constraints), 0);
    assert_eq!(constraints.max_width, 16384);
    assert_eq!(constraints.max_height, 16384);
    assert_eq!(constraints.valid_hw_formats, Some(vec![AV_PIX_FMT_OPENCL, AV_PIX_FMT_NONE]));
    let sw = constraints.valid_sw_formats.unwrap();
    assert!(sw.contains(&AV_PIX_FMT_YUV420P));
    assert!(sw.contains(&AV_PIX_FMT_NV12));
    assert!(!sw.contains(&AV_PIX_FMT_RGB24));
    assert_eq!(sw.last(), Some(&AV_PIX_FMT_NONE));

    assert_eq!(opencl_frames_init(&mut fc), 0);
    fc.pool = fc.pool_internal.take();

    let mut frame = AVFrame::new();
    assert_eq!(opencl_get_buffer(&mut fc, &mut frame), 0);
    assert_eq!(frame.format, AV_PIX_FMT_OPENCL);
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);
    assert_ne!(frame.data_offset[0], 0);
    assert_ne!(frame.data_offset[1], 0);
    assert_ne!(frame.data_offset[2], 0);
    assert!(frame.buf[0].is_some());
    assert!(frame.opaque.0.is_some());

    let mut formats = None;
    assert_eq!(opencl_transfer_get_formats(&mut fc, AV_HWFRAME_TRANSFER_DIRECTION_FROM, &mut formats), 0);
    assert_eq!(formats, Some(vec![AV_PIX_FMT_YUV420P, AV_PIX_FMT_NONE]));

    opencl_frames_uninit(&mut fc);
}

#[test]
fn transfer_and_map() {
    let cl = mock_arc();
    let d = make_device(cl, "0.0");
    let mut fc = make_frames(d, AV_PIX_FMT_YUV420P, 64, 48);

    let mut hwframe = AVFrame::new();
    assert_eq!(opencl_get_buffer(&mut fc, &mut hwframe), 0);

    let mut swframe = AVFrame::new();
    swframe.format = AV_PIX_FMT_YUV420P;
    swframe.width = 64;
    swframe.height = 48;
    swframe.data_offset = [0x100, 0x200, 0x300, 0, 0, 0, 0, 0];
    swframe.linesize = [64, 32, 32, 0, 0, 0, 0, 0];

    assert_eq!(opencl_transfer_data_to(&mut fc, &mut hwframe, &swframe), 0);
    assert_eq!(opencl_transfer_data_from(&mut fc, &mut swframe, &hwframe), 0);
    let mut bad = AVFrame::new();
    bad.format = AV_PIX_FMT_NV12;
    assert_eq!(opencl_transfer_data_from(&mut fc, &mut bad, &hwframe), averror(22));

    let mut dst = AVFrame::new();
    dst.format = AV_PIX_FMT_YUV420P;
    assert_eq!(opencl_map_frame(&mut fc, &mut dst, &hwframe, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE), 0);
    assert_ne!(dst.data_offset[0], 0);
    assert_eq!(dst.linesize[0], 64 * 4);
    assert_eq!(dst.width, 64);
    assert_eq!(dst.height, 48);
    let hwmap = hwmap_descriptor(&dst).expect("map descriptor");
    assert_eq!(hwmap.source.data_offset[0], hwframe.data_offset[0]);
    let unmap = hwmap.unmap.unwrap();
    unmap(&mut fc, hwmap);

    let mut dst2 = AVFrame::new();
    dst2.format = AV_PIX_FMT_YUV420P;
    assert_eq!(opencl_map_from(&mut fc, &mut dst2, &hwframe, AV_HWFRAME_MAP_READ), 0);
    let mut dst3 = AVFrame::new();
    dst3.format = AV_PIX_FMT_NV12;
    assert_eq!(opencl_map_from(&mut fc, &mut dst3, &hwframe, AV_HWFRAME_MAP_READ), averror(38));

    // map_to dispatch: dst must be AV_PIX_FMT_OPENCL (av_assert0); an
    // unhandled src format falls through to ENOSYS.
    let mut src = AVFrame::new();
    src.format = AV_PIX_FMT_NV12;
    let mut dst4 = AVFrame::new();
    dst4.format = AV_PIX_FMT_OPENCL;
    assert_eq!(opencl_map_to(&mut fc, &mut dst4, &src, AV_HWFRAME_MAP_READ), averror(38));

    opencl_frames_uninit(&mut fc);
}

#[test]
fn interop_map_drm_beignet() {
    let cl = mock_arc();
    let d = make_device(cl, "0.0");
    // beignet mapping is not usable on this mock (no clCreateImageFromFdINTEL)
    let mut fc = make_frames(d, AV_PIX_FMT_YUV420P, 64, 48);
    fc.device_ctx.opencl_ctx_mut().unwrap().beignet_drm_mapping_usable = 1;
    fc.device_ctx.opencl_ctx_mut().unwrap().clCreateImageFromFdINTEL = Some(0x3100);

    let drm = AVDRMFrameDescriptor {
        nb_objects: 1,
        objects: vec![AVDRMObjectDescriptor { fd: 7, size: 8192, format_modifier: 0, obj_ptr: 0 }],
        nb_layers: 1,
        layers: vec![AVDRMLayerDescriptor {
            nb_planes: 3,
            planes: vec![
                AVDRMPlaneDescriptor { object_index: 0, offset: 0, pitch: 64 },
                AVDRMPlaneDescriptor { object_index: 0, offset: 4096, pitch: 32 },
                AVDRMPlaneDescriptor { object_index: 0, offset: 4096, pitch: 32 },
            ],
        }],
    };
    let mut src = AVFrame::new();
    src.format = AV_PIX_FMT_DRM_PRIME;
    src.width = 64;
    src.height = 48;
    src.opaque.0 = Some(Arc::new(InteropSourceFrame { hw_frames_ctx: AVHWFramesContext::new(AVHWDeviceContext::new_opencl(mock_arc())), drm_desc: Some(drm) }));

    let mut dst = AVFrame::new();
    dst.format = AV_PIX_FMT_YUV420P;
    let err = opencl_map_from_drm_beignet(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ);
    assert_eq!(err, 0);
    assert_eq!(dst.width, 64);
    assert_eq!(dst.height, 48);
    assert_ne!(dst.data_offset[0], 0);
    let hwmap = hwmap_descriptor(&dst).expect("map descriptor");
    let unmap = hwmap.unmap.unwrap();
    unmap(&mut fc, hwmap);
}

#[test]
fn interop_derive_dxva2_and_d3d11() {
    let cl = mock_arc();
    // DXVA2 derive: source device with a devmgr
    let mut dst = AVHWDeviceContext::new_opencl(cl.clone());
    let mut src = AVHWDeviceContext::new_with_type(AV_HWDEVICE_TYPE_DXVA2, cl.clone());
    src.derive_source = DeriveSourceDeviceContext::Dxva2 { devmgr: 0x7000 };
    assert_eq!(opencl_device_derive(&mut dst, &src, None, 0), 0);
    assert_eq!(dst.opencl_ctx().unwrap().p.device_id, 0x2000);

    // D3D11VA derive
    let mut dst = AVHWDeviceContext::new_opencl(cl.clone());
    let mut src = AVHWDeviceContext::new_with_type(AV_HWDEVICE_TYPE_D3D11VA, cl.clone());
    src.derive_source = DeriveSourceDeviceContext::D3d11va { device: 0x7001 };
    assert_eq!(opencl_device_derive(&mut dst, &src, None, 0), 0);

    // default: ENOSYS
    let mut dst = AVHWDeviceContext::new_opencl(cl.clone());
    let src = AVHWDeviceContext::new_with_type(AV_HWDEVICE_TYPE_CUDA, cl);
    assert_eq!(opencl_device_derive(&mut dst, &src, None, 0), averror(38));
}

#[test]
fn frames_derive_to_dispatch() {
    let cl = mock_arc();
    let mut dst = make_frames(make_device(cl.clone(), "0.0"), AV_PIX_FMT_YUV420P, 64, 48);
    let mut src = make_frames(make_device(cl, "0.0"), AV_PIX_FMT_YUV420P, 64, 48);
    // CUDA source -> ENOSYS
    src.device_ctx.device_ctx_type = AV_HWDEVICE_TYPE_CUDA;
    assert_eq!(opencl_frames_derive_to(&mut dst, &mut src, AV_HWFRAME_MAP_READ), averror(38));
    // DXVA2 source without dxva2_mapping_usable -> ENOSYS
    let mut src = make_frames(make_device(mock_arc(), "1.0"), AV_PIX_FMT_YUV420P, 64, 48);
    src.device_ctx.device_ctx_type = AV_HWDEVICE_TYPE_DXVA2;
    dst.device_ctx.opencl_ctx_mut().unwrap().dxva2_mapping_usable = 0;
    assert_eq!(opencl_frames_derive_to(&mut dst, &mut src, AV_HWFRAME_MAP_READ), averror(38));
    // DXVA2 source with dxva2_mapping_usable but non-NV12 sw_format -> EINVAL
    let mut src = make_frames(make_device(mock_arc(), "1.0"), AV_PIX_FMT_YUV420P, 64, 48);
    src.device_ctx.device_ctx_type = AV_HWDEVICE_TYPE_DXVA2;
    dst.device_ctx.opencl_ctx_mut().unwrap().dxva2_mapping_usable = 1;
    assert_eq!(opencl_frames_derive_to(&mut dst, &mut src, AV_HWFRAME_MAP_READ), averror(22));
    // D3D11VA source without d3d11_mapping_usable -> ENOSYS
    let mut src = make_frames(make_device(mock_arc(), "0.0"), AV_PIX_FMT_YUV420P, 64, 48);
    src.device_ctx.device_ctx_type = AV_HWDEVICE_TYPE_D3D11VA;
    dst.device_ctx.opencl_ctx_mut().unwrap().d3d11_mapping_usable = 0;
    assert_eq!(opencl_frames_derive_to(&mut dst, &mut src, AV_HWFRAME_MAP_READ), averror(38));
}

#[test]
fn vtable_shape() {
    assert_eq!(FF_HWCONTEXT_TYPE_OPENCL.type_, AV_HWDEVICE_TYPE_OPENCL);
    assert_eq!(FF_HWCONTEXT_TYPE_OPENCL.name, "OpenCL");
    assert_eq!(FF_HWCONTEXT_TYPE_OPENCL.pix_fmts, &[AV_PIX_FMT_OPENCL, AV_PIX_FMT_NONE]);
    assert_eq!(FF_HWCONTEXT_TYPE_OPENCL.device_hwctx_size, std::mem::size_of::<OpenCLDeviceContext>());
    assert_eq!(FF_HWCONTEXT_TYPE_OPENCL.frames_hwctx_size, std::mem::size_of::<OpenCLFramesContext>());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.device_create.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.device_derive.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.device_init.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.device_uninit.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.frames_get_constraints.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.frames_init.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.frames_uninit.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.frames_get_buffer.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.transfer_get_formats.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.transfer_data_to.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.transfer_data_from.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.map_to.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.map_from.is_some());
    assert!(FF_HWCONTEXT_TYPE_OPENCL.frames_derive_to.is_some());
}

#[test]
fn device_free_releases_context() {
    let cl = mock_arc();
    let mut d = make_device(cl, "0.0");
    let free = d.free.expect("hwdev->free set by opencl_device_create_internal");
    free(&mut d);
}

#[test]
fn create_context_failure() {
    let cl = Arc::new(MockOpencl { fail_create_context: true, ..MockOpencl::new() });
    let mut d = AVHWDeviceContext::new_opencl(cl);
    assert_eq!(opencl_device_create(&mut d, Some("0.0"), None, 0), averror(19));
}

#[test]
fn av_hwframe_map_standins() {
    // ff_hwframe_map_create stores the descriptor in dst.opaque; the unmap
    // callback is reachable through it.
    let cl = mock_arc();
    let mut fc = make_frames(make_device(cl, "0.0"), AV_PIX_FMT_YUV420P, 64, 48);
    let mut hwframe = AVFrame::new();
    assert_eq!(opencl_get_buffer(&mut fc, &mut hwframe), 0);
    let mut dst = AVFrame::new();
    dst.format = AV_PIX_FMT_YUV420P;
    let mut map = OpenCLMapping::default();
    map.address[0] = 0x5000;
    let r = ff_hwframe_map_create(&mut fc, &mut dst, &hwframe, |_fc, _hwmap| {}, Some(Box::new(map)));
    assert_eq!(r, Ok(()));
    let hwmap = hwmap_descriptor(&dst).expect("descriptor");
    assert_eq!(hwmap.source.data_offset[0], hwframe.data_offset[0]);
    assert!(hwmap.unmap.is_some());
    let mut hwmap2 = HWMapDescriptor {
        source: av_frame_alloc(),
        hw_frames_ctx: None,
        unmap: None,
        priv_: None,
    };
    let mut src = AVFrame::new();
    src.format = AV_PIX_FMT_YUV420P;
    assert_eq!(ff_hwframe_map_replace(&mut dst, &src, &mut hwmap2), 0);
    assert_eq!(hwmap2.source.format, AV_PIX_FMT_YUV420P);
    opencl_frames_uninit(&mut fc);
}

#[test]
fn frame_opaque_interop_source() {
    // InteropSourceFrame is the port's home for C's src->hw_frames_ctx->data
    // and src->data[0] (DRM descriptor).
    let mut src = AVFrame::new();
    let fc = AVHWFramesContext::new(AVHWDeviceContext::new_opencl(mock_arc()));
    src.opaque.0 = Some(Arc::new(InteropSourceFrame {
        hw_frames_ctx: fc,
        drm_desc: None,
    }));
    let any = src.opaque.0.as_ref().unwrap();
    assert!(any.downcast_ref::<InteropSourceFrame>().is_some());
}

#[test]
fn pixdesc_crate_known_bugs() {
    // The crate's pixdesc_data.rs DESCS table differs from upstream
    // release/9.1 pixdesc.c for exactly these 30 ids (a pre-existing bug in
    // that module, not in hwcontext_opencl).  Two patterns:
    //  * BE 16-bit 5-6-5 / 5-5-5 / 4-4-4 formats: the negative-offset
    //    component is missing and the remaining comps are shifted (and the
    //    last comp zeroed).
    //  * *GRAY/GBR*A / float formats: AV_PIX_FMT_FLAG_ALPHA is missing from
    //    the flags word.
    // This test pins the skip list so it cannot silently rot: if
    // pixdesc_data.rs is fixed, this test fails and the skip list must be
    // emptied.
    let mut lines = PIXDESC.lines().filter(|l| !l.is_empty());
    let mut buggy = Vec::new();
    let mut records = 0usize;
    while let Some(line) = lines.next() {
        let b = hex_decode(line);
        let pixfmt = u32_at(&b, 0) as i32;
        let nb_components = u32_at(&b, 8);
        let flags = u64::from(u32_at(&b, 20)) | (u64::from(u32_at(&b, 24)) << 32);
        let name_line = lines.next().expect("name line");
        let name_bytes = hex_decode(name_line);
        let nul = name_bytes.iter().position(|&x| x == 0).expect("NUL");
        let name = String::from_utf8_lossy(&name_bytes[..nul]).into_owned();
        let d = av_pix_fmt_desc_get(pixfmt).expect("descriptor");
        let mut differs = false;
        if d.flags != flags {
            differs = true;
        }
        for c in 0..4 {
            let off = 28 + c * 20;
            let fplane = u32_at(&b, off) as i32;
            let fstep = u32_at(&b, off + 4) as i32;
            let foffset = u32_at(&b, off + 8) as i32;
            let fshift = u32_at(&b, off + 12) as i32;
            let fdepth = u32_at(&b, off + 16) as i32;
            if d.comp[c].plane != fplane
                || d.comp[c].step != fstep
                || d.comp[c].offset != foffset
                || d.comp[c].shift != fshift
                || d.comp[c].depth != fdepth
            {
                differs = true;
            }
        }
        let _ = (nb_components, &name);
        if differs {
            buggy.push(pixfmt);
        }
        records += 1;
    }
    assert_eq!(records, AV_PIX_FMT_NB as usize);
    let mut buggy_sorted = buggy;
    buggy_sorted.sort_unstable();
    let mut expected = PIXDESC_CRATE_BUGS;
    expected.sort_unstable();
    assert_eq!(
        buggy_sorted, expected,
        "crate pixdesc_data.rs bugs must match the documented list"
    );
}

#[test]
fn kitchen_sink_messages_are_exactly_the_configure_difference() {
    // The port compiles every HAVE_OPENCL_* path (kitchen sink); the oracle
    // ffmpeg is a Windows configure.  This pins the exact set of init
    // messages that differ so the filter in the CLI differential tests
    // cannot hide a real regression.
    let (code, logs) = port_device_create("0.0");
    assert_eq!(code, 0);
    let extra: Vec<&String> = logs.iter().filter(|m| kitchen_sink_only_message(m)).collect();
    let expected = [
        "Beignet DRM to OpenCL image mapping function not found (clCreateImageFromFdINTEL).",
        "Beignet DRM to OpenCL mapping not usable.",
        "The cl_arm_import_memory extension is required for DRM to OpenCL mapping on ARM.",
        "The cl_khr_image2d_from_buffer extension is required for DRM to OpenCL mapping on ARM.",
        "DRM to OpenCL mapping on ARM not usable.",
    ];
    assert_eq!(extra.len(), expected.len(), "extra messages: {extra:?}");
    for (got, want) in extra.iter().zip(expected.iter()) {
        assert_eq!(got.as_str(), *want);
    }
}
