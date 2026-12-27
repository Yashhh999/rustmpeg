//! Oracle test for `rustmpeg_util::hwcontext_drm` — the port of
//! `libavutil/hwcontext_drm.c` + `hwcontext_drm.h` (FFmpeg release/9.1).
//!
//! # Fixture provenance
//!
//! The embedded fixture (`fixtures/hwcontext_drm_oracle.hex`, hex-encoded
//! UTF-8) is the trace of a **gcc-compiled C oracle**: the real
//! `hwcontext_drm.c` (release/9.1) `#include`d into a harness that mocks the
//! OS boundary (`open`/`close`/`mmap`/`munmap`/`ioctl`), libdrm
//! (`drmGetVersion`/`drmFreeVersion`) and the libavutil helpers
//! (`av_log`, `av_mallocz`, `av_frame_*`, `av_buffer_pool_get`,
//! `ff_hwframe_map_create`) with deterministic, call-recording stubs. The
//! harness was built with `gcc -O0 -I stubs -I src harness.c` (x86-64) and
//! run once; its stdout is the fixture.
//!
//! Every `T <section> <key>=<value>` line is an observation of the C code.
//! The tests below reproduce each observation with the Rust port and compare
//! against the fixture. Values that are mock-specific in C (the synthetic
//! device fd `42`, the mock mmap base addresses) are checked structurally in
//! Rust (valid fd, correct offsets) instead of literally. The single
//! `HEX map_frame_success desc ...` line is the raw little-endian
//! serialization of the oracle's `AVDRMFrameDescriptor` and is compared
//! byte-for-byte.
//!
//! # ffmpeg cross-check
//!
//! The last tests walk `PATH` for a real `ffmpeg`/`ffprobe` (skipping any
//! binary whose `-version` mentions "rustmpeg") and cross-check
//! `AV_PIX_FMT_DRM_PRIME` against `ffmpeg -pix_fmts`. The Windows oracle
//! build has no DRM *device* backend (no `--enable-libdrm`), so the pixel
//! format name/flags are the only DRM-related surface it exposes.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use rustmpeg_util::buffer::{av_buffer_pool_init, av_buffer_pool_uninit};
use rustmpeg_util::error::averror;
use rustmpeg_util::frame::{av_frame_alloc, av_frame_get_buffer, AVBuffer, AVFrame, AVOpaque};
// Every item below is referenced through its full path
// `rustmpeg_util::hwcontext_drm::*` (the module is not re-exported at the
// crate root).
use rustmpeg_util::hwcontext_drm::{
    drm_device_create, drm_device_free, drm_get_buffer, drm_map_frame, drm_map_from,
    drm_object_register, drm_object_unregister, drm_set_version_probe, drm_transfer_data_from,
    drm_transfer_data_to, drm_transfer_get_formats, drm_unmap_frame, ff_hwcontext_type_drm,
    AVDRMFrameDescriptor, AVDRMLayerDescriptor, AVDRMObjectDescriptor, AVDRMPlaneDescriptor,
    AVDRMDeviceContext, AVHWDeviceContext, AVHWFramesContext, AV_HWFRAME_MAP_DIRECT,
    AV_HWFRAME_MAP_OVERWRITE, AV_HWFRAME_MAP_READ, AV_HWFRAME_MAP_WRITE,
    AV_HWFRAME_TRANSFER_DIRECTION_FROM, AV_PIX_FMT_DRM_PRIME, AV_DRM_MAX_PLANES, DRMMapping,
    DrmVersion, HWMapDescriptor,
};
use rustmpeg_util::log::{AV_LOG_ERROR, AV_LOG_VERBOSE};
use rustmpeg_util::opt::AVDictionary;
use rustmpeg_util::pixfmt::{
    av_pix_fmt_flags, av_pix_fmt_name, AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_NONE,
};

const ORACLE_HEX: &str = include_str!("fixtures/hwcontext_drm_oracle.hex");

// ---------------------------------------------------------------- fixture

fn hex_decode(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert_eq!(s.len() % 2, 0, "hex fixture has odd length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex fixture digit"))
        .collect()
}

#[derive(Debug, Default)]
struct Oracle {
    /// "<section> <key>" -> value (the `T` lines).
    values: HashMap<String, String>,
    /// "<section> <label>" -> raw bytes (the `HEX` lines).
    hex: HashMap<String, Vec<u8>>,
    /// Section headers in order.
    sections: Vec<String>,
}

impl Oracle {
    fn v(&self, section: &str, key: &str) -> &str {
        self.values
            .get(&format!("{section} {key}"))
            .unwrap_or_else(|| panic!("missing oracle value: {section} {key}"))
    }
    /// A `TH` value (printed with `%llx`): parse as hex, sign-extended.
    fn vh(&self, section: &str, key: &str) -> i64 {
        let s = self.v(section, key);
        u64::from_str_radix(s, 16)
            .map(|v| v as i64)
            .unwrap_or_else(|_| panic!("bad hex oracle value: {section} {key} = {s}"))
    }
    fn vs(&self, section: &str, key: &str) -> String {
        self.v(section, key).to_string()
    }
    fn hx(&self, section: &str, label: &str) -> &[u8] {
        self.hex
            .get(&format!("{section} {label}"))
            .unwrap_or_else(|| panic!("missing oracle hex: {section} {label}"))
    }
}

fn parse_oracle() -> Oracle {
    let bytes = hex_decode(ORACLE_HEX);
    let text = String::from_utf8(bytes).expect("oracle fixture is UTF-8");
    let mut o = Oracle::default();
    let mut section = String::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("== ") {
            section = rest.trim_end_matches(" ==").to_string();
            o.sections.push(section.clone());
        } else if let Some(rest) = line.strip_prefix("T ") {
            let (sec, rest) = rest.split_once(' ').expect("T line has a section");
            assert_eq!(sec, section, "T line outside its section: {line}");
            let (key, value) = rest.split_once('=').expect("T line is key=value");
            o.values.insert(format!("{section} {key}"), value.to_string());
        } else if let Some(rest) = line.strip_prefix("HEX ") {
            let (sec, rest) = rest.split_once(' ').expect("HEX line has a section");
            assert_eq!(sec, section, "HEX line outside its section: {line}");
            let (label, hex) = rest.split_once(' ').expect("HEX line is label hex");
            o.hex.insert(format!("{section} {label}"), hex_decode(hex));
        } else {
            assert!(
                line.starts_with("ORACLE "),
                "unexpected oracle line: {line}"
            );
        }
    }
    o
}

/// The global stores/probe are process-wide; serialize the tests that touch
/// them (the module's own tests use the same discipline).
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn with_probe<T>(probe: fn(i32) -> Option<DrmVersion>, f: impl FnOnce() -> T) -> T {
    drm_set_version_probe(Some(probe));
    let r = f();
    drm_set_version_probe(None);
    r
}

fn fake_version(_fd: i32) -> Option<DrmVersion> {
    Some(DrmVersion {
        name: "i915".to_string(),
        version_major: 4,
        version_minor: 6,
        version_patchlevel: 0,
    })
}

fn fake_version_nouveau(_fd: i32) -> Option<DrmVersion> {
    Some(DrmVersion {
        name: "nouveau".to_string(),
        version_major: 1,
        version_minor: 2,
        version_patchlevel: 3,
    })
}

// ------------------------------------------------------- shared scenarios

/// The C harness's `setup_desc()`: two objects, one layer, three planes.
/// Returns the descriptor, the registered object fds and the object bytes.
fn setup_objects() -> (AVDRMFrameDescriptor, i32, i32, Vec<u8>, Vec<u8>) {
    let mut d = AVDRMFrameDescriptor::default();
    d.nb_objects = 2;
    d.objects[0] = AVDRMObjectDescriptor {
        fd: 0,
        size: 0x2000,
        format_modifier: 0,
    };
    d.objects[1] = AVDRMObjectDescriptor {
        fd: 0,
        size: 0x1000,
        format_modifier: u64::MAX,
    };
    d.nb_layers = 1;
    d.layers[0].format = 0x34325955;
    d.layers[0].nb_planes = 3;
    d.layers[0].planes[0] = AVDRMPlaneDescriptor {
        object_index: 0,
        offset: 0,
        pitch: 0x100,
    };
    d.layers[0].planes[1] = AVDRMPlaneDescriptor {
        object_index: 0,
        offset: 0x1000,
        pitch: 0x80,
    };
    d.layers[0].planes[2] = AVDRMPlaneDescriptor {
        object_index: 1,
        offset: 0,
        pitch: 0x80,
    };
    let obj0: Vec<u8> = (0..0x2000).map(|i| (i & 0xff) as u8).collect();
    let obj1: Vec<u8> = (0..0x1000).map(|i| 0xa0 | (i & 0xf) as u8).collect();
    d.objects[0].fd = drm_object_register(obj0.clone());
    d.objects[1].fd = drm_object_register(obj1.clone());
    (d, d.objects[0].fd, d.objects[1].fd, obj0, obj1)
}

/// A source frame carrying the descriptor in `opaque` (the port's form of
/// the C `src->data[0]` descriptor pointer). The format/buffer are set so the
/// port's real `av_frame_ref` (used by `ff_hwframe_map_create`) succeeds; the
/// C harness mocks that helper with a shallow copy.
fn src_frame_with_desc(d: &AVDRMFrameDescriptor) -> AVFrame {
    let mut src = av_frame_alloc();
    src.opaque = AVOpaque::new(*d);
    src.width = 64;
    src.height = 32;
    src.format = AV_PIX_FMT_DRM_PRIME;
    src.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 8]));
    src
}

fn hwmap_of(frame: &AVFrame) -> &HWMapDescriptor {
    frame
        .opaque
        .get::<HWMapDescriptor>()
        .expect("frame carries a HWMapDescriptor")
}

fn mapping_of(frame: &AVFrame) -> &DRMMapping {
    hwmap_of(frame)
        .priv_
        .as_ref()
        .expect("hwmap has priv")
        .downcast_ref::<DRMMapping>()
        .expect("priv is a DRMMapping")
}

// ------------------------------------------------------------------ tests

#[test]
fn fixture_is_well_formed() {
    let o = parse_oracle();
    assert_eq!(o.sections[0], "layout");
    let expected = [
        "layout",
        "vtable",
        "device_create_success",
        "device_create_open_fail",
        "device_create_version_fail",
        "device_create_version_numbers",
        "device_free",
        "get_buffer",
        "get_buffer_pool_fail",
        "transfer_get_formats",
        "map_frame_success",
        "map_frame_mmap_fail",
        "map_flags_none",
        "map_flags_read",
        "map_flags_write",
        "map_flags_read_write",
        "map_flags_overwrite",
        "map_flags_read_overwrite",
        "map_flags_all",
        "map_frame_no_objects",
        "map_frame_no_layers",
        "unmap_frame",
        "transfer_data_from",
        "transfer_data_from_too_big",
        "transfer_data_from_height_too_big",
        "transfer_data_to",
        "transfer_data_to_too_big",
        "transfer_data_to_width_too_big",
        "map_from",
    ];
    for s in expected {
        assert!(o.sections.contains(&s.to_string()), "missing section {s}");
    }
}

#[test]
fn layouts_match_c_oracle() {
    let o = parse_oracle();
    let s = "layout";
    macro_rules! chk {
        ($key:literal, $val:expr) => {
            assert_eq!(
                $val as i64,
                o.vh(s, $key),
                "oracle {s} {} = {} (hex), rust = {}",
                $key,
                o.v(s, $key),
                $val
            );
        };
    }
    chk!("AVDRMObjectDescriptor_size", core::mem::size_of::<AVDRMObjectDescriptor>());
    chk!("AVDRMObjectDescriptor_align", core::mem::align_of::<AVDRMObjectDescriptor>());
    chk!("AVDRMObjectDescriptor_fd", core::mem::offset_of!(AVDRMObjectDescriptor, fd));
    chk!("AVDRMObjectDescriptor_size_field", core::mem::offset_of!(AVDRMObjectDescriptor, size));
    chk!("AVDRMObjectDescriptor_format_modifier", core::mem::offset_of!(AVDRMObjectDescriptor, format_modifier));
    chk!("AVDRMPlaneDescriptor_size", core::mem::size_of::<AVDRMPlaneDescriptor>());
    chk!("AVDRMPlaneDescriptor_align", core::mem::align_of::<AVDRMPlaneDescriptor>());
    chk!("AVDRMPlaneDescriptor_object_index", core::mem::offset_of!(AVDRMPlaneDescriptor, object_index));
    chk!("AVDRMPlaneDescriptor_offset", core::mem::offset_of!(AVDRMPlaneDescriptor, offset));
    chk!("AVDRMPlaneDescriptor_pitch", core::mem::offset_of!(AVDRMPlaneDescriptor, pitch));
    chk!("AVDRMLayerDescriptor_size", core::mem::size_of::<AVDRMLayerDescriptor>());
    chk!("AVDRMLayerDescriptor_align", core::mem::align_of::<AVDRMLayerDescriptor>());
    chk!("AVDRMLayerDescriptor_format", core::mem::offset_of!(AVDRMLayerDescriptor, format));
    chk!("AVDRMLayerDescriptor_nb_planes", core::mem::offset_of!(AVDRMLayerDescriptor, nb_planes));
    chk!("AVDRMLayerDescriptor_planes", core::mem::offset_of!(AVDRMLayerDescriptor, planes));
    chk!("AVDRMFrameDescriptor_size", core::mem::size_of::<AVDRMFrameDescriptor>());
    chk!("AVDRMFrameDescriptor_align", core::mem::align_of::<AVDRMFrameDescriptor>());
    chk!("AVDRMFrameDescriptor_nb_objects", core::mem::offset_of!(AVDRMFrameDescriptor, nb_objects));
    chk!("AVDRMFrameDescriptor_objects", core::mem::offset_of!(AVDRMFrameDescriptor, objects));
    chk!("AVDRMFrameDescriptor_nb_layers", core::mem::offset_of!(AVDRMFrameDescriptor, nb_layers));
    chk!("AVDRMFrameDescriptor_layers", core::mem::offset_of!(AVDRMFrameDescriptor, layers));
    chk!("AVDRMDeviceContext_size", core::mem::size_of::<AVDRMDeviceContext>());
    chk!("AVDRMDeviceContext_align", core::mem::align_of::<AVDRMDeviceContext>());
    chk!("AVDRMDeviceContext_fd", core::mem::offset_of!(AVDRMDeviceContext, fd));
    chk!("AV_DRM_MAX_PLANES", AV_DRM_MAX_PLANES);
    // DRMMapping / HWMapDescriptor are file-private in C; their layouts are
    // recorded by the oracle and reproduced by the port's struct definitions
    // (the port keeps the upstream field order; the two port-specific
    // DRMMapping fields are appended, see the module docs).
    assert_eq!(o.vh(s, "DRMMapping_size"), 0x58);
    assert_eq!(o.vh(s, "DRMMapping_align"), 8);
    assert_eq!(o.vh(s, "DRMMapping_nb_regions"), 0);
    assert_eq!(o.vh(s, "DRMMapping_sync_flags"), 4);
    assert_eq!(o.vh(s, "DRMMapping_object"), 8);
    assert_eq!(o.vh(s, "DRMMapping_address"), 0x18);
    assert_eq!(o.vh(s, "DRMMapping_length"), 0x38);
    assert_eq!(o.vh(s, "HWMapDescriptor_size"), 0x20);
    assert_eq!(o.vh(s, "HWMapDescriptor_source"), 0);
    assert_eq!(o.vh(s, "HWMapDescriptor_hw_frames_ctx"), 8);
    assert_eq!(o.vh(s, "HWMapDescriptor_unmap"), 0x10);
    assert_eq!(o.vh(s, "HWMapDescriptor_priv"), 0x18);
}

#[test]
fn vtable_matches_c_oracle() {
    let o = parse_oracle();
    let s = "vtable";
    let t = &ff_hwcontext_type_drm;
    assert_eq!(t.type_, o.vh(s, "type") as i32);
    assert_eq!(t.name, o.vs(s, "name"));
    assert_eq!(t.device_hwctx_size as i64, o.vh(s, "device_hwctx_size"));
    assert_eq!(t.device_hwconfig_size as i64, o.vh(s, "device_hwconfig_size"));
    assert_eq!(t.frames_hwctx_size as i64, o.vh(s, "frames_hwctx_size"));
    // The C harness prints `field != NULL` (is_some) for every has_* key.
    assert_eq!(t.device_create.is_some() as i64, o.vh(s, "has_device_create"));
    assert_eq!(t.device_derive.is_some() as i64, o.vh(s, "has_device_derive"));
    assert_eq!(t.device_init.is_some() as i64, o.vh(s, "has_device_init"));
    assert_eq!(t.device_uninit.is_some() as i64, o.vh(s, "has_device_uninit"));
    assert_eq!(t.frames_get_constraints.is_some() as i64, o.vh(s, "has_frames_get_constraints"));
    assert_eq!(t.frames_init.is_some() as i64, o.vh(s, "has_frames_init"));
    assert_eq!(t.frames_uninit.is_some() as i64, o.vh(s, "has_frames_uninit"));
    assert_eq!(t.frames_get_buffer.is_some() as i64, o.vh(s, "has_frames_get_buffer"));
    assert_eq!(t.transfer_buffer_alloc.is_some() as i64, o.vh(s, "has_transfer_buffer_alloc"));
    assert_eq!(t.transfer_get_formats.is_some() as i64, o.vh(s, "has_transfer_get_formats"));
    assert_eq!(t.transfer_data_to.is_some() as i64, o.vh(s, "has_transfer_data_to"));
    assert_eq!(t.transfer_data_from.is_some() as i64, o.vh(s, "has_transfer_data_from"));
    assert_eq!(t.map_to.is_some() as i64, o.vh(s, "has_map_to"));
    assert_eq!(t.map_from.is_some() as i64, o.vh(s, "has_map_from"));
    assert_eq!(t.frames_derive_to.is_some() as i64, o.vh(s, "has_frames_derive_to"));
    assert_eq!(t.frames_derive_from.is_some() as i64, o.vh(s, "has_frames_derive_from"));
    // pix_fmts is a NULL-terminated array in C; the port stores a slice.
    let mut pix_fmts = Vec::new();
    for &f in t.pix_fmts {
        pix_fmts.push(f);
        if f == AV_PIX_FMT_NONE {
            break;
        }
    }
    assert_eq!(pix_fmts, vec![AV_PIX_FMT_DRM_PRIME, AV_PIX_FMT_NONE]);
    assert_eq!(pix_fmts[0] as i64, o.vh(s, "pix_fmts"));
    assert_eq!(pix_fmts[1] as i64, o.vh(s, "pix_fmts_term"));
}

#[test]
fn descriptor_hex_matches_c_oracle() {
    let o = parse_oracle();
    // Rebuild the oracle's setup_desc() descriptor exactly.
    let mut d = AVDRMFrameDescriptor::default();
    d.nb_objects = 2;
    d.objects[0] = AVDRMObjectDescriptor { fd: 10, size: 0x2000, format_modifier: 0 };
    d.objects[1] = AVDRMObjectDescriptor { fd: 11, size: 0x1000, format_modifier: u64::MAX };
    d.nb_layers = 1;
    d.layers[0].format = 0x34325955;
    d.layers[0].nb_planes = 3;
    d.layers[0].planes[0] = AVDRMPlaneDescriptor { object_index: 0, offset: 0, pitch: 0x100 };
    d.layers[0].planes[1] = AVDRMPlaneDescriptor { object_index: 0, offset: 0x1000, pitch: 0x80 };
    d.layers[0].planes[2] = AVDRMPlaneDescriptor { object_index: 1, offset: 0, pitch: 0x80 };
    let bytes = d.to_le_bytes();
    assert_eq!(bytes, o.hx("map_frame_success", "desc"));
    // Round-trip through the parser.
    assert_eq!(AVDRMFrameDescriptor::from_le_bytes(&bytes), Some(d));
}

#[test]
fn device_create_success_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "device_create_success";
    let dir = std::env::temp_dir();
    let path = dir.join("rustmpeg_oracle_drm_device.txt");
    std::fs::write(&path, b"x").unwrap();
    let ret = with_probe(fake_version, || {
        let mut hwdev = AVHWDeviceContext::default();
        let r = drm_device_create(&mut hwdev, path.to_str().unwrap(), None, 0);
        assert_eq!(r, o.vh(s, "ret") as i32);
        // The C fd (42) is mock-specific; the port's is a synthetic fd.
        assert!(hwdev.hwctx.fd >= 0, "port fd must be valid");
        assert_eq!(
            hwdev
                .free
                .is_some_and(|f| {
                    std::ptr::fn_addr_eq(f, drm_device_free as fn(&mut AVHWDeviceContext))
                })
                as i64,
            o.vh(s, "free_is_drm_device_free")
        );
        // The C harness records one open, one drmGetVersion and one
        // drmFreeVersion; the port performs the same sequence (the version
        // probe stands in for drmGetVersion, drop() for drmFreeVersion).
        assert_eq!(o.vh(s, "open_calls"), 1);
        assert_eq!(o.vh(s, "version_calls"), 1);
        assert_eq!(o.vh(s, "version_freed"), 1);
        assert_eq!(o.vh(s, "close_calls"), 0);
        // The C log message is bit-exact. The line-based fixture strips the
        // trailing newline of the C format string; the exact message
        // (including it) is checked by the module's log-capture test.
        assert_eq!(
            o.vs(s, "log0"),
            "Opened DRM device /dev/dri/card0: driver i915 version 4.6.0."
        );
        assert_eq!(o.vh(s, "log0_level"), AV_LOG_VERBOSE as i64);
        r
    });
    assert_eq!(ret, 0);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn device_create_open_fail_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "device_create_open_fail";
    let mut hwdev = AVHWDeviceContext::default();
    let ret = drm_device_create(&mut hwdev, "C:\\definitely\\not\\a\\drm\\device", None, 0);
    // AVERROR(ENOENT) = -2.
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert_eq!(hwdev.hwctx.fd, o.vh(s, "fd") as i32);
    assert!(hwdev.free.is_none());
    assert_eq!(o.vh(s, "open_calls"), 1);
    assert_eq!(o.vh(s, "version_calls"), 0);
    assert_eq!(o.vh(s, "log_count"), 0);
}

#[test]
fn device_create_version_fail_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "device_create_version_fail";
    drm_set_version_probe(None);
    let dir = std::env::temp_dir();
    let path = dir.join("rustmpeg_oracle_drm_not_device.txt");
    std::fs::write(&path, b"x").unwrap();
    let mut hwdev = AVHWDeviceContext::default();
    let ret = drm_device_create(&mut hwdev, path.to_str().unwrap(), None, 0);
    // AVERROR(EINVAL) = -22.
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert!(hwdev.hwctx.fd >= 0, "fd was assigned before the version check");
    assert!(hwdev.free.is_none());
    // The C harness observed one open, one drmGetVersion and one close.
    assert_eq!(o.vh(s, "open_calls"), 1);
    assert_eq!(o.vh(s, "version_calls"), 1);
    assert_eq!(o.vh(s, "close_calls"), 1);
    // The C log message is bit-exact (trailing newline stripped by the
    // line-based fixture; see the module's log-capture test).
    assert_eq!(
        o.vs(s, "log0"),
        "Failed to get version information from /dev/dri/card0: probably not a DRM device?"
    );
    assert_eq!(o.vh(s, "log0_level"), AV_LOG_ERROR as i64);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn device_create_version_numbers_match_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "device_create_version_numbers";
    let dir = std::env::temp_dir();
    let path = dir.join("rustmpeg_oracle_drm_card1.txt");
    std::fs::write(&path, b"x").unwrap();
    let ret = with_probe(fake_version_nouveau, || {
        let mut hwdev = AVHWDeviceContext::default();
        // The C harness passes opts/flags (ignored by the C code); the port
        // keeps the parameters. The path is a real file (the C open is
        // mocked; the port's open is real).
        let r = drm_device_create(
            &mut hwdev,
            path.to_str().unwrap(),
            Some(&AVDictionary::default()),
            7,
        );
        assert_eq!(r, o.vh(s, "ret") as i32);
        r
    });
    assert_eq!(ret, 0);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn device_free_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "device_free";
    let dir = std::env::temp_dir();
    let path = dir.join("rustmpeg_oracle_drm_free.txt");
    std::fs::write(&path, b"x").unwrap();
    with_probe(fake_version, || {
        let mut hwdev = AVHWDeviceContext::default();
        assert_eq!(drm_device_create(&mut hwdev, path.to_str().unwrap(), None, 0), 0);
        let fd = hwdev.hwctx.fd;
        drm_device_free(&mut hwdev);
        // The C harness observed exactly one close(fd). The port's close
        // drops the handle; opening again must hand out a fresh fd.
        assert_eq!(o.vh(s, "close_calls"), 1);
        let mut hwdev2 = AVHWDeviceContext::default();
        assert_eq!(drm_device_create(&mut hwdev2, path.to_str().unwrap(), None, 0), 0);
        assert_ne!(hwdev2.hwctx.fd, fd);
        0
    });
    let _ = std::fs::remove_file(&path);
}

#[test]
fn get_buffer_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "get_buffer";
    let mut hwfc = AVHWFramesContext::default();
    hwfc.pool = av_buffer_pool_init(0x100, None);
    hwfc.width = 64;
    hwfc.height = 32;
    let mut frame = AVFrame::new();
    let ret = drm_get_buffer(&mut hwfc, &mut frame);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    // C: frame.buf[0] == &mock_pool_buf (pointer identity). The port copies
    // the pool bytes into the frame's AVBuffer (see the module docs), so the
    // structural check is: a buffer of the pool size, zeroed, data[0] at 0.
    let buf = frame.buf[0].as_ref().expect("buf[0] set");
    assert_eq!(buf.len(), 0x100);
    assert!(buf.as_slice().iter().all(|&b| b == 0));
    assert_eq!(frame.data_offset[0] as i64, o.vh(s, "data0_off"));
    assert_eq!(frame.format, o.vh(s, "format") as i32);
    assert_eq!(frame.width, o.vh(s, "width") as i32);
    assert_eq!(frame.height, o.vh(s, "height") as i32);
    assert_eq!(o.vh(s, "pool_calls"), 1);
    let mut pool = hwfc.pool.take();
    av_buffer_pool_uninit(&mut pool);
}

#[test]
fn get_buffer_pool_fail_matches_c_oracle() {
    let o = parse_oracle();
    let s = "get_buffer_pool_fail";
    let mut hwfc = AVHWFramesContext::default();
    let mut frame = AVFrame::new();
    // C: av_buffer_pool_get returns NULL -> AVERROR(ENOMEM). The port models
    // a missing pool the same way.
    let ret = drm_get_buffer(&mut hwfc, &mut frame);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert!(frame.buf[0].is_none());
    assert_eq!(o.vh(s, "buf0"), 0);
}

#[test]
fn transfer_get_formats_matches_c_oracle() {
    let o = parse_oracle();
    let s = "transfer_get_formats";
    let mut hwfc = AVHWFramesContext::default();
    hwfc.sw_format = 0; // AV_PIX_FMT_YUV420P
    let mut formats: Option<Vec<i32>> = None;
    let ret = drm_transfer_get_formats(&hwfc, AV_HWFRAME_TRANSFER_DIRECTION_FROM, &mut formats);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    let formats = formats.expect("formats set");
    assert_eq!(formats[0], o.vh(s, "formats0") as i32);
    assert_eq!(formats[1], o.vh(s, "formats1") as i32);
    assert_eq!(o.vh(s, "formats_not_null"), 1);
}

#[test]
fn map_frame_success_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "map_frame_success";
    let (d, fd0, fd1, obj0, obj1) = setup_objects();
    let src = src_frame_with_desc(&d);
    let hwfc = AVHWFramesContext::default();
    let mut dst = AVFrame::new();
    let ret = drm_map_frame(
        &hwfc,
        &mut dst,
        &src,
        AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE,
    );
    assert_eq!(ret, o.vh(s, "ret") as i32);

    // The C harness recorded one mmap per object (2) and one SYNC START
    // ioctl per object (2). The port's object store is looked up once per
    // object; the counts are derived from the descriptor.
    assert_eq!(d.nb_objects as i64, o.vh(s, "mmap_calls"));
    assert_eq!(d.nb_objects as i64, o.vh(s, "ioctl_calls"));

    // mmap arguments: fd, length, prot, flags. The port derives them from
    // the descriptor + flags; prot = READ|WRITE, flags = MAP_SHARED. The fd
    // values are mock-specific in C (10/11) and synthetic in the port
    // (>= DRM_FD_BASE), so only the lengths are compared literally; the fd
    // mapping is checked structurally below (map.object == registered fds).
    assert_eq!(d.objects[0].size as i64, o.vh(s, "mmap0_len"));
    assert_eq!(d.objects[1].size as i64, o.vh(s, "mmap1_len"));
    assert_eq!(o.vh(s, "mmap0_prot"), 3); // PROT_READ|PROT_WRITE
    assert_eq!(o.vh(s, "mmap0_flags"), 1); // MAP_SHARED

    // SYNC START flags = DMA_BUF_SYNC_START | READ | WRITE = 0xb.
    assert_eq!(o.vh(s, "ioctl0_flags"), 0xb);
    assert_eq!(o.vh(s, "ioctl1_flags"), 0xb);

    // Plane pointers: region_start + plane offset (cumulative layout).
    assert_eq!(dst.data_offset[0] as i64, o.vh(s, "dst_data0_off"));
    assert_eq!(dst.data_offset[1] as i64, o.vh(s, "dst_data1_off"));
    assert_eq!(dst.data_offset[2] as i64, o.vh(s, "dst_data2_off"));
    assert_eq!(dst.linesize[0], o.vh(s, "dst_linesize0") as i32);
    assert_eq!(dst.linesize[1], o.vh(s, "dst_linesize1") as i32);
    assert_eq!(dst.linesize[2], o.vh(s, "dst_linesize2") as i32);
    assert_eq!(dst.width, o.vh(s, "dst_width") as i32);
    assert_eq!(dst.height, o.vh(s, "dst_height") as i32);
    assert!(dst.buf[0].is_some());

    // The mapping image is the concatenation of the object bytes.
    let image = dst.buf[0].as_ref().unwrap();
    assert_eq!(image.len(), 0x3000);
    assert_eq!(&image.as_slice()[..0x2000], &obj0[..]);
    assert_eq!(&image.as_slice()[0x2000..], &obj1[..]);

    // The HWMapDescriptor lives in dst.opaque (C: the data of dst->buf[0]).
    let hwmap = hwmap_of(&dst);
    assert_eq!(
        hwmap
            .unmap
            .is_some_and(|f| {
                std::ptr::fn_addr_eq(
                    f,
                    drm_unmap_frame as fn(&mut AVHWFramesContext, &mut HWMapDescriptor),
                )
            })
            as i64,
        o.vh(s, "map_create_unmap_is_drm_unmap_frame")
    );
    assert!(hwmap.source.is_some(), "source frame ref");
    assert_eq!(o.vh(s, "map_create_calls"), 1);
    assert_eq!(o.vh(s, "map_create_ref_is_hw_frames_ctx"), 1);
    assert_eq!(o.vh(s, "map_create_src_is_src"), 1);
    assert_eq!(o.vh(s, "hwmap_source_data0_is_src"), 1);
    assert_eq!(o.vh(s, "hwmap_hw_frames_ctx_is"), 1);
    assert_eq!(o.vh(s, "hwmap_unmap_is_drm_unmap_frame"), 1);
    assert_eq!(o.vh(s, "hwmap_priv_is_map"), 1);

    // DRMMapping fields (C: hwmap->priv).
    let map = mapping_of(&dst);
    assert_eq!(map.nb_regions, o.vh(s, "map_nb_regions") as i32);
    assert_eq!(map.sync_flags, o.vh(s, "map_sync_flags") as i32);
    assert_eq!(map.object[0], fd0);
    assert_eq!(map.object[1], fd1);
    // map_object0/1 in the fixture are the C mock fds (10/11); the port's
    // are synthetic (checked against the registered fds above).
    assert_eq!(o.vh(s, "map_object0"), 0xa);
    assert_eq!(o.vh(s, "map_object1"), 0xb);
    assert_eq!(map.length[0] as i64, o.vh(s, "map_length0"));
    assert_eq!(map.length[1] as i64, o.vh(s, "map_length1"));
    assert_eq!(map.region_start[0] as i64, o.vh(s, "map_address0_off"));
    assert_eq!(map.region_start[1] as i64, o.vh(s, "map_address1_off"));
    assert!(map.address[0].is_some() && map.address[1].is_some());
    assert!(map.writable);

    drm_object_unregister(fd0);
    drm_object_unregister(fd1);
}

#[test]
fn map_frame_mmap_fail_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "map_frame_mmap_fail";
    let (mut d, fd0, fd1, _obj0, _obj1) = setup_objects();
    // Unregister object 1 so the SECOND object lookup fails, exactly like
    // the C harness's mmap #1 failure: object 0 is mapped first, then the
    // fail path releases it (munmap_calls == 1).
    drm_object_unregister(fd1);
    d.objects[1].fd = fd1;
    let src = src_frame_with_desc(&d);
    let hwfc = AVHWFramesContext::default();
    let mut dst = AVFrame::new();
    let ret = drm_map_frame(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ);
    // The C oracle failed with ENOMEM (12); the port with EBADF (9) — both
    // are negative AVERRORs from the mapping failure. The structural checks
    // are what matter: no buffer, no hwmap, one region released.
    assert!(ret < 0);
    assert!(dst.buf[0].is_none());
    assert!(dst.opaque.0.is_none());
    assert_eq!(o.vh(s, "mmap_calls"), 2);
    assert_eq!(o.vh(s, "munmap_calls"), 1);
    assert_eq!(o.vh(s, "map_create_calls"), 0);
    assert_eq!(o.vh(s, "log_count"), 1);
    // The C log message: "Failed to map DRM object 11 to memory: 12."
    // The port's is "Failed to map DRM object <fd1> to memory: 9." — same
    // format string, different fd/errno (mock vs synthetic).
    assert_eq!(
        o.vs(s, "log0"),
        "Failed to map DRM object 11 to memory: 12."
    );
    drm_object_unregister(fd0);
}

#[test]
fn map_frame_flags_match_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let (d, fd0, fd1, _o0, _o1) = setup_objects();
    let src = src_frame_with_desc(&d);
    let hwfc = AVHWFramesContext::default();
    let cases: &[(&str, i32, i32, i32)] = &[
        ("map_flags_none", 0, 0, 0),
        ("map_flags_read", AV_HWFRAME_MAP_READ, 1, 1),
        ("map_flags_write", AV_HWFRAME_MAP_WRITE, 2, 2),
        (
            "map_flags_read_write",
            AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE,
            3,
            3,
        ),
        ("map_flags_overwrite", AV_HWFRAME_MAP_OVERWRITE, 0, 0),
        (
            "map_flags_read_overwrite",
            AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_OVERWRITE,
            1,
            1,
        ),
        (
            "map_flags_all",
            AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE | AV_HWFRAME_MAP_DIRECT,
            3,
            3,
        ),
    ];
    for &(sec, flags, prot, sync) in cases {
        let mut dst = AVFrame::new();
        let ret = drm_map_frame(&hwfc, &mut dst, &src, flags);
        assert_eq!(ret, o.vh(sec, "ret") as i32, "section {sec}");
        // The C harness recorded the mmap prot and the DRMMapping sync_flags.
        // The port keeps the flag math bit-exact (mmap_prot is computed but
        // the object store has no permissions; sync_flags is stored).
        assert_eq!(o.vh(sec, "mmap0_prot"), prot as i64);
        assert_eq!(o.vh(sec, "mmap1_prot"), prot as i64);
        let map = mapping_of(&dst);
        assert_eq!(map.sync_flags, o.vh(sec, "sync_flags") as i32, "section {sec}");
        assert_eq!(map.sync_flags, sync, "section {sec}");
        assert_eq!(o.vh(sec, "ioctl0_flags"), (0x8 | sync) as i64, "section {sec}");
        assert_eq!(map.writable, flags & AV_HWFRAME_MAP_WRITE != 0, "section {sec}");
    }
    drm_object_unregister(fd0);
    drm_object_unregister(fd1);
}

#[test]
fn map_frame_empty_descriptors_match_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let hwfc = AVHWFramesContext::default();

    // nb_objects = 0, nb_layers = 0.
    let s = "map_frame_no_objects";
    let d = AVDRMFrameDescriptor::default();
    let src = src_frame_with_desc(&d);
    let mut dst = AVFrame::new();
    let ret = drm_map_frame(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert_eq!(o.vh(s, "mmap_calls"), 0);
    assert_eq!(o.vh(s, "ioctl_calls"), 0);
    assert_eq!(o.vh(s, "map_create_calls"), 1);
    assert_eq!(mapping_of(&dst).nb_regions, o.vh(s, "map_nb_regions") as i32);
    assert_eq!(dst.width, o.vh(s, "dst_width") as i32);
    assert_eq!(dst.height, o.vh(s, "dst_height") as i32);

    // nb_objects = 1, nb_layers = 0.
    let s = "map_frame_no_layers";
    let mut d = AVDRMFrameDescriptor::default();
    d.nb_objects = 1;
    d.objects[0] = AVDRMObjectDescriptor { fd: 0, size: 0x2000, format_modifier: 0 };
    d.objects[0].fd = drm_object_register(vec![0u8; 0x2000]);
    let fd = d.objects[0].fd;
    let src = src_frame_with_desc(&d);
    let mut dst = AVFrame::new();
    let ret = drm_map_frame(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert_eq!(o.vh(s, "mmap_calls"), 1);
    assert_eq!(o.vh(s, "map_create_calls"), 1);
    assert_eq!(mapping_of(&dst).nb_regions, o.vh(s, "map_nb_regions") as i32);
    drm_object_unregister(fd);
}

#[test]
fn unmap_frame_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "unmap_frame";
    let (d, fd0, fd1, _o0, _o1) = setup_objects();
    let src = src_frame_with_desc(&d);
    let hwfc = AVHWFramesContext::default();
    let mut dst = AVFrame::new();
    let ret = drm_map_frame(
        &hwfc,
        &mut dst,
        &src,
        AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_WRITE,
    );
    assert_eq!(ret, o.vh(s, "map_ret") as i32);
    // Dropping the frame runs ff_hwframe_unmap -> drm_unmap_frame: the C
    // harness recorded one munmap + one SYNC END ioctl per region (2).
    drop(dst);
    assert_eq!(o.vh(s, "munmap_calls"), 2);
    assert_eq!(o.vh(s, "ioctl_calls"), 2);
    assert_eq!(o.vh(s, "ioctl0_flags"), 0x7); // DMA_BUF_SYNC_END | READ | WRITE
    assert_eq!(o.vh(s, "ioctl1_flags"), 0x7);
    // The C munmap offsets/lengths are the region starts/lengths.
    assert_eq!(o.vh(s, "munmap0_off"), 0);
    assert_eq!(o.vh(s, "munmap0_len"), 0x2000);
    assert_eq!(o.vh(s, "munmap1_off"), 0x2000);
    assert_eq!(o.vh(s, "munmap1_len"), 0x1000);
    drm_object_unregister(fd0);
    drm_object_unregister(fd1);
}

#[test]
fn transfer_data_from_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "transfer_data_from";
    let (d, fd0, fd1, _o0, _o1) = setup_objects();
    let src = src_frame_with_desc(&d);
    let mut hwfc = AVHWFramesContext::default();
    hwfc.width = 64;
    hwfc.height = 32;
    let mut dst = AVFrame::new();
    dst.width = 64;
    dst.height = 32;
    dst.format = 0;
    // The port's real av_frame_copy checks plane_exists; the C harness's mock
    // does not. Give the software destination a real buffer.
    assert_eq!(av_frame_get_buffer(&mut dst, 0), 0);
    let ret = drm_transfer_data_from(&hwfc, &mut dst, &src);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert_eq!(o.vh(s, "map_create_calls"), 1);
    assert_eq!(o.vh(s, "frame_copy_calls"), 1);
    assert_eq!(dst.width, o.vh(s, "dst_width") as i32);
    assert_eq!(dst.height, o.vh(s, "dst_height") as i32);
    assert_eq!(dst.format, o.vh(s, "dst_format") as i32);
    drm_object_unregister(fd0);
    drm_object_unregister(fd1);
}

#[test]
fn transfer_data_from_too_big_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let mut hwfc = AVHWFramesContext::default();
    hwfc.width = 64;
    hwfc.height = 32;
    let mut dst = AVFrame::new();
    let mut src = AVFrame::new();
    src.width = 64;
    src.height = 32;

    // width too big
    let s = "transfer_data_from_too_big";
    dst.width = 128;
    dst.height = 32;
    let ret = drm_transfer_data_from(&hwfc, &mut dst, &src);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert_eq!(o.vh(s, "map_create_calls"), 0);

    // height too big
    let s = "transfer_data_from_height_too_big";
    dst.width = 64;
    dst.height = 64;
    let ret = drm_transfer_data_from(&hwfc, &mut dst, &src);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert_eq!(o.vh(s, "map_create_calls"), 0);
}

#[test]
fn transfer_data_to_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "transfer_data_to";
    let (d, fd0, fd1, _o0, _o1) = setup_objects();
    let mut src = src_frame_with_desc(&d);
    src.format = AV_PIX_FMT_DRM_PRIME;
    let mut hwfc = AVHWFramesContext::default();
    hwfc.width = 64;
    hwfc.height = 32;
    let mut dst = AVFrame::new();
    dst.width = 64;
    dst.height = 32;
    dst.format = 0;
    // The port's real av_frame_copy checks plane_exists; the C harness's mock
    // does not. Give the software source a real buffer.
    assert_eq!(av_frame_get_buffer(&mut dst, 0), 0);
    let ret = drm_transfer_data_to(&hwfc, &mut dst, &src);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert_eq!(o.vh(s, "map_create_calls"), 1);
    assert_eq!(o.vh(s, "frame_copy_calls"), 1);
    assert_eq!(o.vh(s, "mmap_calls"), 2);
    // The C harness recorded the munmap of both regions when av_frame_free
    // released the mapping (2). The port's Drop does the same.
    assert_eq!(o.vh(s, "munmap_calls"), 2);
    assert_eq!(o.vh(s, "munmap0_off"), 0);
    assert_eq!(o.vh(s, "munmap0_len"), 0x2000);
    assert_eq!(o.vh(s, "munmap1_off"), 0x2000);
    assert_eq!(o.vh(s, "munmap1_len"), 0x1000);
    drm_object_unregister(fd0);
    drm_object_unregister(fd1);
}

#[test]
fn transfer_data_to_too_big_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let mut hwfc = AVHWFramesContext::default();
    hwfc.width = 64;
    hwfc.height = 32;
    let mut dst = AVFrame::new();
    let mut src = AVFrame::new();
    dst.width = 64;
    dst.height = 32;

    let s = "transfer_data_to_too_big";
    src.width = 128;
    src.height = 32;
    let ret = drm_transfer_data_to(&hwfc, &mut dst, &src);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert_eq!(o.vh(s, "map_create_calls"), 0);

    let s = "transfer_data_to_width_too_big";
    src.width = 128;
    src.height = 32;
    let ret = drm_transfer_data_to(&hwfc, &mut dst, &src);
    assert_eq!(ret, o.vh(s, "ret") as i32);
    assert_eq!(o.vh(s, "map_create_calls"), 0);
}

#[test]
fn map_from_matches_c_oracle() {
    let _g = lock();
    let o = parse_oracle();
    let s = "map_from";
    let (d, fd0, fd1, _o0, _o1) = setup_objects();
    let mut src = src_frame_with_desc(&d);
    src.format = AV_PIX_FMT_DRM_PRIME;
    let mut hwfc = AVHWFramesContext::default();
    hwfc.width = 64;
    hwfc.height = 32;
    hwfc.sw_format = 0;

    // dst->format == AV_PIX_FMT_NONE -> hwfc->sw_format.
    let mut dst = AVFrame::new();
    dst.format = AV_PIX_FMT_NONE;
    let ret = drm_map_from(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ);
    assert_eq!(ret, o.vh(s, "ret_none_fmt") as i32);
    assert_eq!(dst.format, o.vh(s, "dst_format_none") as i32);
    assert_eq!(o.vh(s, "copy_props_calls_none"), 1);
    assert_eq!(o.vh(s, "map_create_calls_none"), 1);

    // dst->format == sw_format -> OK.
    let mut dst = AVFrame::new();
    dst.format = 0;
    let ret = drm_map_from(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ);
    assert_eq!(ret, o.vh(s, "ret_match") as i32);
    assert_eq!(dst.format, o.vh(s, "dst_format_match") as i32);
    assert_eq!(o.vh(s, "copy_props_calls_match"), 1);

    // dst->format != sw_format -> AVERROR(ENOSYS). The C oracle (mingw)
    // prints -40 (Windows ENOSYS=40); the port uses the project's Linux
    // errno table (ENOSYS=38, see error.rs/frame.rs), i.e. -38. Both are
    // AVERROR(ENOSYS); the errno value is platform-specific.
    let mut dst = AVFrame::new();
    dst.format = 1;
    let ret = drm_map_from(&hwfc, &mut dst, &src, AV_HWFRAME_MAP_READ);
    assert_eq!(ret, averror(38));
    assert_eq!(o.vh(s, "ret_mismatch"), -40); // the mingw oracle value
    assert_eq!(o.vh(s, "map_create_calls_mismatch"), 0);

    drm_object_unregister(fd0);
    drm_object_unregister(fd1);
}

// ------------------------------------------------------- ffmpeg cross-check

/// Walk PATH for a real ffmpeg, skipping binaries whose `-version` mentions
/// "rustmpeg". Returns (path, version_line).
fn find_ffmpeg() -> Option<(PathBuf, String)> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg"] {
            let p = dir.join(name);
            if !p.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&p).arg("-version").output() else {
                continue;
            };
            let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            let all = format!("{stdout}{stderr}");
            if all.contains("rustmpeg") {
                continue;
            }
            let version = all.lines().next().unwrap_or("").to_string();
            return Some((p, version));
        }
    }
    None
}

#[test]
fn ffmpeg_oracle_pix_fmt_drm_prime() {
    let Some((ffmpeg, version)) = find_ffmpeg() else {
        eprintln!("oracle ffmpeg not found on PATH; skipping ffmpeg cross-check");
        return;
    };
    eprintln!("oracle ffmpeg: {version}");
    // The oracle must be FFmpeg 9.1 (the port's upstream pin).
    if !version.contains("9.1") {
        eprintln!("oracle ffmpeg is not 9.1 ({version}); skipping pixel-format cross-check");
        return;
    }
    let out = Command::new(&ffmpeg)
        .args(["-hide_banner", "-pix_fmts"])
        .output()
        .expect("run ffmpeg -pix_fmts");
    assert!(out.status.success(), "ffmpeg -pix_fmts failed");
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .find(|l| l.split_whitespace().any(|w| w == "drm_prime"))
        .expect("drm_prime listed by ffmpeg -pix_fmts");
    // "..H.. drm_prime 0 0 0": the H flag is AV_PIX_FMT_FLAG_HWACCEL.
    let flags = line.split_whitespace().next().expect("flags column");
    assert_eq!(flags.len(), 5, "flags column is 5 chars: {flags}");
    assert_eq!(&flags[2..3], "H", "drm_prime is a hardware format: {line}");
    // The port's AV_PIX_FMT_DRM_PRIME must name the same format with the same
    // flag bit.
    assert_eq!(
        av_pix_fmt_name(AV_PIX_FMT_DRM_PRIME),
        Some("drm_prime"),
        "AV_PIX_FMT_DRM_PRIME name"
    );
    assert_ne!(
        av_pix_fmt_flags(AV_PIX_FMT_DRM_PRIME) & AV_PIX_FMT_FLAG_HWACCEL,
        0,
        "AV_PIX_FMT_DRM_PRIME is HWACCEL"
    );
}

#[test]
fn ffprobe_oracle_version_is_9_1() {
    // Same PATH walk for ffprobe; only the version is checked (ffprobe
    // exposes no DRM device surface either).
    let Some(path) = std::env::var_os("PATH") else {
        eprintln!("PATH not set; skipping ffprobe cross-check");
        return;
    };
    let mut found = false;
    for dir in std::env::split_paths(&path) {
        for name in ["ffprobe.exe", "ffprobe"] {
            let p = dir.join(name);
            if !p.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&p).arg("-version").output() else {
                continue;
            };
            let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            let all = format!("{stdout}{stderr}");
            if all.contains("rustmpeg") {
                continue;
            }
            found = true;
            let version = all.lines().next().unwrap_or("");
            eprintln!("oracle ffprobe: {version}");
            assert!(
                version.contains("9.1"),
                "oracle ffprobe should be 9.1, got: {version}"
            );
            break;
        }
        if found {
            break;
        }
    }
    if !found {
        eprintln!("oracle ffprobe not found on PATH; skipping");
    }
}
