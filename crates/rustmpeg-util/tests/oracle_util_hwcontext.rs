//! Oracle test for `rustmpeg_util::hwcontext` — the port of
//! `libavutil/hwcontext.c` (FFmpeg release/9.1).
//!
//! The embedded fixture is the upstream `hw_type_names[]` table
//! (`libavutil/hwcontext.c`), hex-encoded as the NUL-separated ASCII names in
//! `enum AVHWDeviceType` declaration order (index 1..=14; index 0 is the
//! NULL `AV_HWDEVICE_TYPE_NONE` entry).  The enum discriminants themselves
//! come from `libavutil/hwcontext.h`.
//!
//! CLI oracle: `ffmpeg -hwaccels` (system FFmpeg 9.1) lists the hardware
//! acceleration methods compiled into that build.  Every reported method must
//! be a name in the upstream device-type table (the build's set is a subset
//! of all device types).  The CLI is skipped when no system ffmpeg is found.
//!
//! Because this crate registers no hardware backend (upstream's `hw_table`
//! is populated from `CONFIG_CUDA`/`CONFIG_VAAPI`/...), the non-test build
//! has an empty table: `av_hwdevice_ctx_alloc()` returns `NULL` for every
//! type, `av_hwdevice_iterate_types()` always returns `AV_HWDEVICE_TYPE_NONE`,
//! and `av_hwdevice_ctx_create()` returns `AVERROR(ENOMEM)`.  Those
//! delivered behaviours are asserted here (the `#[cfg(test)]` stub backend is
//! invisible to integration tests).

use rustmpeg_util::buffer::{av_buffer_create, AVBufferRef};
use rustmpeg_util::error::averror;
use rustmpeg_util::hwcontext::*;
use rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY8;

use std::path::PathBuf;
use std::process::Command;

/// `AVERROR(ENOMEM)`.
const ENOMEM: i32 = averror(12);

/// `hw_type_names[]` (hwcontext.c): NUL-separated ASCII names, index 1..=14,
/// hex-encoded.  Decoded by [`hw_type_names`].
const HW_TYPE_NAMES_HEX: &str = "766470617500637564610076616170690064787661320071737600766964656f746f6f6c626f7800643364313176610064726d006f70656e636c006d65646961636f6465630076756c6b616e006433643132766100616d66006f68636f64656300";

/// Decode [`HW_TYPE_NAMES_HEX`] into the 14 device-type names (enum order).
fn hw_type_names() -> Vec<String> {
    let bytes = hex_decode(HW_TYPE_NAMES_HEX);
    let mut names = Vec::new();
    let mut cur = Vec::new();
    for b in bytes {
        if b == 0 {
            if !cur.is_empty() {
                names.push(String::from_utf8(std::mem::take(&mut cur)).unwrap());
            }
        } else {
            cur.push(b);
        }
    }
    names
}

fn hex_decode(hex: &str) -> Vec<u8> {
    assert!(hex.len() % 2 == 0, "odd hex length");
    (0..hex.len() / 2)
        .map(|i| {
            u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap_or_else(|_| {
                panic!("bad hex at {i}: {}", &hex[2 * i..2 * i + 2])
            })
        })
        .collect()
}

/// `enum AVHWDeviceType` discriminants (hwcontext.h), in declaration order.
const ENUM_VALUES: &[(i32, &str)] = &[
    (AV_HWDEVICE_TYPE_NONE, "NONE"),
    (AV_HWDEVICE_TYPE_VDPAU, "VDPAU"),
    (AV_HWDEVICE_TYPE_CUDA, "CUDA"),
    (AV_HWDEVICE_TYPE_VAAPI, "VAAPI"),
    (AV_HWDEVICE_TYPE_DXVA2, "DXVA2"),
    (AV_HWDEVICE_TYPE_QSV, "QSV"),
    (AV_HWDEVICE_TYPE_VIDEOTOOLBOX, "VIDEOTOOLBOX"),
    (AV_HWDEVICE_TYPE_D3D11VA, "D3D11VA"),
    (AV_HWDEVICE_TYPE_DRM, "DRM"),
    (AV_HWDEVICE_TYPE_OPENCL, "OPENCL"),
    (AV_HWDEVICE_TYPE_MEDIACODEC, "MEDIACODEC"),
    (AV_HWDEVICE_TYPE_VULKAN, "VULKAN"),
    (AV_HWDEVICE_TYPE_D3D12VA, "D3D12VA"),
    (AV_HWDEVICE_TYPE_AMF, "AMF"),
    (AV_HWDEVICE_TYPE_OHCODEC, "OHCODEC"),
];

#[test]
fn enum_discriminants_match_hwcontext_h() {
    // Declaration order is dense 0..=14 (no _NB sentinel upstream).
    for (expected, (value, _)) in ENUM_VALUES.iter().enumerate() {
        assert_eq!(*value, expected as i32, "enum discriminant {expected}");
    }
    assert_eq!(AV_HWDEVICE_TYPE_NONE, 0);
    assert_eq!(AV_HWDEVICE_TYPE_OHCODEC, 14);
}

#[test]
fn find_type_by_name_round_trips_upstream_table() {
    let names = hw_type_names();
    assert_eq!(names.len(), 14, "one name per non-NONE enum entry");
    for (idx, name) in names.iter().enumerate() {
        let id = idx as i32 + 1; // enum order: index 1..=14
        assert_eq!(
            av_hwdevice_find_type_by_name(name),
            id,
            "find_type_by_name({name:?})"
        );
        assert_eq!(
            av_hwdevice_get_type_name(id),
            Some(name.as_str()),
            "get_type_name({id})"
        );
    }
}

#[test]
fn find_type_by_name_is_case_sensitive_like_strcmp() {
    // Upstream uses strcmp() despite the header doc saying "case-insensitive".
    assert_eq!(av_hwdevice_find_type_by_name("CUDA"), AV_HWDEVICE_TYPE_NONE);
    assert_eq!(av_hwdevice_find_type_by_name("Cuda"), AV_HWDEVICE_TYPE_NONE);
    assert_eq!(av_hwdevice_find_type_by_name("cuda "), AV_HWDEVICE_TYPE_NONE);
    assert_eq!(av_hwdevice_find_type_by_name(""), AV_HWDEVICE_TYPE_NONE);
    assert_eq!(av_hwdevice_find_type_by_name("none"), AV_HWDEVICE_TYPE_NONE);
    assert_eq!(av_hwdevice_find_type_by_name("hwaccel"), AV_HWDEVICE_TYPE_NONE);
}

#[test]
fn get_type_name_rejects_invalid_types() {
    assert_eq!(av_hwdevice_get_type_name(AV_HWDEVICE_TYPE_NONE), None);
    assert_eq!(av_hwdevice_get_type_name(-1), None);
    assert_eq!(av_hwdevice_get_type_name(15), None);
    assert_eq!(av_hwdevice_get_type_name(100), None);
    assert_eq!(av_hwdevice_get_type_name(i32::MAX), None);
}

#[test]
fn iterate_types_empty_table_in_delivered_build() {
    // No CONFIG_* backend is compiled into the clean-room port, so the
    // delivered (non-test) hw_table is empty.
    assert_eq!(
        av_hwdevice_iterate_types(AV_HWDEVICE_TYPE_NONE),
        AV_HWDEVICE_TYPE_NONE
    );
    assert_eq!(
        av_hwdevice_iterate_types(AV_HWDEVICE_TYPE_CUDA),
        AV_HWDEVICE_TYPE_NONE
    );
}

#[test]
fn ctx_alloc_returns_none_for_every_type() {
    for (id, _) in ENUM_VALUES {
        assert!(
            av_hwdevice_ctx_alloc(*id).is_none(),
            "alloc type {id} should be NULL (no backend)"
        );
    }
    assert!(av_hwdevice_ctx_alloc(0x100).is_none());
    assert!(av_hwdevice_ctx_alloc(i32::MAX).is_none());
}

#[test]
fn ctx_create_returns_enomem_without_backends() {
    let mut dev: Option<AVBufferRef> = None;
    assert_eq!(
        av_hwdevice_ctx_create(&mut dev, AV_HWDEVICE_TYPE_CUDA, None, None, 0),
        ENOMEM
    );
    assert!(dev.is_none());

    let mut dev2: Option<AVBufferRef> = None;
    assert_eq!(
        av_hwdevice_ctx_create(
            &mut dev2,
            AV_HWDEVICE_TYPE_VAAPI,
            Some("0"),
            None,
            0
        ),
        ENOMEM
    );
    assert!(dev2.is_none());
}

#[test]
fn ctx_create_derived_returns_enomem_without_backends() {
    // A short (non-id) handle and an 8-byte handle whose id is not registered
    // both walk an empty chain and then fail allocation -> ENOMEM.
    let short = av_buffer_create(vec![1u8, 2, 3], None, None, 0).expect("short buf");
    let mut dst: Option<AVBufferRef> = None;
    assert_eq!(
        av_hwdevice_ctx_create_derived(&mut dst, AV_HWDEVICE_TYPE_CUDA, &short, 0),
        ENOMEM
    );
    assert!(dst.is_none());

    let eight = av_buffer_create(vec![0u8; 8], None, None, 0).expect("eight buf");
    let mut dst2: Option<AVBufferRef> = None;
    assert_eq!(
        av_hwdevice_ctx_create_derived(&mut dst2, AV_HWDEVICE_TYPE_CUDA, &eight, 0),
        ENOMEM
    );
    assert!(dst2.is_none());
}

#[test]
fn frames_ctx_alloc_rejects_unknown_device() {
    let bogus = av_buffer_create(vec![0u8; 8], None, None, 0).expect("buf");
    assert!(av_hwframe_ctx_alloc(&bogus).is_none());
}

#[test]
fn hwframe_constraints_free_is_idempotent() {
    let mut c: Option<AVHWFramesConstraints> = None;
    av_hwframe_constraints_free(&mut c);
    assert!(c.is_none());
    let mut c = Some(AVHWFramesConstraints {
        valid_hw_formats: Some(vec![AV_PIX_FMT_GRAY8]),
        valid_sw_formats: None,
        min_width: 0,
        min_height: 0,
        max_width: i32::MAX,
        max_height: i32::MAX,
    });
    av_hwframe_constraints_free(&mut c);
    assert!(c.is_none());
}

// ---------------------------------------------------------------------------
// System ffmpeg discovery (skips when absent), cf. oracle_util_batch21.rs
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
fn ffmpeg_hwaccels_are_known_device_types() {
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let out = Command::new(&ffmpeg)
        .args(["-hide_banner", "-hwaccels"])
        .output()
        .expect("spawn ffmpeg -hwaccels");
    let text = String::from_utf8_lossy(&out.stdout);
    let mut methods = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("Hardware acceleration") {
            continue;
        }
        methods.push(line.to_string());
    }
    assert!(!methods.is_empty(), "ffmpeg -hwaccels listed nothing");
    for method in &methods {
        let id = av_hwdevice_find_type_by_name(method);
        assert_ne!(
            id,
            AV_HWDEVICE_TYPE_NONE,
            "ffmpeg hwaccel {method:?} is not an upstream device type"
        );
        assert_eq!(
            av_hwdevice_get_type_name(id),
            Some(method.as_str()),
            "hwaccel {method:?} round-trip"
        );
    }
    eprintln!("ffmpeg -hwaccels: {methods:?}");
}
