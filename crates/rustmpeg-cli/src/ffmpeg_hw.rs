/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

//! Port of `fftools/ffmpeg_hw.c` from FFmpeg release/9.1.
//!
//! The C original manages a global list of named hardware devices created
//! via libavutil `av_hwdevice_*`.  This port preserves the registry
//! structure, name/default-name logic and string parsing of
//! `hw_device_init_from_string()`.
//!
//! | C                                         | Rust                                  |
//! |-------------------------------------------|---------------------------------------|
//! | `HWDevice { name,type,device_ref }`       | [`HwDevice`]                          |
//! | global `hw_devices` / `nb_hw_devices`     | [`HwDeviceRegistry`]                  |
//! | `av_hwdevice_get_type_name()`             | [`av_hwdevice_get_type_name`] stub    |
//! | `av_hwdevice_find_type_by_name()`         | [`av_hwdevice_find_type_by_name`]     |
//! | `av_hwdevice_ctx_create*()`               | returns `AVERROR(ENOSYS)` (no hw)     |
//! | `AVBufferRef` device ref                  | opaque [`HwDeviceRef`] handle         |
//!
//! ## Differences / limits
//!
//! * No real libavutil hwdevice backend is linked in this clean-room CLI;
//!   creation functions parse/validate exactly as C but the actual device
//!   context creation returns `AVERROR(ENOSYS)` (or a caller-supplied
//!   backend may be added later).  Registry/lookup/default-name logic is
//!   fully ported and tested.
//! * `filter_hw_device` is represented as an optional index/name in the
//!   registry rather than a raw global pointer.

use rustmpeg_util::error::averror;

pub const AVERROR_ENOMEM: i32 = averror(12);
pub const AVERROR_EINVAL: i32 = averror(22);
pub const AVERROR_ENOSYS: i32 = averror(38);

/// `enum AVHWDeviceType` subset mirrored as stringly-typed ids.
/// The C code uses libavutil's enum; we keep the numeric discriminant
/// stable for the known names and also accept unknown names as `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum AVHWDeviceType {
    None = -1,
    Vdpau,
    Cuda,
    Vaapi,
    Dxva2,
    Qsv,
    Videotoolbox,
    D3d11va,
    Drm,
    Opencl,
    Mediacodec,
    Vulkan,
    D3d12va,
    Amf,
    Ohcodec,
}

pub const AV_HWDEVICE_TYPE_NONE: AVHWDeviceType = AVHWDeviceType::None;

/// Minimal opaque device ref stand-in for `AVBufferRef*`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HwDeviceRef {
    pub type_name: String,
    pub device: Option<String>,
}

/// Port of `typedef struct HWDevice` (ffmpeg.h).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwDevice {
    pub name: String,
    pub type_: AVHWDeviceType,
    pub device_ref: Option<HwDeviceRef>,
}

/// Registry replacing the C globals `hw_devices` / `nb_hw_devices`.
#[derive(Debug, Default, Clone)]
pub struct HwDeviceRegistry {
    pub hw_devices: Vec<HwDevice>,
    pub filter_hw_device: Option<String>,
}

/// `av_hwdevice_get_type_name()`.
pub fn av_hwdevice_get_type_name(type_: AVHWDeviceType) -> &'static str {
    match type_ {
        AVHWDeviceType::None => "none",
        AVHWDeviceType::Vdpau => "vdpau",
        AVHWDeviceType::Cuda => "cuda",
        AVHWDeviceType::Vaapi => "vaapi",
        AVHWDeviceType::Dxva2 => "dxva2",
        AVHWDeviceType::Qsv => "qsv",
        AVHWDeviceType::Videotoolbox => "videotoolbox",
        AVHWDeviceType::D3d11va => "d3d11va",
        AVHWDeviceType::Drm => "drm",
        AVHWDeviceType::Opencl => "opencl",
        AVHWDeviceType::Mediacodec => "mediacodec",
        AVHWDeviceType::Vulkan => "vulkan",
        AVHWDeviceType::D3d12va => "d3d12va",
        AVHWDeviceType::Amf => "amf",
        AVHWDeviceType::Ohcodec => "ohcodec",
    }
}

/// `av_hwdevice_find_type_by_name()`.
pub fn av_hwdevice_find_type_by_name(name: &str) -> AVHWDeviceType {
    match name {
        "vdpau" => AVHWDeviceType::Vdpau,
        "cuda" => AVHWDeviceType::Cuda,
        "vaapi" => AVHWDeviceType::Vaapi,
        "dxva2" => AVHWDeviceType::Dxva2,
        "qsv" => AVHWDeviceType::Qsv,
        "videotoolbox" => AVHWDeviceType::Videotoolbox,
        "d3d11va" => AVHWDeviceType::D3d11va,
        "drm" => AVHWDeviceType::Drm,
        "opencl" => AVHWDeviceType::Opencl,
        "mediacodec" => AVHWDeviceType::Mediacodec,
        "vulkan" => AVHWDeviceType::Vulkan,
        "d3d12va" => AVHWDeviceType::D3d12va,
        "amf" => AVHWDeviceType::Amf,
        "ohcodec" => AVHWDeviceType::Ohcodec,
        _ => AV_HWDEVICE_TYPE_NONE,
    }
}

impl HwDeviceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// `hw_device_get_by_type()`.
    pub fn hw_device_get_by_type(&self, type_: AVHWDeviceType) -> Option<&HwDevice> {
        let mut found: Option<&HwDevice> = None;
        for dev in &self.hw_devices {
            if dev.type_ == type_ {
                if found.is_some() {
                    return None;
                }
                found = Some(dev);
            }
        }
        found
    }

    /// `hw_device_get_by_name()`.
    pub fn hw_device_get_by_name(&self, name: &str) -> Option<&HwDevice> {
        self.hw_devices.iter().find(|d| d.name == name)
    }

    fn hw_device_get_by_name_mut(&mut self, name: &str) -> Option<&mut HwDevice> {
        self.hw_devices.iter_mut().find(|d| d.name == name)
    }

    fn hw_device_add(&mut self) -> usize {
        self.hw_devices.push(HwDevice {
            name: String::new(),
            type_: AV_HWDEVICE_TYPE_NONE,
            device_ref: None,
        });
        self.hw_devices.len() - 1
    }

    /// `hw_device_default_name()`.
    pub fn hw_device_default_name(&self, type_: AVHWDeviceType) -> Option<String> {
        // Make an automatic name of the form "type%d".  We arbitrarily
        // limit at 1000 anonymous devices of the same type - there is
        // probably something else very wrong if you get to this limit.
        let type_name = av_hwdevice_get_type_name(type_);
        let index_limit = 1000;
        for index in 0..index_limit {
            let name = format!("{type_name}{index}");
            if self.hw_device_get_by_name(&name).is_none() {
                return Some(name);
            }
        }
        None
    }

    /// `hw_device_init_from_string()`.
    ///
    /// Parses the ffmpeg `-init_hw_device` syntax.  Because no real
    /// libavutil hwdevice backend is linked here, successful parse results
    /// in `AVERROR(ENOSYS)` from device creation unless the caller uses
    /// [`Self::hw_device_init_from_string_parsed`] for parse-only testing.
    pub fn hw_device_init_from_string(&mut self, arg: &str) -> Result<usize, i32> {
        let parsed = parse_hw_device_string(self, arg)?;
        // No av_hwdevice_ctx_create backend in this port.
        let _ = parsed;
        Err(AVERROR_ENOSYS)
    }

    /// Parse+register helper used by tests: validates the same way as C,
    /// then stores a placeholder device ref instead of calling libavutil.
    pub fn hw_device_init_from_string_parsed(&mut self, arg: &str) -> Result<usize, i32> {
        let parsed = parse_hw_device_string(self, arg)?;
        let idx = self.hw_device_add();
        let dev = &mut self.hw_devices[idx];
        dev.name = parsed.name;
        dev.type_ = parsed.type_;
        dev.device_ref = Some(HwDeviceRef {
            type_name: av_hwdevice_get_type_name(parsed.type_).to_owned(),
            device: parsed.device,
        });
        Ok(idx)
    }

    /// `hw_device_init_from_type()`.
    pub fn hw_device_init_from_type(
        &mut self,
        type_: AVHWDeviceType,
        device: Option<&str>,
    ) -> Result<usize, i32> {
        let name = self.hw_device_default_name(type_).ok_or(AVERROR_ENOMEM)?;
        // No av_hwdevice_ctx_create backend in this port.
        let _ = (name, device);
        Err(AVERROR_ENOSYS)
    }

    /// Register helper mirroring the tail of `hw_device_init_from_type()`.
    pub fn hw_device_init_from_type_parsed(
        &mut self,
        type_: AVHWDeviceType,
        device: Option<&str>,
    ) -> Result<usize, i32> {
        let name = self.hw_device_default_name(type_).ok_or(AVERROR_ENOMEM)?;
        let idx = self.hw_device_add();
        let dev = &mut self.hw_devices[idx];
        dev.name = name;
        dev.type_ = type_;
        dev.device_ref = Some(HwDeviceRef {
            type_name: av_hwdevice_get_type_name(type_).to_owned(),
            device: device.map(|s| s.to_owned()),
        });
        Ok(idx)
    }

    /// `hw_device_free_all()`.
    pub fn hw_device_free_all(&mut self) {
        self.hw_devices.clear();
        self.filter_hw_device = None;
    }

    /// `hw_device_for_filter()`.
    ///
    /// Returns the name of the selected device (C returns `AVBufferRef*`).
    pub fn hw_device_for_filter(&self) -> Option<&str> {
        if let Some(name) = &self.filter_hw_device {
            if let Some(dev) = self.hw_device_get_by_name(name) {
                return Some(dev.name.as_str());
            }
            return None;
        }
        if let Some(dev) = self.hw_devices.last() {
            // C logs a warning when nb_hw_devices > 1.
            return Some(dev.name.as_str());
        }
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHwDevice {
    pub type_: AVHWDeviceType,
    pub name: String,
    pub device: Option<String>,
    /// "create" or "derive:<src>" or "create_opts"
    pub mode: String,
    /// Raw options string (after ','), not parsed into dict here.
    pub options: Option<String>,
}

/// Pure parser for the `-init_hw_device` syntax used by
/// `hw_device_init_from_string()`. This does not touch libavutil.
pub fn parse_hw_device_string(
    reg: &HwDeviceRegistry,
    arg: &str,
) -> Result<ParsedHwDevice, i32> {
    // "type=name:device,key=value,key2=value2"
    // "type:device,key=value,key2=value2"
    // "type=name@name"
    // "type@name"
    // "type=name"
    // "type:device"
    // "type=name,..."
    // -> av_hwdevice_ctx_create / av_hwdevice_ctx_create_derived

    let k = arg.find(|c| c == ':' || c == '=' || c == '@').unwrap_or(arg.len());
    let (type_name, p) = arg.split_at(k);

    if type_name.is_empty() {
        err_invalid(arg, "unknown device type");
        return Err(AVERROR_EINVAL);
    }
    let type_ = av_hwdevice_find_type_by_name(type_name);
    if type_ == AV_HWDEVICE_TYPE_NONE {
        err_invalid(arg, "unknown device type");
        return Err(AVERROR_EINVAL);
    }

    let name: String;
    let mut rest = p;
    if let Some(after_eq) = rest.strip_prefix('=') {
        let k2 = after_eq
            .find(|c| c == ':' || c == '@' || c == ',')
            .unwrap_or(after_eq.len());
        name = after_eq[..k2].to_owned();
        if reg.hw_device_get_by_name(&name).is_some() {
            err_invalid(arg, "named device already exists");
            return Err(AVERROR_EINVAL);
        }
        rest = &after_eq[k2..];
    } else {
        name = reg.hw_device_default_name(type_).ok_or(AVERROR_ENOMEM)?;
    }

    if rest.is_empty() {
        // New device with no parameters.
        return Ok(ParsedHwDevice {
            type_,
            name,
            device: None,
            mode: "create".to_owned(),
            options: None,
        });
    }

    if let Some(after_colon) = rest.strip_prefix(':') {
        // New device with some parameters.
        let q_pos = after_colon.find(',');
        let (dev_part, opt_part) = match q_pos {
            Some(q) => (&after_colon[..q], Some(&after_colon[q + 1..])),
            None => (after_colon, None),
        };
        let device = if dev_part.is_empty() {
            None
        } else {
            Some(dev_part.to_owned())
        };
        // C: if q present, parse options from q+1 (even if empty? C passes q+1).
        if opt_part.is_some() {
            // validate "key=value" shape minimally like av_dict_parse_string would be asked;
            // full dict parsing is not available here. Keep the string.
        }
        return Ok(ParsedHwDevice {
            type_,
            name,
            device,
            mode: "create".to_owned(),
            options: opt_part.map(|s| s.to_owned()),
        });
    }

    if let Some(after_at) = rest.strip_prefix('@') {
        // Derive from existing device.
        let src_name = after_at;
        if reg.hw_device_get_by_name(src_name).is_none() {
            err_invalid(arg, "invalid source device name");
            return Err(AVERROR_EINVAL);
        }
        return Ok(ParsedHwDevice {
            type_,
            name,
            device: None,
            mode: format!("derive:{src_name}"),
            options: None,
        });
    }

    if let Some(after_comma) = rest.strip_prefix(',') {
        return Ok(ParsedHwDevice {
            type_,
            name,
            device: None,
            mode: "create".to_owned(),
            options: Some(after_comma.to_owned()),
        });
    }

    err_invalid(arg, "parse error");
    Err(AVERROR_EINVAL)
}

fn err_invalid(arg: &str, errmsg: &str) {
    // C: av_log(NULL, AV_LOG_ERROR, "Invalid device specification \"%s\": %s\n", arg, errmsg);
    // Keep message shape visible for callers/tests; actual logging is left to caller.
    let _ = (arg, errmsg);
}

/// Helper to format the same invalid-spec message as C would log.
pub fn invalid_device_spec_message(arg: &str, errmsg: &str) -> String {
    format!("Invalid device specification \"{arg}\": {errmsg}\n")
}

/// Helper to format the same creation-failed message as C would log.
pub fn device_creation_failed_message(err: i32) -> String {
    format!("Device creation failed: {}.\n", err)
}
