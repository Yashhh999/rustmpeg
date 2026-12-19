//! `libavutil/stereo3d.c` + `stereo3d.h` (release/9.1) port: stereoscopic 3D
//! metadata attached to frames.
//!
//! API mapping vs the C header:
//! * The three enums are `i32` constant modules ([`stereo3d_type`],
//!   [`stereo3d_view`], [`primary_eye`]) so their values match the C `enum`s
//!   exactly.
//! * [`AVStereo3D`] is a `#[repr(C)]` struct with the exact C field order and
//!   types; [`AVStereo3D::SIZE`] is the C `sizeof` (36 on the x86-64 oracle).
//! * `av_stereo3d_alloc()`/`av_stereo3d_alloc_size()` return
//!   `Option<AVStereo3D>` (C NULL); `size` is `Option<&mut usize>` and is set
//!   to 0 when the modelled `av_mallocz` fails.
//! * `av_stereo3d_create_side_data()` returns the created
//!   [`AVFrameSideData`] (C returns a pointer to its payload; the payload
//!   bytes are reached through `side_data.buf`).
//! * The `type_name`/`from_name` helpers return `&'static str`/`i32` exactly
//!   like C (`"unknown"` and -1 for out-of-range/unknown input).

use crate::frame::{AVFrame, AVFrameSideData, av_frame_new_side_data, frame_side_data};
use crate::mem::av_max_alloc_get;
use crate::rational::AVRational;

/// `enum AVStereo3DType` (stereo3d.h).
pub mod stereo3d_type {
    /// Video is not stereoscopic (and metadata has to be there).
    pub const AV_STEREO3D_2D: i32 = 0;
    /// Views are next to each other.
    pub const AV_STEREO3D_SIDEBYSIDE: i32 = 1;
    /// Views are on top of each other.
    pub const AV_STEREO3D_TOPBOTTOM: i32 = 2;
    /// Views are alternated temporally.
    pub const AV_STEREO3D_FRAMESEQUENCE: i32 = 3;
    /// Views are packed in a checkerboard-like structure per pixel.
    pub const AV_STEREO3D_CHECKERBOARD: i32 = 4;
    /// Views are next to each other, but when upscaling apply a checkerboard
    /// pattern.
    pub const AV_STEREO3D_SIDEBYSIDE_QUINCUNX: i32 = 5;
    /// Views are packed per line, as if interlaced.
    pub const AV_STEREO3D_LINES: i32 = 6;
    /// Views are packed per column.
    pub const AV_STEREO3D_COLUMNS: i32 = 7;
    /// Video is stereoscopic but the packing is unspecified.
    pub const AV_STEREO3D_UNSPEC: i32 = 8;
}

/// `enum AVStereo3DView` (stereo3d.h).
pub mod stereo3d_view {
    /// Frame contains two packed views.
    pub const AV_STEREO3D_VIEW_PACKED: i32 = 0;
    /// Frame contains only the left view.
    pub const AV_STEREO3D_VIEW_LEFT: i32 = 1;
    /// Frame contains only the right view.
    pub const AV_STEREO3D_VIEW_RIGHT: i32 = 2;
    /// Content is unspecified.
    pub const AV_STEREO3D_VIEW_UNSPEC: i32 = 3;
}

/// `enum AVStereo3DPrimaryEye` (stereo3d.h).
pub mod primary_eye {
    /// Neither eye.
    pub const AV_PRIMARY_EYE_NONE: i32 = 0;
    /// Left eye.
    pub const AV_PRIMARY_EYE_LEFT: i32 = 1;
    /// Right eye.
    pub const AV_PRIMARY_EYE_RIGHT: i32 = 2;
}

/// `AV_STEREO3D_FLAG_INVERT`: inverted views, Right/Bottom represents the
/// left view.
pub const AV_STEREO3D_FLAG_INVERT: i32 = 1 << 0;

/// `AVStereo3D` (stereo3d.h): how two views are packed inside one surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AVStereo3D {
    /// `enum AVStereo3DType`: how views are packed within the video.
    pub type_: i32,
    /// Additional information about the frame packing.
    pub flags: i32,
    /// `enum AVStereo3DView`: which views are packed.
    pub view: i32,
    /// `enum AVStereo3DPrimaryEye`: primary eye when rendering in 2D.
    pub primary_eye: i32,
    /// Distance between the lens centres, in micrometers. Zero if unset.
    pub baseline: u32,
    /// Relative shift of the left/right images (zero parallax plane),
    /// range -1.0 to 1.0. Zero if unset.
    pub horizontal_disparity_adjustment: AVRational,
    /// Horizontal field of view, in degrees. Zero if unset.
    pub horizontal_field_of_view: AVRational,
}

/// `sizeof(AVStereo3D)` on the oracle (x86-64).
pub const AVSTEREO3D_SIZE: usize = std::mem::size_of::<AVStereo3D>();

impl AVStereo3D {
    /// `sizeof(AVStereo3D)`.
    pub const SIZE: usize = AVSTEREO3D_SIZE;

    /// Decode a side-data payload (native endian, exact C layout). Returns
    /// `None` when the buffer is shorter than [`Self::SIZE`].
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let i32_at = |o: usize| i32::from_ne_bytes(src[o..o + 4].try_into().expect("4 bytes"));
        let u32_at = |o: usize| u32::from_ne_bytes(src[o..o + 4].try_into().expect("4 bytes"));
        let q_at = |o: usize| {
            AVRational::new(
                i32::from_ne_bytes(src[o..o + 4].try_into().expect("4 bytes")),
                i32::from_ne_bytes(src[o + 4..o + 8].try_into().expect("4 bytes")),
            )
        };
        Some(Self {
            type_: i32_at(std::mem::offset_of!(Self, type_)),
            flags: i32_at(std::mem::offset_of!(Self, flags)),
            view: i32_at(std::mem::offset_of!(Self, view)),
            primary_eye: i32_at(std::mem::offset_of!(Self, primary_eye)),
            baseline: u32_at(std::mem::offset_of!(Self, baseline)),
            horizontal_disparity_adjustment: q_at(std::mem::offset_of!(
                Self,
                horizontal_disparity_adjustment
            )),
            horizontal_field_of_view: q_at(std::mem::offset_of!(Self, horizontal_field_of_view)),
        })
    }

    /// Encode into a side-data payload (native endian, exact C layout).
    /// Returns `false` when `dst` is shorter than [`Self::SIZE`].
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        fn put_i32(dst: &mut [u8], o: usize, v: i32) {
            dst[o..o + 4].copy_from_slice(&v.to_ne_bytes());
        }
        fn put_u32(dst: &mut [u8], o: usize, v: u32) {
            dst[o..o + 4].copy_from_slice(&v.to_ne_bytes());
        }
        fn put_q(dst: &mut [u8], o: usize, q: AVRational) {
            dst[o..o + 4].copy_from_slice(&q.num.to_ne_bytes());
            dst[o + 4..o + 8].copy_from_slice(&q.den.to_ne_bytes());
        }
        put_i32(dst, std::mem::offset_of!(Self, type_), self.type_);
        put_i32(dst, std::mem::offset_of!(Self, flags), self.flags);
        put_i32(dst, std::mem::offset_of!(Self, view), self.view);
        put_i32(
            dst,
            std::mem::offset_of!(Self, primary_eye),
            self.primary_eye,
        );
        put_u32(dst, std::mem::offset_of!(Self, baseline), self.baseline);
        put_q(
            dst,
            std::mem::offset_of!(Self, horizontal_disparity_adjustment),
            self.horizontal_disparity_adjustment,
        );
        put_q(
            dst,
            std::mem::offset_of!(Self, horizontal_field_of_view),
            self.horizontal_field_of_view,
        );
        true
    }

    /// Convenience: [`Self::write_to`] into a fresh [`Self::SIZE`]-byte buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; Self::SIZE];
        assert!(self.write_to(&mut out));
        out
    }
}

impl Default for AVStereo3D {
    /// `get_defaults()` on top of the zeroed `av_mallocz` allocation: only the
    /// two rationals are set, to `{ 0, 1 }`.
    fn default() -> Self {
        Self {
            type_: 0,
            flags: 0,
            view: 0,
            primary_eye: 0,
            baseline: 0,
            horizontal_disparity_adjustment: AVRational::new(0, 1),
            horizontal_field_of_view: AVRational::new(0, 1),
        }
    }
}

/// `av_stereo3d_alloc()`.
#[must_use]
pub fn av_stereo3d_alloc() -> Option<AVStereo3D> {
    av_stereo3d_alloc_size(None)
}

/// `av_stereo3d_alloc_size()`: allocate with default values. `size`, when
/// given, receives `sizeof(AVStereo3D)` on success and 0 when the modelled
/// `av_mallocz` fails (`av_max_alloc` limit).
pub fn av_stereo3d_alloc_size(size: Option<&mut usize>) -> Option<AVStereo3D> {
    let ok = av_max_alloc_get() >= AVSTEREO3D_SIZE;
    if let Some(size) = size {
        *size = if ok { AVSTEREO3D_SIZE } else { 0 };
    }
    if !ok {
        return None;
    }
    Some(AVStereo3D::default())
}

/// `av_stereo3d_create_side_data()`: add an `AV_FRAME_DATA_STEREO3D` side data
/// entry of `sizeof(AVStereo3D)` zeroed bytes to `frame`, set the defaults and
/// return the created entry.
pub fn av_stereo3d_create_side_data(frame: &mut AVFrame) -> Option<&mut AVFrameSideData> {
    if av_max_alloc_get() < AVSTEREO3D_SIZE {
        return None;
    }
    let side_data = av_frame_new_side_data(frame, frame_side_data::STEREO3D, AVSTEREO3D_SIZE)?;
    // C: memset(side_data->data, 0, sizeof(AVStereo3D)); get_defaults(...).
    AVStereo3D::default().write_to(side_data.buf.make_mut());
    Some(side_data)
}

/// `stereo3d_type_names[]` (stereo3d.c), indexed by `AVStereo3DType`.
const STEREO3D_TYPE_NAMES: [&str; 9] = [
    "2D",
    "side by side",
    "top and bottom",
    "frame alternate",
    "checkerboard",
    "side by side (quincunx subsampling)",
    "interleaved lines",
    "interleaved columns",
    "unspecified",
];

/// `stereo3d_view_names[]` (stereo3d.c), indexed by `AVStereo3DView`.
const STEREO3D_VIEW_NAMES: [&str; 4] = ["packed", "left", "right", "unspecified"];

/// `stereo3d_primary_eye_names[]` (stereo3d.c), indexed by
/// `AVStereo3DPrimaryEye`.
const STEREO3D_PRIMARY_EYE_NAMES: [&str; 3] = ["none", "left", "right"];

/// `av_stereo3d_type_name()`.
#[must_use]
pub fn av_stereo3d_type_name(type_: u32) -> &'static str {
    STEREO3D_TYPE_NAMES
        .get(type_ as usize)
        .copied()
        .unwrap_or("unknown")
}

/// `av_stereo3d_from_name()`: enum value, or -1 when not found.
#[must_use]
pub fn av_stereo3d_from_name(name: &str) -> i32 {
    match STEREO3D_TYPE_NAMES.iter().position(|n| *n == name) {
        Some(i) => i as i32,
        None => -1,
    }
}

/// `av_stereo3d_view_name()`.
#[must_use]
pub fn av_stereo3d_view_name(view: u32) -> &'static str {
    STEREO3D_VIEW_NAMES
        .get(view as usize)
        .copied()
        .unwrap_or("unknown")
}

/// `av_stereo3d_view_from_name()`: enum value, or -1 when not found.
#[must_use]
pub fn av_stereo3d_view_from_name(name: &str) -> i32 {
    match STEREO3D_VIEW_NAMES.iter().position(|n| *n == name) {
        Some(i) => i as i32,
        None => -1,
    }
}

/// `av_stereo3d_primary_eye_name()`.
#[must_use]
pub fn av_stereo3d_primary_eye_name(eye: u32) -> &'static str {
    STEREO3D_PRIMARY_EYE_NAMES
        .get(eye as usize)
        .copied()
        .unwrap_or("unknown")
}

/// `av_stereo3d_primary_eye_from_name()`: enum value, or -1 when not found.
#[must_use]
pub fn av_stereo3d_primary_eye_from_name(name: &str) -> i32 {
    match STEREO3D_PRIMARY_EYE_NAMES.iter().position(|n| *n == name) {
        Some(i) => i as i32,
        None => -1,
    }
}
