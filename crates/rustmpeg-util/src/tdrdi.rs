//! `libavutil/tdrdi.c` + `tdrdi.h` (release/9.1) port: 3D Reference Displays
//! Information (H.265 G.14.3.2.3).
//!
//! API mapping vs the C header:
//! * [`AV3DReferenceDisplaysInfo`] / [`AV3DReferenceDisplay`] are
//!   `#[repr(C)]` structs with the exact C field order and types, so their
//!   sizes/offsets match the x86-64 oracle (24 / 12 bytes, entries at 24).
//! * `av_tdrdi_alloc()` returns the zeroed allocation as an [`AVBuffer`] (C
//!   returns `AV3DReferenceDisplaysInfo *` into it); the header and each
//!   display are decoded/encoded with `from_bytes` / `write_to`.
//! * `av_tdrdi_get_display()` is bounds-checked (`Option`) where C only has
//!   `av_assert0`.

use std::sync::Arc;

use crate::frame::AVBuffer;
use crate::mem::av_mallocz;

/// `AV_TDRDI_MAX_NUM_REF_DISPLAY`.
pub const AV_TDRDI_MAX_NUM_REF_DISPLAY: u32 = 32;

/// `AV3DReferenceDisplaysInfo` (tdrdi.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AV3DReferenceDisplaysInfo {
    /// Exponent of the maximum truncation error for the reference display
    /// width: `2^-prec_ref_display_width`.
    pub prec_ref_display_width: u8,
    /// Whether reference viewing distance is signalled.
    pub ref_viewing_distance_flag: u8,
    /// Exponent of the maximum truncation error for the reference viewing
    /// distance (0..31).
    pub prec_ref_viewing_dist: u8,
    /// Number of reference displays (C allows 1..32; the allocator does not
    /// clamp it).
    pub num_ref_displays: u8,
    /// Offset in bytes from the start of this struct to the display array.
    pub entries_offset: usize,
    /// Size of one display entry in bytes; may exceed
    /// `sizeof(AV3DReferenceDisplay)`.
    pub entry_size: usize,
}

impl Default for AV3DReferenceDisplaysInfo {
    /// Zeroed, like the C `av_mallocz()` allocation.
    fn default() -> Self {
        Self {
            prec_ref_display_width: 0,
            ref_viewing_distance_flag: 0,
            prec_ref_viewing_dist: 0,
            num_ref_displays: 0,
            entries_offset: 0,
            entry_size: 0,
        }
    }
}

/// `AV3DReferenceDisplay` (tdrdi.h): one reference display's stereo pair and
/// display/viewing-distance parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AV3DReferenceDisplay {
    /// ViewId of the left view of the stereo pair.
    pub left_view_id: u16,
    /// ViewId of the right view of the stereo pair.
    pub right_view_id: u16,
    /// Exponent of the reference display width.
    pub exponent_ref_display_width: u8,
    /// Mantissa of the reference display width.
    pub mantissa_ref_display_width: u8,
    /// Exponent of the reference viewing distance.
    pub exponent_ref_viewing_distance: u8,
    /// Mantissa of the reference viewing distance.
    pub mantissa_ref_viewing_distance: u8,
    /// Whether the additional horizontal shift is present.
    pub additional_shift_present_flag: u8,
    /// Recommended additional horizontal shift for the stereo pair.
    pub num_sample_shift: i16,
}

/// The anonymous `struct TestStruct` in `av_tdrdi_alloc()`: the header is
/// followed by the display array, so `offsetof(..., b)` is where entries
/// start.
#[repr(C)]
struct TdrdiContext {
    info: AV3DReferenceDisplaysInfo,
    display: AV3DReferenceDisplay,
}

fn get_u8(src: &[u8], o: usize) -> u8 {
    src[o]
}

fn put_u8(dst: &mut [u8], o: usize, v: u8) {
    dst[o] = v;
}

fn get_u16(src: &[u8], o: usize) -> u16 {
    u16::from_ne_bytes(src[o..o + 2].try_into().expect("2 bytes"))
}

fn put_u16(dst: &mut [u8], o: usize, v: u16) {
    dst[o..o + 2].copy_from_slice(&v.to_ne_bytes());
}

fn get_i16(src: &[u8], o: usize) -> i16 {
    i16::from_ne_bytes(src[o..o + 2].try_into().expect("2 bytes"))
}

fn put_i16(dst: &mut [u8], o: usize, v: i16) {
    dst[o..o + 2].copy_from_slice(&v.to_ne_bytes());
}

fn get_usize(src: &[u8], o: usize) -> usize {
    usize::from_ne_bytes(
        src[o..o + std::mem::size_of::<usize>()]
            .try_into()
            .expect("usize bytes"),
    )
}

fn put_usize(dst: &mut [u8], o: usize, v: usize) {
    dst[o..o + std::mem::size_of::<usize>()].copy_from_slice(&v.to_ne_bytes());
}

impl AV3DReferenceDisplaysInfo {
    /// `sizeof(AV3DReferenceDisplaysInfo)`.
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// Decode from the native-endian C layout. `None` when the slice is too
    /// short.
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            prec_ref_display_width: get_u8(src, std::mem::offset_of!(Self, prec_ref_display_width)),
            ref_viewing_distance_flag: get_u8(
                src,
                std::mem::offset_of!(Self, ref_viewing_distance_flag),
            ),
            prec_ref_viewing_dist: get_u8(src, std::mem::offset_of!(Self, prec_ref_viewing_dist)),
            num_ref_displays: get_u8(src, std::mem::offset_of!(Self, num_ref_displays)),
            entries_offset: get_usize(src, std::mem::offset_of!(Self, entries_offset)),
            entry_size: get_usize(src, std::mem::offset_of!(Self, entry_size)),
        })
    }

    /// Encode into the native-endian C layout. `false` when `dst` is too
    /// short.
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        put_u8(
            dst,
            std::mem::offset_of!(Self, prec_ref_display_width),
            self.prec_ref_display_width,
        );
        put_u8(
            dst,
            std::mem::offset_of!(Self, ref_viewing_distance_flag),
            self.ref_viewing_distance_flag,
        );
        put_u8(
            dst,
            std::mem::offset_of!(Self, prec_ref_viewing_dist),
            self.prec_ref_viewing_dist,
        );
        put_u8(
            dst,
            std::mem::offset_of!(Self, num_ref_displays),
            self.num_ref_displays,
        );
        put_usize(
            dst,
            std::mem::offset_of!(Self, entries_offset),
            self.entries_offset,
        );
        put_usize(dst, std::mem::offset_of!(Self, entry_size), self.entry_size);
        true
    }
}

impl AV3DReferenceDisplay {
    /// `sizeof(AV3DReferenceDisplay)`.
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// Decode from the native-endian C layout. `None` when the slice is too
    /// short.
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            left_view_id: get_u16(src, std::mem::offset_of!(Self, left_view_id)),
            right_view_id: get_u16(src, std::mem::offset_of!(Self, right_view_id)),
            exponent_ref_display_width: get_u8(
                src,
                std::mem::offset_of!(Self, exponent_ref_display_width),
            ),
            mantissa_ref_display_width: get_u8(
                src,
                std::mem::offset_of!(Self, mantissa_ref_display_width),
            ),
            exponent_ref_viewing_distance: get_u8(
                src,
                std::mem::offset_of!(Self, exponent_ref_viewing_distance),
            ),
            mantissa_ref_viewing_distance: get_u8(
                src,
                std::mem::offset_of!(Self, mantissa_ref_viewing_distance),
            ),
            additional_shift_present_flag: get_u8(
                src,
                std::mem::offset_of!(Self, additional_shift_present_flag),
            ),
            num_sample_shift: get_i16(src, std::mem::offset_of!(Self, num_sample_shift)),
        })
    }

    /// Encode into the native-endian C layout. `false` when `dst` is too
    /// short.
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        put_u16(
            dst,
            std::mem::offset_of!(Self, left_view_id),
            self.left_view_id,
        );
        put_u16(
            dst,
            std::mem::offset_of!(Self, right_view_id),
            self.right_view_id,
        );
        put_u8(
            dst,
            std::mem::offset_of!(Self, exponent_ref_display_width),
            self.exponent_ref_display_width,
        );
        put_u8(
            dst,
            std::mem::offset_of!(Self, mantissa_ref_display_width),
            self.mantissa_ref_display_width,
        );
        put_u8(
            dst,
            std::mem::offset_of!(Self, exponent_ref_viewing_distance),
            self.exponent_ref_viewing_distance,
        );
        put_u8(
            dst,
            std::mem::offset_of!(Self, mantissa_ref_viewing_distance),
            self.mantissa_ref_viewing_distance,
        );
        put_u8(
            dst,
            std::mem::offset_of!(Self, additional_shift_present_flag),
            self.additional_shift_present_flag,
        );
        put_i16(
            dst,
            std::mem::offset_of!(Self, num_sample_shift),
            self.num_sample_shift,
        );
        true
    }
}

/// `av_tdrdi_alloc()`: allocate a header plus `nb_displays` displays,
/// zero-initialized. Returns the C allocation as an [`AVBuffer`]; `out_size`
/// receives the byte size on success (nothing on failure, like C).
pub fn av_tdrdi_alloc(nb_displays: u32, mut out_size: Option<&mut usize>) -> Option<AVBuffer> {
    let entries_offset = std::mem::offset_of!(TdrdiContext, display);
    let entry_size = std::mem::size_of::<AV3DReferenceDisplay>();
    let mut size = entries_offset;
    if (nb_displays as usize) > (usize::MAX - size) / entry_size {
        return None;
    }
    size += entry_size * nb_displays as usize;

    let mut data = av_mallocz(size)?;
    let info = AV3DReferenceDisplaysInfo {
        prec_ref_display_width: 0,
        ref_viewing_distance_flag: 0,
        prec_ref_viewing_dist: 0,
        num_ref_displays: nb_displays as u8,
        entries_offset,
        entry_size,
    };
    // C assigns through the typed pointer; the zeroed tail (the displays)
    // stays zero.
    info.write_to(&mut data);
    if let Some(size_out) = out_size.as_mut() {
        **size_out = size;
    }
    Some(AVBuffer::from_arc(Arc::new(data)))
}

/// Read the [`AV3DReferenceDisplaysInfo`] stored at the start of an
/// allocation made by [`av_tdrdi_alloc`].
#[must_use]
pub fn av_tdrdi_header(data: &[u8]) -> Option<AV3DReferenceDisplaysInfo> {
    AV3DReferenceDisplaysInfo::from_bytes(data)
}

/// Write the header back into an allocation made by [`av_tdrdi_alloc`].
pub fn av_set_tdrdi_header(data: &mut [u8], info: &AV3DReferenceDisplaysInfo) -> bool {
    info.write_to(data)
}

/// `av_tdrdi_get_display()`: the `idx`-th display. C asserts
/// `idx < num_ref_displays` and does no bounds check; this returns `None`.
#[must_use]
pub fn av_tdrdi_get_display(data: &[u8], idx: u32) -> Option<AV3DReferenceDisplay> {
    let info = av_tdrdi_header(data)?;
    if idx >= u32::from(info.num_ref_displays) {
        return None;
    }
    let offset = info
        .entries_offset
        .checked_add((idx as usize).checked_mul(info.entry_size)?)?;
    let end = offset.checked_add(info.entry_size)?;
    if end > data.len() || info.entry_size < AV3DReferenceDisplay::SIZE {
        return None;
    }
    AV3DReferenceDisplay::from_bytes(&data[offset..end])
}

/// Write display `idx` back into the allocation. `false` when the index or
/// the allocation is out of range.
pub fn av_set_tdrdi_display(data: &mut [u8], idx: u32, display: &AV3DReferenceDisplay) -> bool {
    let Some(info) = av_tdrdi_header(data) else {
        return false;
    };
    if idx >= u32::from(info.num_ref_displays) {
        return false;
    }
    let Some(offset) = info
        .entries_offset
        .checked_add((idx as usize).saturating_mul(info.entry_size))
    else {
        return false;
    };
    let end = offset.saturating_add(info.entry_size);
    if end > data.len() || info.entry_size < AV3DReferenceDisplay::SIZE {
        return false;
    }
    display.write_to(&mut data[offset..end])
}
