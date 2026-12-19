//! `libavutil/video_hint.c` + `video_hint.h` (release/9.1) port: hints about
//! the regions of a frame that changed since the previous encoded frame.
//!
//! The C allocation is one block holding [`AVVideoHint`] followed by an array
//! of [`AVVideoRect`]. As with `detection_bbox`, this crate models the raw C
//! allocation as an [`AVBuffer`] of the native-endian memory image plus
//! helper accessors.
//!
//! Note: upstream documents `out_size` as optional, but 9.1's
//! `av_video_hint_alloc()` dereferences it unconditionally, so the Rust port
//! takes `&mut usize` (a NULL pointer would be a crash in C).

use std::sync::Arc;

use crate::frame::{
    AVBuffer, AVFrame, AVFrameSideData, av_frame_new_side_data_from_buf, frame_side_data,
};
use crate::mem::av_mallocz;

/// `enum AVVideoHintType` values.
pub mod video_hint_type {
    /// Rectangles delimit the constant (unchanged) areas.
    pub const CONSTANT: i32 = 0;
    /// Rectangles delimit the changed areas.
    pub const CHANGED: i32 = 1;
}

/// `AVVideoRect`: a rectangle in luma pixel coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct AVVideoRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl AVVideoRect {
    /// `sizeof(AVVideoRect)` on this target.
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// Decode from the native-endian C layout.
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let rd = |off: usize| u32::from_ne_bytes(src[off..off + 4].try_into().expect("4 bytes"));
        Some(Self {
            x: rd(std::mem::offset_of!(Self, x)),
            y: rd(std::mem::offset_of!(Self, y)),
            width: rd(std::mem::offset_of!(Self, width)),
            height: rd(std::mem::offset_of!(Self, height)),
        })
    }

    /// Encode into the native-endian C layout.
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        for (off, v) in [
            (std::mem::offset_of!(Self, x), self.x),
            (std::mem::offset_of!(Self, y), self.y),
            (std::mem::offset_of!(Self, width), self.width),
            (std::mem::offset_of!(Self, height), self.height),
        ] {
            dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
        true
    }
}

/// `AVVideoHint`: header of the allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct AVVideoHint {
    /// Number of [`AVVideoRect`] entries (may be 0).
    pub nb_rects: usize,
    /// Offset in bytes from the start of the allocation to the rect array.
    pub rect_offset: usize,
    /// Size in bytes of one [`AVVideoRect`].
    pub rect_size: usize,
    /// `enum AVVideoHintType`.
    pub type_: i32,
}

/// C mirror of `struct TestStruct { AVVideoHint hint; AVVideoRect rect; }`
/// used to derive `offsetof(struct TestStruct, rect)` without `unsafe`.
#[repr(C)]
struct VideoHintLayout {
    hint: AVVideoHint,
    rect: AVVideoRect,
}

impl AVVideoHint {
    /// `sizeof(AVVideoHint)` on this target.
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// `offsetof(struct TestStruct, rect)`: where the rect array starts.
    #[must_use]
    pub fn rect_offset() -> usize {
        std::mem::offset_of!(VideoHintLayout, rect)
    }

    /// Decode from the native-endian C layout.
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let rd = |off: usize| {
            usize::from_ne_bytes(
                src[off..off + std::mem::size_of::<usize>()]
                    .try_into()
                    .expect("usize bytes"),
            )
        };
        Some(Self {
            nb_rects: rd(std::mem::offset_of!(Self, nb_rects)),
            rect_offset: rd(std::mem::offset_of!(Self, rect_offset)),
            rect_size: rd(std::mem::offset_of!(Self, rect_size)),
            type_: i32::from_ne_bytes(
                src[std::mem::offset_of!(Self, type_)..][..4]
                    .try_into()
                    .expect("4 bytes"),
            ),
        })
    }

    /// Encode into the native-endian C layout.
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        for (off, v) in [
            (std::mem::offset_of!(Self, nb_rects), self.nb_rects),
            (std::mem::offset_of!(Self, rect_offset), self.rect_offset),
            (std::mem::offset_of!(Self, rect_size), self.rect_size),
        ] {
            dst[off..off + std::mem::size_of::<usize>()].copy_from_slice(&v.to_ne_bytes());
        }
        let off = std::mem::offset_of!(Self, type_);
        dst[off..off + 4].copy_from_slice(&self.type_.to_ne_bytes());
        true
    }
}

/// `av_video_hint_alloc()`: allocate the hint plus `nb_rects` zeroed
/// [`AVVideoRect`]. `out_size` receives 0 on failure, the byte size on
/// success (upstream always writes through the pointer).
#[must_use]
pub fn av_video_hint_alloc(nb_rects: usize, out_size: &mut usize) -> Option<AVBuffer> {
    let rect_offset = AVVideoHint::rect_offset();
    let rect_size = AVVideoRect::SIZE;
    *out_size = 0;
    if nb_rects > (usize::MAX - rect_offset) / rect_size {
        return None;
    }
    let size = rect_offset + rect_size * nb_rects;

    let mut data = av_mallocz(size)?;
    let hint = AVVideoHint {
        nb_rects,
        rect_offset,
        rect_size,
        type_: video_hint_type::CONSTANT,
    };
    hint.write_to(&mut data);
    *out_size = size;
    Some(AVBuffer::from_arc(Arc::new(data)))
}

/// Read the [`AVVideoHint`] header stored at the start of an allocation made
/// by [`av_video_hint_alloc`].
#[must_use]
pub fn av_video_hint_header(data: &[u8]) -> Option<AVVideoHint> {
    AVVideoHint::from_bytes(data)
}

/// Write the header back into an allocation made by [`av_video_hint_alloc`].
pub fn av_set_video_hint_header(data: &mut [u8], hint: &AVVideoHint) -> bool {
    hint.write_to(data)
}

/// `av_video_hint_get_rect()`: the `idx`-th rectangle. Unlike the C inline
/// this is bounds-checked.
#[must_use]
pub fn av_video_hint_get_rect(data: &[u8], idx: usize) -> Option<AVVideoRect> {
    let hint = AVVideoHint::from_bytes(data)?;
    if idx >= hint.nb_rects {
        return None;
    }
    let offset = hint
        .rect_offset
        .checked_add(idx.checked_mul(hint.rect_size)?)?;
    let end = offset.checked_add(hint.rect_size)?;
    if end > data.len() || hint.rect_size < AVVideoRect::SIZE {
        return None;
    }
    AVVideoRect::from_bytes(&data[offset..end])
}

/// Write rectangle `idx` back into the allocation.
pub fn av_set_video_hint_rect(data: &mut [u8], idx: usize, rect: &AVVideoRect) -> bool {
    let Some(hint) = AVVideoHint::from_bytes(data) else {
        return false;
    };
    if idx >= hint.nb_rects {
        return false;
    }
    let Some(offset) = hint
        .rect_offset
        .checked_add(idx.saturating_mul(hint.rect_size))
    else {
        return false;
    };
    let end = offset.saturating_add(hint.rect_size);
    if end > data.len() || hint.rect_size < AVVideoRect::SIZE {
        return false;
    }
    rect.write_to(&mut data[offset..end])
}

/// `av_video_hint_create_side_data()`: attach a fresh allocation to `frame`
/// as `AV_FRAME_DATA_VIDEO_HINT`.
pub fn av_video_hint_create_side_data(
    frame: &mut AVFrame,
    nb_rects: usize,
) -> Option<&mut AVFrameSideData> {
    let mut size = 0;
    let buf = av_video_hint_alloc(nb_rects, &mut size)?;
    av_frame_new_side_data_from_buf(frame, frame_side_data::VIDEO_HINT, buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout() {
        if std::mem::size_of::<usize>() == 8 {
            assert_eq!(AVVideoHint::SIZE, 32);
            assert_eq!(AVVideoHint::rect_offset(), 32);
        }
        assert_eq!(AVVideoRect::SIZE, 16);
        let mut size = 0;
        let buf = av_video_hint_alloc(3, &mut size).unwrap();
        assert_eq!(size, 32 + 3 * 16);
        assert_eq!(buf.len(), size);
        let hint = av_video_hint_header(buf.as_slice()).unwrap();
        assert_eq!(hint.nb_rects, 3);
        assert_eq!(hint.rect_size, 16);
        assert_eq!(hint.type_, video_hint_type::CONSTANT);
        assert_eq!(
            av_video_hint_get_rect(buf.as_slice(), 2),
            Some(AVVideoRect::default())
        );
        assert!(av_video_hint_get_rect(buf.as_slice(), 3).is_none());
    }
}
