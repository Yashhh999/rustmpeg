//! `libavutil/video_enc_params.c` + `video_enc_params.h` (release/9.1) port:
//! per-frame video encoding parameters with an optional array of per-block
//! descriptors.
//!
//! Like the C code the parameters and the block array live in one contiguous
//! allocation. This crate models such C allocations as an [`AVBuffer`] of the
//! native-endian C memory image (the same convention as `detection_bbox`), so
//! the header and the blocks are read and written through the helper
//! functions below.
//!
//! `av_video_enc_params_block()` is a C static inline that only asserts
//! `idx < nb_blocks`; the Rust [`av_video_enc_params_block`] returns `None`
//! instead.

use std::sync::Arc;

use crate::frame::{
    AVBuffer, AVFrame, AVFrameSideData, av_frame_new_side_data_from_buf, frame_side_data,
};
use crate::mem::av_mallocz;

/// `enum AVVideoEncParamsType` values.
pub mod video_enc_params_type {
    pub const NONE: i32 = -1;
    pub const VP9: i32 = 0;
    pub const H264: i32 = 1;
    pub const MPEG2: i32 = 2;
}

/// `AVVideoBlockParams`: per-block encoding information. `sizeof` is not part
/// of the ABI upstream, but `block_size` in the header records it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct AVVideoBlockParams {
    /// Distance in luma pixels from the top-left corner of the visible frame
    /// to the top-left corner of the block (may be negative).
    pub src_x: i32,
    pub src_y: i32,
    /// Width and height of the block in luma pixels.
    pub w: i32,
    pub h: i32,
    /// Difference between this block's final QP and the per-frame value.
    pub delta_qp: i32,
}

fn rd_u32(src: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes(src[off..off + 4].try_into().expect("4 bytes"))
}

fn rd_usize(src: &[u8], off: usize) -> usize {
    usize::from_ne_bytes(
        src[off..off + std::mem::size_of::<usize>()]
            .try_into()
            .expect("usize bytes"),
    )
}

fn rd_i32(src: &[u8], off: usize) -> i32 {
    i32::from_ne_bytes(src[off..off + 4].try_into().expect("4 bytes"))
}

fn wr_u32(dst: &mut [u8], off: usize, v: u32) {
    dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
}

fn wr_usize(dst: &mut [u8], off: usize, v: usize) {
    dst[off..off + std::mem::size_of::<usize>()].copy_from_slice(&v.to_ne_bytes());
}

fn wr_i32(dst: &mut [u8], off: usize, v: i32) {
    dst[off..off + 4].copy_from_slice(&v.to_ne_bytes());
}

impl AVVideoBlockParams {
    /// `sizeof(AVVideoBlockParams)` on this target.
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// Decode from the native-endian C layout.
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            src_x: rd_i32(src, std::mem::offset_of!(Self, src_x)),
            src_y: rd_i32(src, std::mem::offset_of!(Self, src_y)),
            w: rd_i32(src, std::mem::offset_of!(Self, w)),
            h: rd_i32(src, std::mem::offset_of!(Self, h)),
            delta_qp: rd_i32(src, std::mem::offset_of!(Self, delta_qp)),
        })
    }

    /// Encode into the native-endian C layout.
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        wr_i32(dst, std::mem::offset_of!(Self, src_x), self.src_x);
        wr_i32(dst, std::mem::offset_of!(Self, src_y), self.src_y);
        wr_i32(dst, std::mem::offset_of!(Self, w), self.w);
        wr_i32(dst, std::mem::offset_of!(Self, h), self.h);
        wr_i32(dst, std::mem::offset_of!(Self, delta_qp), self.delta_qp);
        true
    }
}

/// `AVVideoEncParams`: per-frame parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct AVVideoEncParams {
    /// Number of blocks in the array (may be 0).
    pub nb_blocks: u32,
    /// Offset in bytes from the start of the allocation to the block array.
    pub blocks_offset: usize,
    /// Size of each block in bytes.
    pub block_size: usize,
    /// `enum AVVideoEncParamsType`.
    pub type_: i32,
    /// Base quantisation parameter for the frame.
    pub qp: i32,
    /// QP offset per plane (first index) and AC/DC (second index).
    pub delta_qp: [[i32; 2]; 4],
}

impl Default for AVVideoEncParams {
    fn default() -> Self {
        Self {
            nb_blocks: 0,
            blocks_offset: 0,
            block_size: 0,
            type_: video_enc_params_type::NONE,
            qp: 0,
            delta_qp: [[0; 2]; 4],
        }
    }
}

/// C mirror of `struct TestStruct { AVVideoEncParams p; AVVideoBlockParams b; }`
/// used to derive `offsetof(struct TestStruct, b)` without `unsafe`.
#[repr(C)]
struct VideoEncParamsLayout {
    params: AVVideoEncParams,
    block: AVVideoBlockParams,
}

impl AVVideoEncParams {
    /// `sizeof(AVVideoEncParams)` on this target.
    pub const SIZE: usize = std::mem::size_of::<Self>();

    /// `offsetof(struct TestStruct, b)`: where the block array starts.
    #[must_use]
    pub fn blocks_offset() -> usize {
        std::mem::offset_of!(VideoEncParamsLayout, block)
    }

    /// Decode from the native-endian C layout.
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let mut delta_qp = [[0i32; 2]; 4];
        let base = std::mem::offset_of!(Self, delta_qp);
        for (i, row) in delta_qp.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = rd_i32(src, base + (i * 2 + j) * 4);
            }
        }
        Some(Self {
            nb_blocks: rd_u32(src, std::mem::offset_of!(Self, nb_blocks)),
            blocks_offset: rd_usize(src, std::mem::offset_of!(Self, blocks_offset)),
            block_size: rd_usize(src, std::mem::offset_of!(Self, block_size)),
            type_: rd_i32(src, std::mem::offset_of!(Self, type_)),
            qp: rd_i32(src, std::mem::offset_of!(Self, qp)),
            delta_qp,
        })
    }

    /// Encode into the native-endian C layout.
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        wr_u32(dst, std::mem::offset_of!(Self, nb_blocks), self.nb_blocks);
        wr_usize(
            dst,
            std::mem::offset_of!(Self, blocks_offset),
            self.blocks_offset,
        );
        wr_usize(dst, std::mem::offset_of!(Self, block_size), self.block_size);
        wr_i32(dst, std::mem::offset_of!(Self, type_), self.type_);
        wr_i32(dst, std::mem::offset_of!(Self, qp), self.qp);
        let base = std::mem::offset_of!(Self, delta_qp);
        for (i, row) in self.delta_qp.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                wr_i32(dst, base + (i * 2 + j) * 4, *v);
            }
        }
        true
    }
}

/// `av_video_enc_params_alloc()`: allocate the parameters plus `nb_blocks`
/// zeroed [`AVVideoBlockParams`]. `out_size`, when given, receives the byte
/// size of the allocation on success.
#[must_use]
pub fn av_video_enc_params_alloc(
    type_: i32,
    nb_blocks: u32,
    mut out_size: Option<&mut usize>,
) -> Option<AVBuffer> {
    let blocks_offset = AVVideoEncParams::blocks_offset();
    let block_size = AVVideoBlockParams::SIZE;
    let mut size = blocks_offset;
    if (nb_blocks as usize) > (usize::MAX - size) / block_size {
        return None;
    }
    size += block_size * nb_blocks as usize;

    let mut data = av_mallocz(size)?;
    let params = AVVideoEncParams {
        nb_blocks,
        blocks_offset,
        block_size,
        type_,
        qp: 0,
        delta_qp: [[0; 2]; 4],
    };
    params.write_to(&mut data);
    if let Some(size_out) = out_size.as_mut() {
        **size_out = size;
    }
    Some(AVBuffer::from_arc(Arc::new(data)))
}

/// Read the [`AVVideoEncParams`] header stored at the start of an allocation
/// made by [`av_video_enc_params_alloc`].
#[must_use]
pub fn av_video_enc_params_header(data: &[u8]) -> Option<AVVideoEncParams> {
    AVVideoEncParams::from_bytes(data)
}

/// Write the header back into an allocation made by
/// [`av_video_enc_params_alloc`].
pub fn av_set_video_enc_params_header(data: &mut [u8], params: &AVVideoEncParams) -> bool {
    params.write_to(data)
}

/// `av_video_enc_params_block()`: the `idx`-th block. C asserts
/// `idx < nb_blocks`; this returns `None` out of range.
#[must_use]
pub fn av_video_enc_params_block(data: &[u8], idx: u32) -> Option<AVVideoBlockParams> {
    let params = AVVideoEncParams::from_bytes(data)?;
    if idx >= params.nb_blocks {
        return None;
    }
    let offset = params
        .blocks_offset
        .checked_add((idx as usize).checked_mul(params.block_size)?)?;
    let end = offset.checked_add(params.block_size)?;
    if end > data.len() || params.block_size < AVVideoBlockParams::SIZE {
        return None;
    }
    AVVideoBlockParams::from_bytes(&data[offset..end])
}

/// Write block `idx` back into the allocation. `false` when the index or the
/// allocation is out of range.
pub fn av_set_video_enc_params_block(
    data: &mut [u8],
    idx: u32,
    block: &AVVideoBlockParams,
) -> bool {
    let Some(params) = AVVideoEncParams::from_bytes(data) else {
        return false;
    };
    if idx >= params.nb_blocks {
        return false;
    }
    let Some(offset) = params
        .blocks_offset
        .checked_add((idx as usize).saturating_mul(params.block_size))
    else {
        return false;
    };
    let end = offset.saturating_add(params.block_size);
    if end > data.len() || params.block_size < AVVideoBlockParams::SIZE {
        return false;
    }
    block.write_to(&mut data[offset..end])
}

/// `av_video_enc_params_create_side_data()`: attach a fresh allocation to
/// `frame` as `AV_FRAME_DATA_VIDEO_ENC_PARAMS`.
pub fn av_video_enc_params_create_side_data(
    frame: &mut AVFrame,
    type_: i32,
    nb_blocks: u32,
) -> Option<&mut AVFrameSideData> {
    let buf = av_video_enc_params_alloc(type_, nb_blocks, None)?;
    av_frame_new_side_data_from_buf(frame, frame_side_data::VIDEO_ENC_PARAMS, buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_defaults() {
        // 64-bit C layout: header 64 bytes, block 20 bytes.
        if std::mem::size_of::<usize>() == 8 {
            assert_eq!(AVVideoEncParams::SIZE, 64);
            assert_eq!(AVVideoEncParams::blocks_offset(), 64);
        }
        assert_eq!(AVVideoBlockParams::SIZE, 20);
        let buf = av_video_enc_params_alloc(video_enc_params_type::H264, 3, None).unwrap();
        let params = av_video_enc_params_header(buf.as_slice()).unwrap();
        assert_eq!(params.type_, video_enc_params_type::H264);
        assert_eq!(params.nb_blocks, 3);
        assert_eq!(params.block_size, 20);
        assert_eq!(params.blocks_offset, AVVideoEncParams::blocks_offset());
        assert_eq!(buf.len(), params.blocks_offset + 3 * 20);
        let b = av_video_enc_params_block(buf.as_slice(), 2).unwrap();
        assert_eq!(b, AVVideoBlockParams::default());
        assert!(av_video_enc_params_block(buf.as_slice(), 3).is_none());
    }
}
