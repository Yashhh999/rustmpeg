//! `libavcodec/get_buffer.c` (FFmpeg release/9.1) — the default
//! `avcodec_default_get_buffer2()` implementation.
//!
//! This is the software frame allocator used by every decoder that does not
//! install its own `get_buffer2` callback. It keeps a per-context
//! [`FramePool`] (C `avctx->internal->pool`) of up to four `AVBufferPool`s,
//! one per data plane, and hands out zeroed plane buffers from them.
//!
//! # Ported functions
//!
//! * [`update_frame_pool`] — C `update_frame_pool()`: rebuilds the pool when
//!   the format / dimensions / channel count / sample count change. Video
//!   plane geometry comes from `avcodec_align_dimensions2()` +
//!   `av_image_fill_linesizes()` (with the "increase alignment of `w`" retry
//!   loop) + `av_image_fill_plane_sizes()`; audio geometry comes from
//!   `av_samples_get_buffer_size()`.
//! * [`video_get_buffer`] — C `video_get_buffer()`: fills `linesize[0..4]`,
//!   `buf[0..4]`, `data[0..4]` from the pool, NULLs the remaining planes.
//! * [`audio_get_buffer`] — C `audio_get_buffer()`: fills `linesize[0]`,
//!   `buf[0..min(planes,8)]` and the extended planes (`> 8` channels).
//! * [`avcodec_default_get_buffer2`] — C `avcodec_default_get_buffer2()`:
//!   the hardware-frame branch (not modeled, see below) or
//!   `update_frame_pool()` + the video/audio allocator.
//!
//! # Mapping onto the local codec model
//!
//! ## The pool is passed explicitly
//!
//! C reads/writes `avctx->internal->pool`. The local `AVCodecContext`
//! (`rustmpeg_codec_core::avcodec`) does not expose an `internal` pool field
//! (and `AVCodecInternal` is not reachable from this crate), so the pool is
//! threaded through as an explicit `&mut Option<FramePool>` argument on
//! [`update_frame_pool`] and [`avcodec_default_get_buffer2`]. `None` models
//! the C `NULL` pool pointer; the caller owns the pool and keeps it alive
//! across calls exactly like `avctx->internal->pool` lives as long as the
//! context. This is the only signature change forced by the surrounding
//! crate; the allocator logic itself is a literal port.
//!
//! ## `AVBufferRef` -> `AVBuffer` copy-out
//!
//! C stores the `AVBufferRef *` returned by `av_buffer_pool_get()` directly in
//! `AVFrame.buf[i]` and aliases `data[i] = buf[i]->data`. The local
//! `AVFrame.buf` is `[Option<AVBuffer>]` (`Arc<Vec<u8>>`), which cannot wrap
//! an `AVBufferRef` without copying. Each plane is therefore copied out with
//! `AVBuffer::from_bytes(bufref.data())` (the same adaptation used by
//! `rustmpeg_util::hwcontext_amf`, `hwcontext_qsv`, ...). Observable
//! consequences:
//!
//! * The plane bytes and length are identical: the copy is the whole pool
//!   buffer (`size[i] + 16 + STRIDE_ALIGN - 1` bytes), zero-initialized by
//!   `av_buffer_allocz`.
//! * Pool *recycling* is not observable through `AVFrame`: the `AVBufferRef`
//!   is returned to the pool as soon as the copy is made, so the pool reuses
//!   its internal `Vec<u8>` while every frame owns a fresh copy. The pool
//!   still exists, is sized correctly, and is uninitialized on drop.
//!
//! ## Hardware frames
//!
//! The C `if (avctx->hw_frames_ctx)` branch calls `av_hwframe_get_buffer()`
//! and, on `AVERROR(ENOMEM)`, logs a warning about fixed hardware pools. The
//! local `AVCodecContext` has no `hw_frames_ctx` field, so that branch is
//! unreachable and is omitted (consistent with
//! `rustmpeg_codec_core::decode::avcodec_default_get_buffer2`, which returns
//! `AVERROR(ENOSYS)` for hardware frames). The software pool path is ported
//! in full.
//!
//! ## `av_log`
//!
//! The `FF_DEBUG_BUFFERS` / `AV_LOG_ERROR` / `AV_LOG_WARNING` calls are
//! omitted (the local log facility needs an `OptObject` context and the
//! messages embed C pointers). Return values are unchanged.
//!
//! # Inherited limits
//!
//! * `av_image_fill_plane_sizes()` is `rustmpeg_util::imgutils`' port. Upstream
//!   stops the chroma-plane loop at the first absent plane
//!   (`for (i = 1; i < 4 && has_plane[i]; i++)`); the util port uses
//!   `continue` instead. For every format with contiguous planes (all formats
//!   exercised here) the two are identical; a format with a gap between
//!   planes would differ. This is a property of the util port, not of this
//!   file.
//! * `CONFIG_MEMORY_POISONING` is a build flag. The oracle build has it
//!   unset (0), so pools are created with `av_buffer_allocz` (zeroed). The
//!   `av_buffer_alloc` (unpoisoned) branch is kept for source fidelity.
//! * `STRIDE_ALIGN` is the x86-64 AVX-512 oracle value 64
//!   (`rustmpeg_codec_core::decode::STRIDE_ALIGN`), exactly like C.
//!
//! # Traps
//!
//! * The `w += w & ~(w - 1)` retry loop adds the lowest set bit of `w` (for
//!   `w == 0` it adds 0). The `linesize` array used afterwards is the one
//!   computed at the *start* of the iteration whose `unaligned` test was 0 —
//!   i.e. `w` is bumped *before* the alignment test, exactly like C.
//! * `stride_align[i]` is `STRIDE_ALIGN` (64) for `i < 4` and 0 for
//!   `i >= 4`; the modulo loop only touches `i < 4`, so there is no
//!   division by zero.
//! * Plane sizes are compared against `INT_MAX - (16 + STRIDE_ALIGN - 1)` as
//!   `size_t` (the C `size[4]` is `size_t`); the Rust util returns `i64`,
//!   so the value is cast to `u64` before the comparison to reproduce C's
//!   wraparound for negative line sizes.
//! * `avcodec_align_dimensions2()` may add 2 to the height (H.264 / VC-1 /
//!   VP5 / VP6 / lowres) and clamp the width to 32; that happens *before*
//!   the linesize retry loop and is preserved.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::similar_names
)]

use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::decode::STRIDE_ALIGN;
use rustmpeg_codec_core::utils::avcodec_align_dimensions2;
use rustmpeg_util::error::averror;
use rustmpeg_util::{
    av_buffer_alloc, av_buffer_allocz, av_buffer_pool_get, av_buffer_pool_init,
    av_buffer_pool_uninit, av_frame_unref, av_image_fill_linesizes, av_image_fill_plane_sizes,
    av_sample_fmt_is_planar, av_samples_get_buffer_size, AVBuffer, AVBufferPool, AVBufferPoolAlloc,
    AVFrame, AV_NUM_DATA_POINTERS,
};

/// `AVERROR(ENOMEM)`.
const ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
const EINVAL: i32 = averror(22);

/// `CONFIG_MEMORY_POISONING` (oracle build: unset).
const CONFIG_MEMORY_POISONING: bool = false;

/// `16 + STRIDE_ALIGN - 1`: per-plane padding added to every pool buffer.
const PLANE_PADDING: i64 = 16 + (STRIDE_ALIGN as i64) - 1;

/// The pool allocator used when `CONFIG_MEMORY_POISONING` is unset.
fn pool_alloc() -> AVBufferPoolAlloc {
    if CONFIG_MEMORY_POISONING {
        // C: av_buffer_pool_init(size, NULL) -> default av_buffer_alloc().
        av_buffer_alloc
    } else {
        av_buffer_allocz
    }
}

/// C `FramePool`: per-context pool of plane buffers plus the parameters that
/// decide when it must be rebuilt.
///
/// `pools[i]` is `None` for planes whose size is 0 (C leaves the
/// `AVBufferPool *` NULL). `stride_align` mirrors C's zero-initialized
/// `int stride_align[AV_NUM_DATA_POINTERS]` before
/// `avcodec_align_dimensions2()` runs.
#[derive(Debug)]
pub struct FramePool {
    /// C `AVBufferPool *pools[4]`.
    pub pools: [Option<AVBufferPool>; 4],
    /// C `int format`.
    pub format: i32,
    /// C `int width`.
    pub width: i32,
    /// C `int height`.
    pub height: i32,
    /// C `int stride_align[AV_NUM_DATA_POINTERS]`.
    pub stride_align: [i32; AV_NUM_DATA_POINTERS],
    /// C `int linesize[4]`.
    pub linesize: [i32; 4],
    /// C `int planes` (audio only).
    pub planes: i32,
    /// C `int channels` (audio only).
    pub channels: i32,
    /// C `int samples` (audio only).
    pub samples: i32,
}

impl FramePool {
    /// A zeroed pool, i.e. C's `av_refstruct_alloc_ext(sizeof(*pool), 0, ...)`
    /// before `update_frame_pool()` fills it in.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pools: [None, None, None, None],
            format: 0,
            width: 0,
            height: 0,
            stride_align: [0; AV_NUM_DATA_POINTERS],
            linesize: [0; 4],
            planes: 0,
            channels: 0,
            samples: 0,
        }
    }
}

impl Default for FramePool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for FramePool {
    /// C `frame_pool_free()`: `av_buffer_pool_uninit(&pool->pools[i])` for
    /// every plane. Dropping the `AVBufferPool` handles releases the pool
    /// once its outstanding buffers are returned.
    fn drop(&mut self) {
        for i in 0..4 {
            av_buffer_pool_uninit(&mut self.pools[i]);
        }
    }
}

/// C `update_frame_pool()`: (re)build `*pool` for `frame`'s geometry.
///
/// Returns 0 on success (including the "pool already matches" early return),
/// or a negative AVERROR. On failure the old pool is left untouched and the
/// partially built one is uninitialized.
pub fn update_frame_pool(
    avctx: &AVCodecContext,
    frame: &AVFrame,
    pool: &mut Option<FramePool>,
) -> i32 {
    // if (pool && pool->format == frame->format) { ... return 0; }
    if let Some(p) = pool.as_ref()
        && p.format == frame.format
    {
        if avctx.codec_type == AVMEDIA_TYPE_VIDEO
            && p.width == frame.width
            && p.height == frame.height
        {
            return 0;
        }
        if avctx.codec_type == AVMEDIA_TYPE_AUDIO
            && p.channels == frame.ch_layout.nb_channels
            && frame.nb_samples == p.samples
        {
            return 0;
        }
    }

    match build_frame_pool(avctx, frame) {
        Ok(new_pool) => {
            // av_refstruct_unref(&avctx->internal->pool);
            // avctx->internal->pool = pool;
            *pool = Some(new_pool);
            0
        }
        Err(ret) => ret, // fail: av_refstruct_unref(&pool)
    }
}

/// The body of C `update_frame_pool()`'s `switch (avctx->codec_type)`,
/// returning the freshly built pool (C's `goto fail` becomes `Err`).
fn build_frame_pool(avctx: &AVCodecContext, frame: &AVFrame) -> Result<FramePool, i32> {
    let mut pool = FramePool::new();

    match avctx.codec_type {
        AVMEDIA_TYPE_VIDEO => {
            let mut w = frame.width;
            let mut h = frame.height;
            let mut linesize: [i32; 4];

            avcodec_align_dimensions2(avctx, &mut w, &mut h, &mut pool.stride_align);

            // NOTE: do not align linesizes individually, this breaks e.g.
            // assumptions that linesize[0] == 2*linesize[1] in the
            // MPEG-encoder for 4:2:2
            loop {
                linesize = av_image_fill_linesizes(frame.format, w).map_err(|e| e.0)?;
                // increase alignment of w for next try (rhs gives the lowest
                // bit set in w)
                w = w.wrapping_add(w & !(w.wrapping_sub(1)));

                let mut unaligned = 0;
                for i in 0..4 {
                    unaligned |= linesize[i] % pool.stride_align[i];
                }
                if unaligned == 0 {
                    break;
                }
            }

            // C copies the int linesizes into ptrdiff_t linesize1[4]; the
            // util port takes the i32 array directly.
            let sizes = av_image_fill_plane_sizes(frame.format, h, &linesize).map_err(|e| e.0)?;

            for i in 0..4 {
                pool.linesize[i] = linesize[i];
                // C `size[i]` is size_t; cast the i64 util result to u64 so a
                // negative line size wraps exactly like C.
                let sz = sizes[i] as u64;
                if sz != 0 {
                    if sz > (i32::MAX as u64).wrapping_sub(PLANE_PADDING as u64) {
                        return Err(EINVAL);
                    }
                    let pool_size = (sz + PLANE_PADDING as u64) as usize;
                    pool.pools[i] = av_buffer_pool_init(pool_size, Some(pool_alloc()));
                    if pool.pools[i].is_none() {
                        return Err(ENOMEM);
                    }
                }
            }
            pool.format = frame.format;
            pool.width = frame.width;
            pool.height = frame.height;
        }
        AVMEDIA_TYPE_AUDIO => {
            let nb_channels = frame.ch_layout.nb_channels;
            let nb_samples = frame.nb_samples;
            let fmt = frame.format;

            av_samples_get_buffer_size(
                &mut pool.linesize[0],
                nb_channels,
                nb_samples,
                fmt,
                0,
            )
            .map_err(|e| e.0)?;

            // C passes the int linesize as size_t.
            let pool_size = pool.linesize[0] as usize;
            pool.pools[0] = av_buffer_pool_init(pool_size, Some(pool_alloc()));
            if pool.pools[0].is_none() {
                return Err(ENOMEM);
            }

            pool.format = fmt;
            pool.channels = nb_channels;
            pool.samples = nb_samples;
            pool.planes = if av_sample_fmt_is_planar(fmt) {
                nb_channels
            } else {
                1
            };
        }
        // default: av_assert0(0)
        _ => return Err(rustmpeg_util::AVERROR_BUG),
    }

    Ok(pool)
}

/// C `video_get_buffer()`: fill `pic` from `pool`'s video planes.
///
/// Returns 0 on success, `-1` when `pic->data[0..3]` is already set (C logs
/// "pic->data[*]!=NULL in avcodec_default_get_buffer"), or `AVERROR(ENOMEM)`.
pub fn video_get_buffer(s: &AVCodecContext, pic: &mut AVFrame, pool: &FramePool) -> i32 {
    let _ = s;
    // if (pic->data[0] || pic->data[1] || pic->data[2] || pic->data[3])
    // The local model represents data pointers through buf[]/data_offset[];
    // any set plane buffer means the corresponding data pointer is non-NULL.
    if pic.buf[..4].iter().any(Option::is_some) {
        return -1;
    }

    // memset(pic->data, 0, sizeof(pic->data)); pic->extended_data = pic->data;
    pic.data_offset = [0; AV_NUM_DATA_POINTERS];
    pic.extended_data_offset.clear();

    let mut i = 0;
    while i < 4 && pool.pools[i].is_some() {
        pic.linesize[i] = pool.linesize[i];
        let Some(bufref) = av_buffer_pool_get(pool.pools[i].as_ref().expect("pool")) else {
            av_frame_unref(pic);
            return ENOMEM;
        };
        // C: pic->data[i] = pic->buf[i]->data (aliasing); the local model
        // copies the pool buffer into an owned AVBuffer (see module docs).
        pic.buf[i] = Some(AVBuffer::from_bytes(bufref.data()));
        pic.data_offset[i] = 0;
        i += 1;
    }
    while i < AV_NUM_DATA_POINTERS {
        pic.data_offset[i] = 0;
        pic.linesize[i] = 0;
        i += 1;
    }

    // if (s->debug & FF_DEBUG_BUFFERS) av_log(...); -- omitted
    0
}

/// C `audio_get_buffer()`: fill `frame` from `pool`'s audio planes.
///
/// Returns 0 on success or `AVERROR(ENOMEM)`.
pub fn audio_get_buffer(avctx: &AVCodecContext, frame: &mut AVFrame, pool: &FramePool) -> i32 {
    let _ = avctx;
    let planes = pool.planes;
    let num_ptrs = AV_NUM_DATA_POINTERS as i32;

    frame.linesize[0] = pool.linesize[0];

    // C allocates extended_data[planes] and extended_buf[nb_extended_buf]
    // when planes > AV_NUM_DATA_POINTERS. The local model splits the combined
    // extended_data array into buf[0..8] (first planes) plus
    // extended_buf[]/extended_data_offset[] (the rest).
    let nb_ext = if planes > num_ptrs {
        (planes - num_ptrs) as usize
    } else {
        0
    };
    frame.extended_buf.clear();
    frame.extended_data_offset.clear();

    let n = planes.min(num_ptrs) as usize;
    for i in 0..n {
        let Some(bufref) = av_buffer_pool_get(pool.pools[0].as_ref().expect("pool")) else {
            av_frame_unref(frame);
            return ENOMEM;
        };
        frame.buf[i] = Some(AVBuffer::from_bytes(bufref.data()));
        frame.data_offset[i] = 0;
    }
    for _ in 0..nb_ext {
        let Some(bufref) = av_buffer_pool_get(pool.pools[0].as_ref().expect("pool")) else {
            av_frame_unref(frame);
            return ENOMEM;
        };
        frame.extended_buf.push(AVBuffer::from_bytes(bufref.data()));
        frame.extended_data_offset.push(0);
    }

    // if (avctx->debug & FF_DEBUG_BUFFERS) av_log(...); -- omitted
    0
}

/// C `avcodec_default_get_buffer2()`: the default frame allocator.
///
/// `pool` models C `avctx->internal->pool` (see the module docs). Returns 0
/// on success, a negative AVERROR on failure, or `-1` for an unsupported
/// `codec_type`.
///
/// The C `avctx->hw_frames_ctx` branch is not modeled (the local
/// `AVCodecContext` has no such field); see the module docs.
pub fn avcodec_default_get_buffer2(
    avctx: &AVCodecContext,
    frame: &mut AVFrame,
    flags: i32,
    pool: &mut Option<FramePool>,
) -> i32 {
    // C ignores `flags` on the software path.
    let _ = flags;

    let ret = update_frame_pool(avctx, frame, pool);
    if ret < 0 {
        return ret;
    }

    let pool = pool.as_ref().expect("update_frame_pool succeeded");
    match avctx.codec_type {
        AVMEDIA_TYPE_VIDEO => video_get_buffer(avctx, frame, pool),
        AVMEDIA_TYPE_AUDIO => audio_get_buffer(avctx, frame, pool),
        _ => -1,
    }
}

// ---------------------------------------------------------------------------
// unit tests (scalar oracle: the port against itself for the pure helpers)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_util::{av_image_fill_linesizes, AVChannelLayout, AV_PIX_FMT_YUV420P};

    fn video_ctx(codec_id: i32, w: i32, h: i32, fmt: i32) -> AVCodecContext {
        let mut ctx = avcodec_alloc_context3(None);
        ctx.codec_type = AVMEDIA_TYPE_VIDEO;
        ctx.codec_id = codec_id;
        ctx.set_width_height(w, h);
        ctx.set_pix_fmt(fmt);
        ctx
    }

    #[test]
    fn frame_pool_new_is_zeroed() {
        let p = FramePool::new();
        assert_eq!(p.format, 0);
        assert_eq!(p.width, 0);
        assert_eq!(p.height, 0);
        assert_eq!(p.stride_align, [0; AV_NUM_DATA_POINTERS]);
        assert!(p.pools.iter().all(Option::is_none));
        assert_eq!(p.planes, 0);
    }

    #[test]
    fn plane_padding_is_79() {
        // 16 + STRIDE_ALIGN(64) - 1
        assert_eq!(PLANE_PADDING, 79);
    }

    #[test]
    fn update_frame_pool_reuses_matching_pool() {
        let ctx = video_ctx(0, 32, 24, AV_PIX_FMT_YUV420P);
        let mut frame = AVFrame::new();
        frame.width = 32;
        frame.height = 24;
        frame.format = AV_PIX_FMT_YUV420P;
        let mut pool: Option<FramePool> = None;
        assert_eq!(update_frame_pool(&ctx, &frame, &mut pool), 0);
        let first = pool.as_ref().unwrap();
        assert_eq!(first.width, 32);
        assert_eq!(first.height, 24);
        assert_eq!(first.format, AV_PIX_FMT_YUV420P);
        // Second call with identical geometry must early-return without
        // rebuilding (the pool pointer is unchanged).
        let addr = pool.as_ref().unwrap() as *const FramePool;
        assert_eq!(update_frame_pool(&ctx, &frame, &mut pool), 0);
        assert_eq!(pool.as_ref().unwrap() as *const FramePool, addr);
    }

    #[test]
    fn update_frame_pool_rebuilds_on_dimension_change() {
        let ctx = video_ctx(0, 32, 24, AV_PIX_FMT_YUV420P);
        let mut frame = AVFrame::new();
        frame.width = 32;
        frame.height = 24;
        frame.format = AV_PIX_FMT_YUV420P;
        let mut pool: Option<FramePool> = None;
        assert_eq!(update_frame_pool(&ctx, &frame, &mut pool), 0);
        frame.width = 64;
        frame.height = 48;
        assert_eq!(update_frame_pool(&ctx, &frame, &mut pool), 0);
        let p = pool.as_ref().unwrap();
        assert_eq!(p.width, 64);
        assert_eq!(p.height, 48);
        // 4:2:0 chroma alignment: w -> 128 so both Y and chroma are 64-aligned.
        assert_eq!(p.linesize, [128, 64, 64, 0]);
    }

    #[test]
    fn video_get_buffer_fills_planes_and_zeroes_data() {
        let ctx = video_ctx(0, 32, 24, AV_PIX_FMT_YUV420P);
        let mut frame = AVFrame::new();
        frame.width = 32;
        frame.height = 24;
        frame.format = AV_PIX_FMT_YUV420P;
        let mut pool: Option<FramePool> = None;
        assert_eq!(avcodec_default_get_buffer2(&ctx, &mut frame, 0, &mut pool), 0);
        // The retry loop aligns every linesize to STRIDE_ALIGN (64). For
        // 4:2:0 the chroma linesize is w/2, so w must be a multiple of 128
        // (32 -> 64 -> 128) before both Y and chroma are 64-aligned.
        assert_eq!(frame.linesize, [128, 64, 64, 0, 0, 0, 0, 0]);
        assert!(frame.buf[0].is_some());
        assert!(frame.buf[1].is_some());
        assert!(frame.buf[2].is_some());
        assert!(frame.buf[3].is_none());
        // avcodec_align_dimensions2() aligns yuv420p to w_align=16,
        // h_align=32: 32x24 -> w=32, h=32. At aligned linesize [128,64,64]:
        // Y 128*32, U/V 64*16, each + 79 padding.
        assert_eq!(frame.buf[0].as_ref().unwrap().len(), 128 * 32 + 79);
        assert_eq!(frame.buf[1].as_ref().unwrap().len(), 64 * 16 + 79);
        assert_eq!(frame.buf[2].as_ref().unwrap().len(), 64 * 16 + 79);
        assert!(frame.buf[0].as_ref().unwrap().as_slice().iter().all(|&b| b == 0));
        assert!(frame.buf[1].as_ref().unwrap().as_slice().iter().all(|&b| b == 0));
    }

    #[test]
    fn video_get_buffer_rejects_prefilled_data() {
        let ctx = video_ctx(0, 32, 24, AV_PIX_FMT_YUV420P);
        let mut frame = AVFrame::new();
        frame.width = 32;
        frame.height = 24;
        frame.format = AV_PIX_FMT_YUV420P;
        frame.buf[0] = Some(AVBuffer::new(8));
        let mut pool: Option<FramePool> = None;
        assert_eq!(avcodec_default_get_buffer2(&ctx, &mut frame, 0, &mut pool), -1);
    }

    #[test]
    fn audio_get_buffer_planar_and_packed() {
        let mut ctx = avcodec_alloc_context3(None);
        ctx.codec_type = AVMEDIA_TYPE_AUDIO;
        ctx.set_sample_rate(48000);
        ctx.set_ch_layout(&AVChannelLayout::from_mask(0x3).unwrap());

        // Planar s16p, 2 channels, 100 samples.
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_SAMPLE_FMT_S16P;
        frame.nb_samples = 100;
        frame.ch_layout = AVChannelLayout::from_mask(0x3).unwrap();
        let mut pool: Option<FramePool> = None;
        assert_eq!(avcodec_default_get_buffer2(&ctx, &mut frame, 0, &mut pool), 0);
        let p = pool.as_ref().unwrap();
        assert_eq!(p.planes, 2);
        assert_eq!(p.channels, 2);
        assert_eq!(p.samples, 100);
        // linesize = FFALIGN(100*2, 1) = 200 (align=0 -> align 1, 32-sample
        // rounding: 100 -> 128? no: nb_samples is rounded to 32 only for the
        // size computation, linesize uses the rounded count). Check against
        // the util directly.
        let mut want_ls = 0i32;
        let want = av_samples_get_buffer_size(&mut want_ls, 2, 100, rustmpeg_util::AV_SAMPLE_FMT_S16P, 0).unwrap();
        assert_eq!(p.linesize[0], want_ls);
        assert_eq!(frame.linesize[0], want_ls);
        assert!(frame.buf[0].is_some());
        assert!(frame.buf[1].is_some());
        assert!(frame.buf[2].is_none());
        assert_eq!(frame.buf[0].as_ref().unwrap().len(), want_ls as usize);
        let _ = want;

        // Packed s16, 2 channels: planes == 1.
        let mut frame2 = AVFrame::new();
        frame2.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
        frame2.nb_samples = 100;
        frame2.ch_layout = AVChannelLayout::from_mask(0x3).unwrap();
        let mut pool2: Option<FramePool> = None;
        assert_eq!(avcodec_default_get_buffer2(&ctx, &mut frame2, 0, &mut pool2), 0);
        assert_eq!(pool2.as_ref().unwrap().planes, 1);
        assert!(frame2.buf[0].is_some());
        assert!(frame2.buf[1].is_none());
    }

    #[test]
    fn audio_get_buffer_extended_planes() {
        let mut ctx = avcodec_alloc_context3(None);
        ctx.codec_type = AVMEDIA_TYPE_AUDIO;
        ctx.set_ch_layout(&AVChannelLayout::from_mask(0x3ff).unwrap()); // 10 ch
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_SAMPLE_FMT_U8P;
        frame.nb_samples = 64;
        frame.ch_layout = AVChannelLayout::from_mask(0x3ff).unwrap();
        let mut pool: Option<FramePool> = None;
        assert_eq!(avcodec_default_get_buffer2(&ctx, &mut frame, 0, &mut pool), 0);
        let p = pool.as_ref().unwrap();
        assert_eq!(p.planes, 10);
        assert_eq!(frame.extended_buf.len(), 2); // 10 - 8
        assert_eq!(frame.extended_data_offset.len(), 2);
        for i in 0..8 {
            assert!(frame.buf[i].is_some(), "plane {i}");
        }
        assert!(frame.buf.iter().all(|b| b.as_ref().map_or(true, |b| b.as_slice().iter().all(|&x| x == 0))));
    }

    #[test]
    fn unsupported_codec_type_returns_averror_bug() {
        // C's update_frame_pool() does `default: av_assert0(0)`, modeled as
        // AVERROR_BUG (the project's av_assert0 convention).
        let mut ctx = avcodec_alloc_context3(None);
        ctx.codec_type = -1; // AVMEDIA_TYPE_UNKNOWN
        let mut frame = AVFrame::new();
        let mut pool: Option<FramePool> = None;
        assert_eq!(
            avcodec_default_get_buffer2(&ctx, &mut frame, 0, &mut pool),
            rustmpeg_util::AVERROR_BUG
        );
    }

    #[test]
    fn linesize_retry_loop_aligns_to_64() {
        // Odd widths force the w += lowest-bit retry until every linesize is
        // a multiple of STRIDE_ALIGN (64). 33x17 yuv420p walks
        // w = 34,36,40,48,64,128 and lands on linesize [128,64,64,0] (the
        // chroma linesize w/2 must also be 64-aligned).
        let ctx = video_ctx(0, 33, 17, AV_PIX_FMT_YUV420P);
        let mut frame = AVFrame::new();
        frame.width = 33;
        frame.height = 17;
        frame.format = AV_PIX_FMT_YUV420P;
        let mut pool: Option<FramePool> = None;
        assert_eq!(update_frame_pool(&ctx, &frame, &mut pool), 0);
        let p = pool.as_ref().unwrap();
        for i in 0..4 {
            assert_eq!(p.linesize[i] % 64, 0, "plane {i} linesize {}", p.linesize[i]);
        }
        assert_eq!(p.linesize, [128, 64, 64, 0]);
        // pool.width stores the *original* frame width, not the aligned w.
        assert_eq!(p.width, 33);
        let _ = av_image_fill_linesizes;
    }
}
