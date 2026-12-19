//! Edge emulation from `libavcodec/x86/videodsp.asm` (release/9.1).
//!
//! `emulated_edge_mc` (`libavcodec/videodsp_template.c`, 8-bit) clamps a
//! block origin to the visible picture, copies the overlapping picture rows
//! and then replicates the left/right edge pixels of every destination row.
//!
//! The x86 asm splits that into:
//! - `emu_edge_vfix{1..22}` / `emu_edge_vvar` (vertical body copy plus
//!   top/bottom extension, `READ_NUM_BYTES` / `WRITE_NUM_BYTES`),
//! - `emu_edge_hfix{2..22}` / `emu_edge_hvar` (left/right extension,
//!   `WRITE_V_PIXEL`; the AVX2 build uses `vpbroadcastb`).
//!
//! This port keeps the same split with AVX2 intrinsics: the vertical pass
//! copies the overlapping `end_x - start_x` run of every row and the
//! horizontal pass splats the first/last copied pixel over the borders.
//! Every branch of the C code is pure data movement, so the result is
//! bit-exact with the C reference (there is nothing to round or saturate).
//!
//! Slice contract: `src` is the `w`x`h` picture starting at (0,0) and must
//! cover `(h - 1) * src_stride + w` bytes; `dst` must cover
//! `(block_h - 1) * dst_stride + block_w` bytes. Unlike the C function this
//! port only supports a non-negative destination stride.

use crate::dispatch::has_avx2;

/// Clamped origin and copy window of the C `emulated_edge_mc` body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window {
    /// Clamped source x origin (may be negative).
    src_x: i64,
    /// Clamped source y origin (may be negative).
    src_y: i64,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
}

impl Window {
    /// `start_x..end_x` columns are copied; `start_y..end_y` rows come from
    /// the picture, the rows above/below replicate row 0 / the last row.
    fn new(block_w: usize, block_h: usize, src_x: i32, src_y: i32, w: usize, h: usize) -> Self {
        let bw = block_w as i64;
        let bh = block_h as i64;
        let wi = w as i64;
        let hi = h as i64;
        let mut sx = src_x as i64;
        let mut sy = src_y as i64;
        if sy >= hi {
            sy = hi - 1;
        } else if sy <= -bh {
            sy = 1 - bh;
        }
        if sx >= wi {
            sx = wi - 1;
        } else if sx <= -bw {
            sx = 1 - bw;
        }
        Self {
            src_x: sx,
            src_y: sy,
            start_x: (-sx).max(0) as usize,
            start_y: (-sy).max(0) as usize,
            end_x: bw.min(wi - sx) as usize,
            end_y: bh.min(hi - sy) as usize,
        }
    }

    /// Source picture row feeding destination row `r` (body rows follow the
    /// clamped origin, rows above/below replicate the first/last body row).
    #[inline]
    fn source_row(&self, r: usize) -> usize {
        if r < self.start_y {
            0
        } else if r < self.end_y {
            (self.src_y + r as i64) as usize
        } else {
            (self.src_y + self.end_y as i64 - 1) as usize
        }
    }

    /// First source column of the copied run.
    #[inline]
    fn source_col(&self) -> usize {
        self.src_x.max(0) as usize
    }
}

/// True when a plane of `len` bytes covers a `w`x`h` block with `stride`
/// bytes between rows (checked arithmetic: an overflowing request can
/// never be covered).
#[inline]
fn covers_plane(len: usize, stride: usize, w: usize, h: usize) -> bool {
    match h {
        0 => true,
        _ => (h - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(w))
            .is_some_and(|need| len >= need),
    }
}

// ---------------------------------------------------------------- scalar

/// Literal C port of `emulated_edge_mc` (8-bit), used as the differential
/// oracle.
#[allow(clippy::too_many_arguments)]
pub fn emulated_edge_mc_scalar(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: usize,
    h: usize,
) {
    debug_assert!(w == 0 || h == 0 || covers_plane(src.len(), src_stride, w, h));
    debug_assert!(
        block_h == 0 || block_w == 0 || covers_plane(dst.len(), dst_stride, block_w, block_h)
    );
    if w == 0 || h == 0 || block_w == 0 || block_h == 0 {
        return;
    }
    let win = Window::new(block_w, block_h, src_x, src_y, w, h);
    let run_w = win.end_x - win.start_x;
    let col = win.source_col();
    for r in 0..block_h {
        let srow = win.source_row(r);
        let s = &src[srow * src_stride + col..srow * src_stride + col + run_w];
        let d = &mut dst[r * dst_stride + win.start_x..r * dst_stride + win.start_x + run_w];
        d.copy_from_slice(s);
    }
    // left/right extension, exactly the tail loop of the C function.
    for r in 0..block_h {
        let row = &mut dst[r * dst_stride..r * dst_stride + block_w];
        let left = row[win.start_x];
        for x in 0..win.start_x {
            row[x] = left;
        }
        let right = row[win.end_x - 1];
        for x in win.end_x..block_w {
            row[x] = right;
        }
    }
}

// ---------------------------------------------------------------- public dispatch

/// `emulated_edge_mc` (8-bit): AVX2 when available, else scalar.
#[allow(clippy::too_many_arguments)]
pub fn emulated_edge_mc(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: usize,
    h: usize,
) {
    debug_assert!(w == 0 || h == 0 || covers_plane(src.len(), src_stride, w, h));
    debug_assert!(
        block_h == 0 || block_w == 0 || covers_plane(dst.len(), dst_stride, block_w, block_h)
    );
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2()
            && std::is_x86_feature_detected!("avx2")
            && block_w >= 8
            && covers_plane(src.len(), src_stride, w, h)
            && (block_h == 0 || covers_plane(dst.len(), dst_stride, block_w, block_h))
        {
            // SAFETY: has_avx2() honors the util force/mask overrides and
            // is_x86_feature_detected!("avx2") confirms the CPUID bit, so a
            // forced-on flag cannot dispatch AVX2 on a CPU lacking it; the
            // covers_plane checks guarantee every row load/store is in
            // bounds (and w == 0 / h == 0 is handled inside).
            unsafe {
                emulated_edge_mc_avx2(
                    dst, dst_stride, src, src_stride, block_w, block_h, src_x, src_y, w, h,
                );
            }
            return;
        }
    }
    emulated_edge_mc_scalar(
        dst, dst_stride, src, src_stride, block_w, block_h, src_x, src_y, w, h,
    );
}

// ---------------------------------------------------------------- AVX2

/// Copy exactly `n` bytes (the `READ_NUM_BYTES`/`WRITE_NUM_BYTES` pair:
/// full vectors, then shrinking power-of-two tails).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_row_avx2(dst: *mut u8, src: *const u8, n: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees that [src, src+n) and [dst, dst+n) are
    // valid; every load/store below stays inside those ranges.
    unsafe {
        let mut i = 0usize;
        while i + 32 <= n {
            let v = _mm256_loadu_si256(src.add(i) as *const __m256i);
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, v);
            i += 32;
        }
        if i + 16 <= n {
            let v = _mm_loadu_si128(src.add(i) as *const __m128i);
            _mm_storeu_si128(dst.add(i) as *mut __m128i, v);
            i += 16;
        }
        if i + 8 <= n {
            let v = _mm_loadl_epi64(src.add(i) as *const __m128i);
            _mm_storel_epi64(dst.add(i) as *mut __m128i, v);
            i += 8;
        }
        if i + 4 <= n {
            let v = (src.add(i) as *const u32).read_unaligned();
            (dst.add(i) as *mut u32).write_unaligned(v);
            i += 4;
        }
        while i < n {
            *dst.add(i) = *src.add(i);
            i += 1;
        }
    }
}

/// Fill exactly `n` bytes with `val` (`WRITE_V_PIXEL`; AVX2 splats with
/// `vpbroadcastb`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_row_avx2(dst: *mut u8, val: u8, n: usize) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees that [dst, dst+n) is valid; every store
    // below stays inside that range.
    unsafe {
        let v = _mm256_set1_epi8(val as i8);
        let mut i = 0usize;
        while i + 32 <= n {
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, v);
            i += 32;
        }
        if i + 16 <= n {
            _mm_storeu_si128(dst.add(i) as *mut __m128i, _mm256_castsi256_si128(v));
            i += 16;
        }
        if i + 8 <= n {
            _mm_storel_epi64(dst.add(i) as *mut __m128i, _mm256_castsi256_si128(v));
            i += 8;
        }
        while i < n {
            *dst.add(i) = val;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn emulated_edge_mc_avx2(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: usize,
    h: usize,
) {
    // SAFETY: caller guarantees AVX2 and that `src` covers the picture and
    // `dst` covers the block. The clamped window only reads picture rows
    // 0..h-1 and columns 0..w-1, and every helper stays inside the block.
    unsafe {
        if w == 0 || h == 0 || block_w == 0 || block_h == 0 {
            return;
        }
        let win = Window::new(block_w, block_h, src_x, src_y, w, h);
        let run_w = win.end_x - win.start_x;
        let col = win.source_col();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        for r in 0..block_h {
            let srow = win.source_row(r);
            copy_row_avx2(
                dp.add(r * dst_stride + win.start_x),
                sp.add(srow * src_stride + col),
                run_w,
            );
        }
        for r in 0..block_h {
            let row = dp.add(r * dst_stride);
            let left = *row.add(win.start_x);
            fill_row_avx2(row, left, win.start_x);
            let right = *row.add(win.end_x - 1);
            fill_row_avx2(row.add(win.end_x), right, block_w - win.end_x);
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            })
            .collect()
    }

    /// Independent clamp-per-pixel oracle (the shape several codec ports in
    /// this workspace use), no shared window logic with the kernels.
    #[allow(clippy::too_many_arguments)]
    fn naive(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        block_w: usize,
        block_h: usize,
        src_x: i32,
        src_y: i32,
        w: usize,
        h: usize,
    ) {
        if w == 0 || h == 0 {
            return;
        }
        for by in 0..block_h {
            let sy = (src_y + by as i32).clamp(0, h as i32 - 1) as usize;
            for bx in 0..block_w {
                let sx = (src_x + bx as i32).clamp(0, w as i32 - 1) as usize;
                dst[by * dst_stride + bx] = src[sy * src_stride + sx];
            }
        }
    }

    #[test]
    fn edge_mc_matches_naive() {
        for &(w, h) in &[(1usize, 1usize), (8, 8), (17, 9), (32, 5), (63, 31)] {
            for &(bw, bh) in &[(1usize, 1usize), (8, 8), (9, 9), (16, 4), (33, 7), (64, 17)] {
                for &sy in &[-(bh as i32), -1, 0, 1, h as i32 - 1, h as i32] {
                    for &sx in &[-(bw as i32), -1, 0, 1, w as i32 - 1, w as i32] {
                        let src = pattern((h - 1) * (w + 5) + w, 3);
                        let stride = w + 5;
                        let mut a = vec![0xEEu8; (bh - 1) * (bw + 3) + bw];
                        let mut b = a.clone();
                        emulated_edge_mc_scalar(&mut a, bw + 3, &src, stride, bw, bh, sx, sy, w, h);
                        naive(&mut b, bw + 3, &src, stride, bw, bh, sx, sy, w, h);
                        assert_eq!(a, b, "w={w} h={h} bw={bw} bh={bh} sx={sx} sy={sy}");
                        let mut c = vec![0xEEu8; (bh - 1) * (bw + 3) + bw];
                        emulated_edge_mc(&mut c, bw + 3, &src, stride, bw, bh, sx, sy, w, h);
                        assert_eq!(c, b, "dispatch w={w} h={h} bw={bw} bh={bh} sx={sx} sy={sy}");
                    }
                }
            }
        }
    }
}
