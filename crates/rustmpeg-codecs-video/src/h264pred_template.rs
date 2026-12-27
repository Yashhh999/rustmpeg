//! H.264 / AVC / MPEG-4 / SVQ3 / RV40 / VP8 intra prediction - literal port
//! of `libavcodec/h264pred_template.c` (FFmpeg `release/9.1`).
//!
//! # Coverage
//!
//! `libavcodec/h264pred.c` `#include`s `h264pred_template.c` five times with
//! `BIT_DEPTH` = 8, 9, 10, 12, 14.  This module reproduces all five
//! instantiations as the submodules [`d8`], [`d9`], [`d10`], [`d12`],
//! [`d14`].  Each submodule exposes the same function names as the C
//! `FUNCC`/`FUNC` symbols with the `_<BIT_DEPTH>_c` / `_<BIT_DEPTH>` suffix
//! stripped (e.g. C `pred4x4_vertical_8_c` == [`d8::pred4x4_vertical`],
//! C `pred8x8_mad_cow_dc_l0t_8` == [`d8::pred8x8_mad_cow_dc_l0t`]):
//!
//! | family | functions |
//! |---|---|
//! | `pred4x4_*` | vertical, horizontal, dc, left_dc, top_dc, 128_dc, down_right, down_left, vertical_right, vertical_left, horizontal_up, horizontal_down |
//! | `pred16x16_*` | vertical, horizontal, dc, left_dc, top_dc, 128_dc, plane_compat, plane (+ 127_dc, 129_dc for `d8` only) |
//! | `pred8x8_*` | vertical, horizontal, 128_dc, left_dc, top_dc, dc, plane (+ 127_dc, 129_dc for `d8` only) |
//! | `pred8x16_*` | vertical, horizontal, 128_dc, left_dc, top_dc, dc, plane |
//! | `pred8x8l_*` | 128_dc, left_dc, top_dc, dc, horizontal, vertical, down_left, down_right, vertical_right, horizontal_down, vertical_left, horizontal_up |
//! | `pred8x8l_*_filter_add` | vertical_filter_add, horizontal_filter_add |
//! | `*_add` | pred4x4_{vertical,horizontal}_add, pred8x8l_{vertical,horizontal}_add, pred8x8_{vertical,horizontal}_add, pred8x16_{vertical,horizontal}_add, pred16x16_{vertical,horizontal}_add |
//! | `pred8x8_mad_cow_dc_*` / `pred8x16_mad_cow_dc_*` | l0t, 0lt, l00, 0l0 |
//!
//! The C `pred16x16_plane_compat` is `static inline`; it is exposed here so
//! all three branches (`svq3`, `rv40`, plain) are reachable and testable.
//! The `pred16x16_plane_svq3` / `_rv40` / VP8 / RV40 special wrappers live in
//! `h264pred.c`, not in this template, and are out of scope.
//!
//! # The C template model (`bit_depth_template.c`)
//!
//! ```c
//! #if BIT_DEPTH > 8
//! #   define PIXELSIZE 16
//! #   define pixel  uint16_t
//! #   define pixel4 uint64_t
//! #   define dctcoef int32_t
//! #   define AV_RN4PA AV_RN64A
//! #   define AV_WN4PA AV_WN64A
//! #   define PIXEL_SPLAT_X4(x) ((x)*0x0001000100010001ULL)
//! #   define av_clip_pixel(a) av_clip_uintp2(a, BIT_DEPTH)
//! #   define CLIP(a)          av_clip_uintp2(a, BIT_DEPTH)
//! #else
//! #   define PIXELSIZE 8
//! #   define pixel  uint8_t
//! #   define pixel4 uint32_t
//! #   define dctcoef int16_t
//! #   define AV_RN4PA AV_RN32A
//! #   define AV_WN4PA AV_WN32A
//! #   define PIXEL_SPLAT_X4(x) ((x)*0x01010101U)
//! #   define av_clip_pixel(a) av_clip_uint8(a)
//! #   define CLIP(a) av_clip_uint8(a)
//! #endif
//! #define FUNC(a)  a ## _ ## BIT_DEPTH
//! #define FUNCC(a) a ## _ ## BIT_DEPTH ## _c
//! ```
//!
//! # Mapping onto safe Rust
//!
//! The crate is `#![forbid(unsafe_code)]`, so the C pointer soup is expressed
//! with slices while keeping the C semantics exactly:
//!
//! * `uint8_t *src` (really `pixel *`) becomes `buf: &mut [pixel]` (the whole
//!   plane) plus `src: usize` (the pixel index of the block top-left).  The
//!   C reads `src[-1]`, `src[-stride]`, `src[-1-stride]`, ... ; every access
//!   is `buf[src + x + y*stride]` with a checked index.
//! * `const uint8_t *topright` becomes `topright: &[pixel]`, a separate
//!   slice.  Only `pred4x4_down_left` / `pred4x4_vertical_left` read it
//!   (`topright[0..=3]`); the other ten `pred4x4` functions ignore it (as the
//!   C does).  The safe entry points require `topright.len() >= 4` for those
//!   two.
//! * `ptrdiff_t _stride` is the **byte** stride, exactly like the C
//!   `ptrdiff_t`.  Each function converts it to a pixel stride with
//!   `stride = _stride >> (sizeof(pixel)-1)` (i.e. `>> 0` for 8-bit, `>> 1`
//!   for >8-bit), reproducing the C shift (arithmetic for negative strides).
//! * `int has_topleft, int has_topright` stay `i32` (truthiness tested, as C).
//! * `int16_t *block` becomes `block: &mut [dctcoef]` (`i16` for 8-bit,
//!   `i32` for >8-bit).  The C API spells the parameter `int16_t *` for every
//!   bit depth but the template immediately casts it to `dctcoef *`
//!   (`int32_t` for >8-bit); this module exposes the `dctcoef` view directly,
//!   which is the only well-defined reading.  The C `memset(_block, 0,
//!   sizeof(dctcoef)*N)` becomes `block.fill(0)`.
//! * `const int *block_offset` stays `&[i32]` in **C byte units** (the C adds
//!   it to a `uint8_t *pix`); the port converts to a pixel index with
//!   `>> (sizeof(pixel)-1)`, exact for the pixel-aligned offsets H.264 uses.
//!
//! All arithmetic is the C two's-complement integer math: `>>` on `i32` is an
//! arithmetic shift (C `int`), `/` truncates toward zero (C `int`), and the
//! `*_add` kernels accumulate with `wrapping_add` in `i32` then truncate to
//! `pixel` after *every* residual addition (the C `pixel v; v += block[k]`).
//!
//! # Documented limits
//!
//! * Out-of-bounds accesses are undefined in C; the Rust slices panic instead
//!   of reading garbage.  Valid inputs (a plane large enough for the block,
//!   its top row, its left column and the top-left / top-right neighbours)
//!   behave identically.
//! * `stride == 0` aliases every row onto the same bytes.  The port reproduces
//!   the C sequential read-modify-write order, so it is bit-exact (the C
//!   scalar reference is too).
//! * `block_offset` entries must be pixel-aligned (multiples of
//!   `sizeof(pixel)`); the C would add arbitrary byte offsets, the port's
//!   `>> (sizeof(pixel)-1)` truncates.  H.264 always uses aligned offsets.
//! * The C `topright` pointer normally aliases the frame (the 4 pixels right
//!   of the top row).  The port takes it as a separate slice; the functions
//!   only read `topright[0..=3]`, so a detached 4-pixel slice is equivalent.
//! * Architecture SIMD overrides (`x86` / `arm` / ...) are not ported; the C
//!   scalar reference kernels are bit-exact with them for all valid inputs
//!   (the SIMD kernels are in `rustmpeg-simd::h264intrapred`, 8-bit).
//!
//! # Traps
//!
//! * **`pred4x4_horizontal_up` upstream typo.** `(l2 + 2*l3 + l3 + 2) >> 2`
//!   (the second `l3` should be `l4`).  Reproduced bit-for-bit (==
//!   `(l2 + 3*l3 + 2) >> 2`).
//! * **`pred8x16_vertical_add` / `pred8x16_horizontal_add` index the second
//!   half of the sub-blocks with `block_offset[i + 4]`** (i = 4..8), i.e.
//!   they read byte-offsets **8..11**, NOT 4..7.  (`pred8x8_add` /
//!   `pred16x16_add` use `block_offset[i]`.)  The port matches the C exactly;
//!   the caller must supply a `block_offset` of at least 12 entries for the
//!   8x16 forms.  This differs from `rustmpeg-simd::h264intrapred`'s 8-bit
//!   scalar reference, which simplified it to `block_offset[i]` — the C is
//!   authoritative here.
//! * **`pred8x8l_*` double filtering.** The boundary pixels are first
//!   low-pass filtered (`PREDICT_8x8_LOAD_TOP` / `_LEFT`, including the
//!   `has_topleft` / `has_topright` edge replication) and *then* the
//!   directional filter runs on the filtered values.
//! * **`pred8x8l_horizontal_up` tail** is `(l6 + 3*l7 + 2) >> 2` then an
//!   `l7` splat over 24 cells; **`pred8x8l_vertical_left` tail** is
//!   `(t10 + 2*t11 + t12 + 2) >> 2`.
//! * **`pred16x16_plane_compat` SVQ3 branch** uses C truncating division
//!   twice: `H = (5*(H/4))/16` (NOT `(5*H)/64`), then swaps `H`/`V`.  The
//!   RV40 branch is `H = (H + (H>>2)) >> 4`; the plain branch is
//!   `H = (5*H+32) >> 6`.  All `>>` are arithmetic (H/V can be negative).
//! * **`pred8x16_plane`** splits the loop: `k=2..=4` accumulates both H and V,
//!   then `k=5..=8` accumulates V only; `H=(17*H+16)>>5`, `V=(5*V+32)>>6`,
//!   `a = 16*(src1[0]+src2[8]+1) - 7*V - 3*H`.
//! * **The `*_add` kernels truncate after every add** (`v` is a `pixel`), not
//!   a single wide sum.  For >8-bit the `i32` accumulation can overflow
//!   (C UB, wrapped under `-fwrapv`); the port uses `wrapping_add`.
//! * **`pred8x8_top_dc` / `pred8x16_top_dc`** write the left half of *every*
//!   row with `dc0` and the right half with `dc1` (two top DC values), not a
//!   single DC.
//! * **`pred8x8_dc` / `pred8x16_dc`** split into quadrants / row-bands with
//!   four / eight different DC values (`dc3 = (dc1+dc2+4)>>3`, etc.).
//! * **`AV_RN4PA` / `AV_WN4PA` / `PIXEL_SPLAT_X4`** are native-endian; the
//!   port assembles them with shifts assuming little-endian (the only
//!   supported target, matching the C oracle).  The packed 4-pixel
//!   read/write is bit-identical to four scalar pixel accesses.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::unnecessary_cast
)]

/// Integer types accepted by [`pix_at`] / [`rd`] / [`put`] coordinate
/// arguments (loop counters may be `usize`, pixel offsets negative `isize`).
/// Same pattern as `rustmpeg_simd::h264intrapred::IX`.
trait IX: Copy {
    fn ix(self) -> i64;
}
impl IX for usize {
    fn ix(self) -> i64 {
        self as i64
    }
}
impl IX for isize {
    fn ix(self) -> i64 {
        self as i64
    }
}
impl IX for i32 {
    fn ix(self) -> i64 {
        self as i64
    }
}
impl IX for u32 {
    fn ix(self) -> i64 {
        self as i64
    }
}
impl IX for i64 {
    fn ix(self) -> i64 {
        self
    }
}

/// `src[x + y*stride]` as a `usize` index (C pointer arithmetic on
/// `pixel *src`).  `base` is the pixel index of `src`, `stride` a *pixel*
/// stride.  Negative results wrap and panic on slice access (C: UB).
#[inline]
#[must_use]
fn pix_at(base: isize, stride: isize, x: impl IX, y: impl IX) -> usize {
    (base as i64 + x.ix() + y.ix() * stride as i64) as usize
}

/// Store each `(x, y, val)` cell at `buf[src + x + y*stride]`, truncating to
/// `$pixel` (C `SRC(x,y)=val`).  Defined at module level because Rust cannot
/// nest a `macro_rules!` with repetitions inside another macro's transcriber.
/// Invoked from inside [`impl_depth_module`] with `$pixel` substituted.
macro_rules! pred_put {
    ($buf:expr, $base:expr, $stride:expr, $pixel:ty, $($xy:expr),*) => {
        $({
            let (x, y, val) = $xy;
            $buf[pix_at($base, $stride, x, y)] = val as $pixel;
        })*
    };
}

/// Instantiate one `BIT_DEPTH` of the template as a module body.
///
/// * `$pixel`  - `u8` (8-bit) or `u16` (>8-bit)
/// * `$pixel4` - `u32` (8-bit) or `u64` (>8-bit)
/// * `$dct`    - `i16` (8-bit) or `i32` (>8-bit)
/// * `$bits`   - pixel bit width, 8 or 16 (for the native-endian pixel4 assembly)
/// * `$shift`  - `sizeof(pixel)-1`, 0 or 1 (byte stride -> pixel stride)
/// * `$bd`     - `BIT_DEPTH`, 8/9/10/12/14 (for `CLIP`)
/// * `$splat`  - `0x01010101u32` or `0x0001000100010001u64` (`PIXEL_SPLAT_X4`)
macro_rules! impl_depth_module {
    ($pixel:ty, $pixel4:ty, $dct:ty, $bits:literal, $shift:literal, $bd:literal, $splat:expr) => {
        use super::IX;
        use super::pix_at;

        /// `CLIP(a)`: `av_clip_uint8(a)` for 8-bit, `av_clip_uintp2(a, BIT_DEPTH)`
        /// for >8-bit.  Both equal `a.clamp(0, (1<<BIT_DEPTH)-1)` (see
        /// `libavutil/common.h`), so a single formula is bit-exact for all depths.
        #[inline]
        fn clip(a: i32) -> $pixel {
            a.clamp(0, (1i32 << $bd) - 1) as $pixel
        }

        /// `AV_RN4PA`: native-endian read of 4 contiguous pixels (little-endian
        /// assembly; the only supported target).
        #[inline]
        fn rn4pa(buf: &[$pixel], o: usize) -> $pixel4 {
            let mut v: $pixel4 = 0;
            for i in 0..4 {
                v |= (buf[o + i] as $pixel4) << (i * $bits);
            }
            v
        }

        /// `AV_WN4PA`: native-endian write of 4 contiguous pixels.
        #[inline]
        fn wn4pa(buf: &mut [$pixel], o: usize, v: $pixel4) {
            for i in 0..4 {
                buf[o + i] = (v >> (i * $bits)) as $pixel;
            }
        }

        /// `PIXEL_SPLAT_X4(x)`: replicate `x` into all 4 lanes of a `pixel4`.
        #[inline]
        fn splat(x: i32) -> $pixel4 {
            (x as $pixel4).wrapping_mul($splat)
        }

        /// Read pixel `(x, y)` relative to `src` as `i32` (C `src[x+y*stride]`
        /// promotes `pixel` to `int`).
        #[inline]
        fn rd(buf: &[$pixel], base: isize, stride: isize, x: impl IX, y: impl IX) -> i32 {
            buf[pix_at(base, stride, x, y)] as i32
        }

        /// `PREDICT_8x8_LOAD_LEFT`: the 8 filtered left-edge pixels `l0..l7`.
        #[inline]
        fn load_left8(buf: &[$pixel], base: isize, stride: isize, has_topleft: i32) -> [i32; 8] {
            let mut l = [0i32; 8];
            l[0] = (if has_topleft != 0 {
                rd(buf, base, stride, -1, -1)
            } else {
                rd(buf, base, stride, -1, 0)
            } + 2 * rd(buf, base, stride, -1, 0)
                + rd(buf, base, stride, -1, 1)
                + 2)
                >> 2;
            for y in 1isize..=6 {
                l[y as usize] = (rd(buf, base, stride, -1, y - 1)
                    + 2 * rd(buf, base, stride, -1, y)
                    + rd(buf, base, stride, -1, y + 1)
                    + 2)
                    >> 2;
            }
            l[7] = (rd(buf, base, stride, -1, 6) + 3 * rd(buf, base, stride, -1, 7) + 2) >> 2;
            l
        }

        /// `PREDICT_8x8_LOAD_TOP`: the 8 filtered top-edge pixels `t0..t7`.
        #[inline]
        fn load_top8(
            buf: &[$pixel],
            base: isize,
            stride: isize,
            has_topleft: i32,
            has_topright: i32,
        ) -> [i32; 8] {
            let mut t = [0i32; 8];
            t[0] = (if has_topleft != 0 {
                rd(buf, base, stride, -1, -1)
            } else {
                rd(buf, base, stride, 0, -1)
            } + 2 * rd(buf, base, stride, 0, -1)
                + rd(buf, base, stride, 1, -1)
                + 2)
                >> 2;
            for x in 1isize..=6 {
                t[x as usize] = (rd(buf, base, stride, x - 1, -1)
                    + 2 * rd(buf, base, stride, x, -1)
                    + rd(buf, base, stride, x + 1, -1)
                    + 2)
                    >> 2;
            }
            t[7] = (if has_topright != 0 {
                rd(buf, base, stride, 8, -1)
            } else {
                rd(buf, base, stride, 7, -1)
            } + 2 * rd(buf, base, stride, 7, -1)
                + rd(buf, base, stride, 6, -1)
                + 2)
                >> 2;
            t
        }

        /// `PREDICT_8x8_LOAD_TOPRIGHT`: the 8 filtered top-right pixels
        /// `t8..t15` (edge-replicated when `has_topright == 0`).
        #[inline]
        fn load_topright8(
            buf: &[$pixel],
            base: isize,
            stride: isize,
            has_topright: i32,
        ) -> [i32; 8] {
            let mut t = [0i32; 8];
            if has_topright != 0 {
                for x in 8isize..=14 {
                    t[(x - 8) as usize] = (rd(buf, base, stride, x - 1, -1)
                        + 2 * rd(buf, base, stride, x, -1)
                        + rd(buf, base, stride, x + 1, -1)
                        + 2)
                        >> 2;
                }
                t[7] = (rd(buf, base, stride, 14, -1) + 3 * rd(buf, base, stride, 15, -1) + 2) >> 2;
            } else {
                t = [rd(buf, base, stride, 7, -1); 8];
            }
            t
        }

        /// `PREDICT_8x8_LOAD_TOPLEFT`: the filtered top-left pixel `lt`.
        #[inline]
        fn load_topleft8(buf: &[$pixel], base: isize, stride: isize) -> i32 {
            (rd(buf, base, stride, -1, 0)
                + 2 * rd(buf, base, stride, -1, -1)
                + rd(buf, base, stride, 0, -1)
                + 2)
                >> 2
        }

        // ===========================================================================
        // pred4x4 (12 functions)
        // ===========================================================================

        pub fn pred4x4_vertical(buf: &mut [$pixel], src: usize, _topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let a = rn4pa(buf, pix_at(base, stride, 0, -1));
            wn4pa(buf, pix_at(base, stride, 0, 0), a);
            wn4pa(buf, pix_at(base, stride, 0, 1), a);
            wn4pa(buf, pix_at(base, stride, 0, 2), a);
            wn4pa(buf, pix_at(base, stride, 0, 3), a);
        }

        pub fn pred4x4_horizontal(buf: &mut [$pixel], src: usize, _topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            wn4pa(buf, pix_at(base, stride, 0, 0), splat(rd(buf, base, stride, -1, 0)));
            wn4pa(buf, pix_at(base, stride, 0, 1), splat(rd(buf, base, stride, -1, 1)));
            wn4pa(buf, pix_at(base, stride, 0, 2), splat(rd(buf, base, stride, -1, 2)));
            wn4pa(buf, pix_at(base, stride, 0, 3), splat(rd(buf, base, stride, -1, 3)));
        }

        pub fn pred4x4_dc(buf: &mut [$pixel], src: usize, _topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let dc = (rd(buf, base, stride, 0, -1)
                + rd(buf, base, stride, 1, -1)
                + rd(buf, base, stride, 2, -1)
                + rd(buf, base, stride, 3, -1)
                + rd(buf, base, stride, -1, 0)
                + rd(buf, base, stride, -1, 1)
                + rd(buf, base, stride, -1, 2)
                + rd(buf, base, stride, -1, 3)
                + 4)
                >> 3;
            let a = splat(dc);
            wn4pa(buf, pix_at(base, stride, 0, 0), a);
            wn4pa(buf, pix_at(base, stride, 0, 1), a);
            wn4pa(buf, pix_at(base, stride, 0, 2), a);
            wn4pa(buf, pix_at(base, stride, 0, 3), a);
        }

        pub fn pred4x4_left_dc(buf: &mut [$pixel], src: usize, _topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let dc = (rd(buf, base, stride, -1, 0)
                + rd(buf, base, stride, -1, 1)
                + rd(buf, base, stride, -1, 2)
                + rd(buf, base, stride, -1, 3)
                + 2)
                >> 2;
            let a = splat(dc);
            wn4pa(buf, pix_at(base, stride, 0, 0), a);
            wn4pa(buf, pix_at(base, stride, 0, 1), a);
            wn4pa(buf, pix_at(base, stride, 0, 2), a);
            wn4pa(buf, pix_at(base, stride, 0, 3), a);
        }

        pub fn pred4x4_top_dc(buf: &mut [$pixel], src: usize, _topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let dc = (rd(buf, base, stride, 0, -1)
                + rd(buf, base, stride, 1, -1)
                + rd(buf, base, stride, 2, -1)
                + rd(buf, base, stride, 3, -1)
                + 2)
                >> 2;
            let a = splat(dc);
            wn4pa(buf, pix_at(base, stride, 0, 0), a);
            wn4pa(buf, pix_at(base, stride, 0, 1), a);
            wn4pa(buf, pix_at(base, stride, 0, 2), a);
            wn4pa(buf, pix_at(base, stride, 0, 3), a);
        }

        pub fn pred4x4_128_dc(buf: &mut [$pixel], src: usize, _topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let a = splat(1 << ($bd - 1));
            wn4pa(buf, pix_at(base, stride, 0, 0), a);
            wn4pa(buf, pix_at(base, stride, 0, 1), a);
            wn4pa(buf, pix_at(base, stride, 0, 2), a);
            wn4pa(buf, pix_at(base, stride, 0, 3), a);
        }

        pub fn pred4x4_down_right(buf: &mut [$pixel], src: usize, _topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let lt = rd(buf, base, stride, -1, -1);
            let t0 = rd(buf, base, stride, 0, -1);
            let t1 = rd(buf, base, stride, 1, -1);
            let t2 = rd(buf, base, stride, 2, -1);
            let t3 = rd(buf, base, stride, 3, -1);
            let l0 = rd(buf, base, stride, -1, 0);
            let l1 = rd(buf, base, stride, -1, 1);
            let l2 = rd(buf, base, stride, -1, 2);
            let l3 = rd(buf, base, stride, -1, 3);

            buf[pix_at(base, stride, 0, 3)] = ((l3 + 2 * l2 + l1 + 2) >> 2) as $pixel;
            let v = (l2 + 2 * l1 + l0 + 2) >> 2;
            buf[pix_at(base, stride, 0, 2)] = v as $pixel;
            buf[pix_at(base, stride, 1, 3)] = v as $pixel;
            let v = (l1 + 2 * l0 + lt + 2) >> 2;
            buf[pix_at(base, stride, 0, 1)] = v as $pixel;
            buf[pix_at(base, stride, 1, 2)] = v as $pixel;
            buf[pix_at(base, stride, 2, 3)] = v as $pixel;
            let v = (l0 + 2 * lt + t0 + 2) >> 2;
            buf[pix_at(base, stride, 0, 0)] = v as $pixel;
            buf[pix_at(base, stride, 1, 1)] = v as $pixel;
            buf[pix_at(base, stride, 2, 2)] = v as $pixel;
            buf[pix_at(base, stride, 3, 3)] = v as $pixel;
            let v = (lt + 2 * t0 + t1 + 2) >> 2;
            buf[pix_at(base, stride, 1, 0)] = v as $pixel;
            buf[pix_at(base, stride, 2, 1)] = v as $pixel;
            buf[pix_at(base, stride, 3, 2)] = v as $pixel;
            let v = (t0 + 2 * t1 + t2 + 2) >> 2;
            buf[pix_at(base, stride, 2, 0)] = v as $pixel;
            buf[pix_at(base, stride, 3, 1)] = v as $pixel;
            buf[pix_at(base, stride, 3, 0)] = ((t1 + 2 * t2 + t3 + 2) >> 2) as $pixel;
        }

        pub fn pred4x4_down_left(buf: &mut [$pixel], src: usize, topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let t0 = rd(buf, base, stride, 0, -1);
            let t1 = rd(buf, base, stride, 1, -1);
            let t2 = rd(buf, base, stride, 2, -1);
            let t3 = rd(buf, base, stride, 3, -1);
            let t4 = topright[0] as i32;
            let t5 = topright[1] as i32;
            let t6 = topright[2] as i32;
            let t7 = topright[3] as i32;

            buf[pix_at(base, stride, 0, 0)] = ((t0 + t2 + 2 * t1 + 2) >> 2) as $pixel;
            let v = (t1 + t3 + 2 * t2 + 2) >> 2;
            buf[pix_at(base, stride, 1, 0)] = v as $pixel;
            buf[pix_at(base, stride, 0, 1)] = v as $pixel;
            let v = (t2 + t4 + 2 * t3 + 2) >> 2;
            buf[pix_at(base, stride, 2, 0)] = v as $pixel;
            buf[pix_at(base, stride, 1, 1)] = v as $pixel;
            buf[pix_at(base, stride, 0, 2)] = v as $pixel;
            let v = (t3 + t5 + 2 * t4 + 2) >> 2;
            buf[pix_at(base, stride, 3, 0)] = v as $pixel;
            buf[pix_at(base, stride, 2, 1)] = v as $pixel;
            buf[pix_at(base, stride, 1, 2)] = v as $pixel;
            buf[pix_at(base, stride, 0, 3)] = v as $pixel;
            let v = (t4 + t6 + 2 * t5 + 2) >> 2;
            buf[pix_at(base, stride, 3, 1)] = v as $pixel;
            buf[pix_at(base, stride, 2, 2)] = v as $pixel;
            buf[pix_at(base, stride, 1, 3)] = v as $pixel;
            let v = (t5 + t7 + 2 * t6 + 2) >> 2;
            buf[pix_at(base, stride, 3, 2)] = v as $pixel;
            buf[pix_at(base, stride, 2, 3)] = v as $pixel;
            buf[pix_at(base, stride, 3, 3)] = ((t6 + 3 * t7 + 2) >> 2) as $pixel;
        }

        pub fn pred4x4_vertical_right(buf: &mut [$pixel], src: usize, _topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let lt = rd(buf, base, stride, -1, -1);
            let t0 = rd(buf, base, stride, 0, -1);
            let t1 = rd(buf, base, stride, 1, -1);
            let t2 = rd(buf, base, stride, 2, -1);
            let t3 = rd(buf, base, stride, 3, -1);
            let l0 = rd(buf, base, stride, -1, 0);
            let l1 = rd(buf, base, stride, -1, 1);
            let l2 = rd(buf, base, stride, -1, 2);

            let v = (lt + t0 + 1) >> 1;
            buf[pix_at(base, stride, 0, 0)] = v as $pixel;
            buf[pix_at(base, stride, 1, 2)] = v as $pixel;
            let v = (t0 + t1 + 1) >> 1;
            buf[pix_at(base, stride, 1, 0)] = v as $pixel;
            buf[pix_at(base, stride, 2, 2)] = v as $pixel;
            let v = (t1 + t2 + 1) >> 1;
            buf[pix_at(base, stride, 2, 0)] = v as $pixel;
            buf[pix_at(base, stride, 3, 2)] = v as $pixel;
            buf[pix_at(base, stride, 3, 0)] = ((t2 + t3 + 1) >> 1) as $pixel;
            let v = (l0 + 2 * lt + t0 + 2) >> 2;
            buf[pix_at(base, stride, 0, 1)] = v as $pixel;
            buf[pix_at(base, stride, 1, 3)] = v as $pixel;
            let v = (lt + 2 * t0 + t1 + 2) >> 2;
            buf[pix_at(base, stride, 1, 1)] = v as $pixel;
            buf[pix_at(base, stride, 2, 3)] = v as $pixel;
            let v = (t0 + 2 * t1 + t2 + 2) >> 2;
            buf[pix_at(base, stride, 2, 1)] = v as $pixel;
            buf[pix_at(base, stride, 3, 3)] = v as $pixel;
            buf[pix_at(base, stride, 3, 1)] = ((t1 + 2 * t2 + t3 + 2) >> 2) as $pixel;
            buf[pix_at(base, stride, 0, 2)] = ((lt + 2 * l0 + l1 + 2) >> 2) as $pixel;
            buf[pix_at(base, stride, 0, 3)] = ((l0 + 2 * l1 + l2 + 2) >> 2) as $pixel;
        }

        pub fn pred4x4_vertical_left(buf: &mut [$pixel], src: usize, topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let t0 = rd(buf, base, stride, 0, -1);
            let t1 = rd(buf, base, stride, 1, -1);
            let t2 = rd(buf, base, stride, 2, -1);
            let t3 = rd(buf, base, stride, 3, -1);
            let t4 = topright[0] as i32;
            let t5 = topright[1] as i32;
            let t6 = topright[2] as i32;

            buf[pix_at(base, stride, 0, 0)] = ((t0 + t1 + 1) >> 1) as $pixel;
            let v = (t1 + t2 + 1) >> 1;
            buf[pix_at(base, stride, 1, 0)] = v as $pixel;
            buf[pix_at(base, stride, 0, 2)] = v as $pixel;
            let v = (t2 + t3 + 1) >> 1;
            buf[pix_at(base, stride, 2, 0)] = v as $pixel;
            buf[pix_at(base, stride, 1, 2)] = v as $pixel;
            let v = (t3 + t4 + 1) >> 1;
            buf[pix_at(base, stride, 3, 0)] = v as $pixel;
            buf[pix_at(base, stride, 2, 2)] = v as $pixel;
            buf[pix_at(base, stride, 3, 2)] = ((t4 + t5 + 1) >> 1) as $pixel;
            buf[pix_at(base, stride, 0, 1)] = ((t0 + 2 * t1 + t2 + 2) >> 2) as $pixel;
            let v = (t1 + 2 * t2 + t3 + 2) >> 2;
            buf[pix_at(base, stride, 1, 1)] = v as $pixel;
            buf[pix_at(base, stride, 0, 3)] = v as $pixel;
            let v = (t2 + 2 * t3 + t4 + 2) >> 2;
            buf[pix_at(base, stride, 2, 1)] = v as $pixel;
            buf[pix_at(base, stride, 1, 3)] = v as $pixel;
            let v = (t3 + 2 * t4 + t5 + 2) >> 2;
            buf[pix_at(base, stride, 3, 1)] = v as $pixel;
            buf[pix_at(base, stride, 2, 3)] = v as $pixel;
            buf[pix_at(base, stride, 3, 3)] = ((t4 + 2 * t5 + t6 + 2) >> 2) as $pixel;
        }

        pub fn pred4x4_horizontal_up(buf: &mut [$pixel], src: usize, _topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let l0 = rd(buf, base, stride, -1, 0);
            let l1 = rd(buf, base, stride, -1, 1);
            let l2 = rd(buf, base, stride, -1, 2);
            let l3 = rd(buf, base, stride, -1, 3);

            buf[pix_at(base, stride, 0, 0)] = ((l0 + l1 + 1) >> 1) as $pixel;
            buf[pix_at(base, stride, 1, 0)] = ((l0 + 2 * l1 + l2 + 2) >> 2) as $pixel;
            let v = (l1 + l2 + 1) >> 1;
            buf[pix_at(base, stride, 2, 0)] = v as $pixel;
            buf[pix_at(base, stride, 0, 1)] = v as $pixel;
            let v = (l1 + 2 * l2 + l3 + 2) >> 2;
            buf[pix_at(base, stride, 3, 0)] = v as $pixel;
            buf[pix_at(base, stride, 1, 1)] = v as $pixel;
            buf[pix_at(base, stride, 2, 1)] = ((l2 + l3 + 1) >> 1) as $pixel;
            buf[pix_at(base, stride, 0, 2)] = ((l2 + l3 + 1) >> 1) as $pixel;
            // Upstream typo reproduced: (l2 + 2*l3 + l3 + 2) >> 2 (not l4).
            buf[pix_at(base, stride, 3, 1)] = ((l2 + 2 * l3 + l3 + 2) >> 2) as $pixel;
            buf[pix_at(base, stride, 1, 2)] = ((l2 + 2 * l3 + l3 + 2) >> 2) as $pixel;
            for &(x, y) in &[
                (3, 2),
                (1, 3),
                (0, 3),
                (2, 2),
                (2, 3),
                (3, 3),
            ] {
                buf[pix_at(base, stride, x, y)] = l3 as $pixel;
            }
        }

        pub fn pred4x4_horizontal_down(buf: &mut [$pixel], src: usize, _topright: &[$pixel], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let lt = rd(buf, base, stride, -1, -1);
            let t0 = rd(buf, base, stride, 0, -1);
            let t1 = rd(buf, base, stride, 1, -1);
            let t2 = rd(buf, base, stride, 2, -1);
            let l0 = rd(buf, base, stride, -1, 0);
            let l1 = rd(buf, base, stride, -1, 1);
            let l2 = rd(buf, base, stride, -1, 2);
            let l3 = rd(buf, base, stride, -1, 3);

            let v = (lt + l0 + 1) >> 1;
            buf[pix_at(base, stride, 0, 0)] = v as $pixel;
            buf[pix_at(base, stride, 2, 1)] = v as $pixel;
            let v = (l0 + 2 * lt + t0 + 2) >> 2;
            buf[pix_at(base, stride, 1, 0)] = v as $pixel;
            buf[pix_at(base, stride, 3, 1)] = v as $pixel;
            buf[pix_at(base, stride, 2, 0)] = ((lt + 2 * t0 + t1 + 2) >> 2) as $pixel;
            buf[pix_at(base, stride, 3, 0)] = ((t0 + 2 * t1 + t2 + 2) >> 2) as $pixel;
            let v = (l0 + l1 + 1) >> 1;
            buf[pix_at(base, stride, 0, 1)] = v as $pixel;
            buf[pix_at(base, stride, 2, 2)] = v as $pixel;
            let v = (lt + 2 * l0 + l1 + 2) >> 2;
            buf[pix_at(base, stride, 1, 1)] = v as $pixel;
            buf[pix_at(base, stride, 3, 2)] = v as $pixel;
            let v = (l1 + l2 + 1) >> 1;
            buf[pix_at(base, stride, 0, 2)] = v as $pixel;
            buf[pix_at(base, stride, 2, 3)] = v as $pixel;
            let v = (l0 + 2 * l1 + l2 + 2) >> 2;
            buf[pix_at(base, stride, 1, 2)] = v as $pixel;
            buf[pix_at(base, stride, 3, 3)] = v as $pixel;
            buf[pix_at(base, stride, 0, 3)] = ((l2 + l3 + 1) >> 1) as $pixel;
            buf[pix_at(base, stride, 1, 3)] = ((l1 + 2 * l2 + l3 + 2) >> 2) as $pixel;
        }

        // ===========================================================================
        // pred16x16 (8 functions, + 127_dc / 129_dc for 8-bit)
        // ===========================================================================

        pub fn pred16x16_vertical(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let a = rn4pa(buf, pix_at(base, stride, 0, -1));
            let b = rn4pa(buf, pix_at(base, stride, 4, -1));
            let c = rn4pa(buf, pix_at(base, stride, 8, -1));
            let d = rn4pa(buf, pix_at(base, stride, 12, -1));
            for i in 0..16 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, a);
                wn4pa(buf, row + 4, b);
                wn4pa(buf, row + 8, c);
                wn4pa(buf, row + 12, d);
            }
        }

        pub fn pred16x16_horizontal(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            for i in 0..16 {
                let a = splat(rd(buf, base, stride, -1, i));
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, a);
                wn4pa(buf, row + 4, a);
                wn4pa(buf, row + 8, a);
                wn4pa(buf, row + 12, a);
            }
        }

        /// `PREDICT_16x16_DC(v)`: write `v` to all 16 rows x 16 columns.
        #[inline]
        fn pred16x16_dc_splat(buf: &mut [$pixel], base: isize, stride: isize, v: $pixel4) {
            for i in 0..16 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, v);
                wn4pa(buf, row + 4, v);
                wn4pa(buf, row + 8, v);
                wn4pa(buf, row + 12, v);
            }
        }

        pub fn pred16x16_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let mut dc = 0i32;
            for i in 0..16 {
                dc += rd(buf, base, stride, -1, i);
            }
            for i in 0..16 {
                dc += rd(buf, base, stride, i, -1);
            }
            pred16x16_dc_splat(buf, base, stride, splat((dc + 16) >> 5));
        }

        pub fn pred16x16_left_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let mut dc = 0i32;
            for i in 0..16 {
                dc += rd(buf, base, stride, -1, i);
            }
            pred16x16_dc_splat(buf, base, stride, splat((dc + 8) >> 4));
        }

        pub fn pred16x16_top_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let mut dc = 0i32;
            for i in 0..16 {
                dc += rd(buf, base, stride, i, -1);
            }
            pred16x16_dc_splat(buf, base, stride, splat((dc + 8) >> 4));
        }

        pub fn pred16x16_128_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            pred16x16_dc_splat(buf, base, stride, splat(1 << ($bd - 1)));
        }

        /// `pred16x16_plane_compat` (C `static inline`).  `svq3` / `rv40`
        /// select the SVQ3 / RV40 H/V scaling; both 0 is the plain H.264 plane.
        pub fn pred16x16_plane_compat(
            buf: &mut [$pixel],
            src: usize,
            _stride: isize,
            svq3: i32,
            rv40: i32,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            // src0/src1/src2 are *absolute* pixel indices (C `const pixel *`),
            // so they are read with `rd(buf, 0, 1, idx, 0)` == `buf[idx]`.
            let src0 = base + 7 - stride;
            let mut src1 = base + 8 * stride - 1;
            let mut src2 = src1 - 2 * stride;
            let mut h = rd(buf, 0, 1, src0 + 1, 0) - rd(buf, 0, 1, src0 - 1, 0);
            let mut v = rd(buf, 0, 1, src1, 0) - rd(buf, 0, 1, src2, 0);
            for k in 2..=8 {
                src1 += stride;
                src2 -= stride;
                h += (k as i32) * (rd(buf, 0, 1, src0 + k, 0) - rd(buf, 0, 1, src0 - k, 0));
                v += (k as i32) * (rd(buf, 0, 1, src1, 0) - rd(buf, 0, 1, src2, 0));
            }
            if svq3 != 0 {
                h = (5 * (h / 4)) / 16;
                v = (5 * (v / 4)) / 16;
                std::mem::swap(&mut h, &mut v);
            } else if rv40 != 0 {
                h = (h + (h >> 2)) >> 4;
                v = (v + (v >> 2)) >> 4;
            } else {
                h = (5 * h + 32) >> 6;
                v = (5 * v + 32) >> 6;
            }
            let mut a = 16 * (rd(buf, 0, 1, src1, 0) + rd(buf, 0, 1, src2 + 16, 0) + 1) - 7 * (v + h);
            let mut row = base;
            for _j in 0..16 {
                let mut b = a;
                a += v;
                let mut i = -16;
                while i < 0 {
                    buf[(row + 16 + i) as usize] = clip(b >> 5);
                    buf[(row + 17 + i) as usize] = clip(b + h >> 5);
                    buf[(row + 18 + i) as usize] = clip(b + 2 * h >> 5);
                    buf[(row + 19 + i) as usize] = clip(b + 3 * h >> 5);
                    b += 4 * h;
                    i += 4;
                }
                row += stride;
            }
        }

        pub fn pred16x16_plane(buf: &mut [$pixel], src: usize, _stride: isize) {
            pred16x16_plane_compat(buf, src, _stride, 0, 0);
        }

        // ===========================================================================
        // pred8x8 / pred8x16 (7 functions each, + 127_dc / 129_dc for 8-bit)
        // ===========================================================================

        pub fn pred8x8_vertical(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let a = rn4pa(buf, pix_at(base, stride, 0, -1));
            let b = rn4pa(buf, pix_at(base, stride, 4, -1));
            for i in 0..8 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, a);
                wn4pa(buf, row + 4, b);
            }
        }

        pub fn pred8x16_vertical(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let a = rn4pa(buf, pix_at(base, stride, 0, -1));
            let b = rn4pa(buf, pix_at(base, stride, 4, -1));
            for i in 0..16 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, a);
                wn4pa(buf, row + 4, b);
            }
        }

        pub fn pred8x8_horizontal(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            for i in 0..8 {
                let a = splat(rd(buf, base, stride, -1, i));
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, a);
                wn4pa(buf, row + 4, a);
            }
        }

        pub fn pred8x16_horizontal(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            for i in 0..16 {
                let a = splat(rd(buf, base, stride, -1, i));
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, a);
                wn4pa(buf, row + 4, a);
            }
        }

        /// `PRED8x8_X(v)`: write `v` to all 8 rows x 8 columns.
        #[inline]
        fn pred8x8_dc_splat(buf: &mut [$pixel], base: isize, stride: isize, v: $pixel4) {
            for i in 0..8 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, v);
                wn4pa(buf, row + 4, v);
            }
        }

        pub fn pred8x8_128_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            pred8x8_dc_splat(buf, base, stride, splat(1 << ($bd - 1)));
        }

        pub fn pred8x16_128_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            pred8x8_128_dc(buf, src, _stride);
            pred8x8_128_dc(buf, (src as isize + 8 * stride) as usize, _stride);
        }

        pub fn pred8x8_left_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let mut dc0 = 0i32;
            let mut dc2 = 0i32;
            for i in 0..4 {
                dc0 += rd(buf, base, stride, -1, i);
                dc2 += rd(buf, base, stride, -1, i + 4);
            }
            let dc0splat = splat((dc0 + 2) >> 2);
            let dc2splat = splat((dc2 + 2) >> 2);
            for i in 0..4 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, dc0splat);
                wn4pa(buf, row + 4, dc0splat);
            }
            for i in 4..8 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, dc2splat);
                wn4pa(buf, row + 4, dc2splat);
            }
        }

        pub fn pred8x16_left_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            pred8x8_left_dc(buf, src, _stride);
            pred8x8_left_dc(buf, (src as isize + 8 * stride) as usize, _stride);
        }

        pub fn pred8x8_top_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let mut dc0 = 0i32;
            let mut dc1 = 0i32;
            for i in 0..4 {
                dc0 += rd(buf, base, stride, i, -1);
                dc1 += rd(buf, base, stride, i + 4, -1);
            }
            let dc0splat = splat((dc0 + 2) >> 2);
            let dc1splat = splat((dc1 + 2) >> 2);
            for i in 0..8 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, dc0splat);
                wn4pa(buf, row + 4, dc1splat);
            }
        }

        pub fn pred8x16_top_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let mut dc0 = 0i32;
            let mut dc1 = 0i32;
            for i in 0..4 {
                dc0 += rd(buf, base, stride, i, -1);
                dc1 += rd(buf, base, stride, i + 4, -1);
            }
            let dc0splat = splat((dc0 + 2) >> 2);
            let dc1splat = splat((dc1 + 2) >> 2);
            for i in 0..16 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, dc0splat);
                wn4pa(buf, row + 4, dc1splat);
            }
        }

        pub fn pred8x8_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let mut dc0 = 0i32;
            let mut dc1 = 0i32;
            let mut dc2 = 0i32;
            for i in 0..4 {
                dc0 += rd(buf, base, stride, -1, i) + rd(buf, base, stride, i, -1);
                dc1 += rd(buf, base, stride, i + 4, -1);
                dc2 += rd(buf, base, stride, -1, i + 4);
            }
            let dc0splat = splat((dc0 + 4) >> 3);
            let dc1splat = splat((dc1 + 2) >> 2);
            let dc2splat = splat((dc2 + 2) >> 2);
            let dc3splat = splat((dc1 + dc2 + 4) >> 3);
            for i in 0..4 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, dc0splat);
                wn4pa(buf, row + 4, dc1splat);
            }
            for i in 4..8 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, dc2splat);
                wn4pa(buf, row + 4, dc3splat);
            }
        }

        pub fn pred8x16_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let mut dc0 = 0i32;
            let mut dc1 = 0i32;
            let mut dc2 = 0i32;
            let mut dc3 = 0i32;
            let mut dc4 = 0i32;
            for i in 0..4 {
                dc0 += rd(buf, base, stride, -1, i) + rd(buf, base, stride, i, -1);
                dc1 += rd(buf, base, stride, i + 4, -1);
                dc2 += rd(buf, base, stride, -1, i + 4);
                dc3 += rd(buf, base, stride, -1, i + 8);
                dc4 += rd(buf, base, stride, -1, i + 12);
            }
            let dc0splat = splat((dc0 + 4) >> 3);
            let dc1splat = splat((dc1 + 2) >> 2);
            let dc2splat = splat((dc2 + 2) >> 2);
            let dc3splat = splat((dc1 + dc2 + 4) >> 3);
            let dc4splat = splat((dc3 + 2) >> 2);
            let dc5splat = splat((dc1 + dc3 + 4) >> 3);
            let dc6splat = splat((dc4 + 2) >> 2);
            let dc7splat = splat((dc1 + dc4 + 4) >> 3);
            for i in 0..4 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, dc0splat);
                wn4pa(buf, row + 4, dc1splat);
            }
            for i in 4..8 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, dc2splat);
                wn4pa(buf, row + 4, dc3splat);
            }
            for i in 8..12 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, dc4splat);
                wn4pa(buf, row + 4, dc5splat);
            }
            for i in 12..16 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, dc6splat);
                wn4pa(buf, row + 4, dc7splat);
            }
        }

        pub fn pred8x8_plane(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let src0 = base + 3 - stride;
            let mut src1 = base + 4 * stride - 1;
            let mut src2 = src1 - 2 * stride;
            let mut h = rd(buf, 0, 1, src0 + 1, 0) - rd(buf, 0, 1, src0 - 1, 0);
            let mut v = rd(buf, 0, 1, src1, 0) - rd(buf, 0, 1, src2, 0);
            for k in 2..=4 {
                src1 += stride;
                src2 -= stride;
                h += (k as i32) * (rd(buf, 0, 1, src0 + k, 0) - rd(buf, 0, 1, src0 - k, 0));
                v += (k as i32) * (rd(buf, 0, 1, src1, 0) - rd(buf, 0, 1, src2, 0));
            }
            h = (17 * h + 16) >> 5;
            v = (17 * v + 16) >> 5;
            let mut a = 16 * (rd(buf, 0, 1, src1, 0) + rd(buf, 0, 1, src2 + 8, 0) + 1) - 3 * (v + h);
            let mut row = base;
            for _j in 0..8 {
                let b = a;
                a += v;
                for x in 0..8 {
                    buf[(row + x as isize) as usize] = clip((b + x as i32 * h) >> 5);
                }
                row += stride;
            }
        }

        pub fn pred8x16_plane(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let src0 = base + 3 - stride;
            let mut src1 = base + 8 * stride - 1;
            let mut src2 = src1 - 2 * stride;
            let mut h = rd(buf, 0, 1, src0 + 1, 0) - rd(buf, 0, 1, src0 - 1, 0);
            let mut v = rd(buf, 0, 1, src1, 0) - rd(buf, 0, 1, src2, 0);
            for k in 2..=4 {
                src1 += stride;
                src2 -= stride;
                h += (k as i32) * (rd(buf, 0, 1, src0 + k, 0) - rd(buf, 0, 1, src0 - k, 0));
                v += (k as i32) * (rd(buf, 0, 1, src1, 0) - rd(buf, 0, 1, src2, 0));
            }
            for k in 5..=8 {
                src1 += stride;
                src2 -= stride;
                v += (k as i32) * (rd(buf, 0, 1, src1, 0) - rd(buf, 0, 1, src2, 0));
            }
            h = (17 * h + 16) >> 5;
            v = (5 * v + 32) >> 6;
            let mut a = 16 * (rd(buf, 0, 1, src1, 0) + rd(buf, 0, 1, src2 + 8, 0) + 1) - 7 * v - 3 * h;
            let mut row = base;
            for _j in 0..16 {
                let b = a;
                a += v;
                for x in 0..8 {
                    buf[(row + x as isize) as usize] = clip((b + x as i32 * h) >> 5);
                }
                row += stride;
            }
        }

        // ===========================================================================
        // pred8x8l (12 functions)
        // ===========================================================================

        /// `PREDICT_8x8_DC(v)`: write `v` to all 8 rows x 8 columns.
        #[inline]
        fn pred8x8l_dc_splat(buf: &mut [$pixel], base: isize, stride: isize, v: $pixel4) {
            for i in 0..8 {
                let row = pix_at(base, stride, 0, i);
                wn4pa(buf, row, v);
                wn4pa(buf, row + 4, v);
            }
        }

        pub fn pred8x8l_128_dc(
            buf: &mut [$pixel],
            src: usize,
            _has_topleft: i32,
            _has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            pred8x8l_dc_splat(buf, base, stride, splat(1 << ($bd - 1)));
        }

        pub fn pred8x8l_left_dc(
            buf: &mut [$pixel],
            src: usize,
            has_topleft: i32,
            _has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let l = load_left8(buf, base, stride, has_topleft);
            let dc = splat((l[0] + l[1] + l[2] + l[3] + l[4] + l[5] + l[6] + l[7] + 4) >> 3);
            pred8x8l_dc_splat(buf, base, stride, dc);
        }

        pub fn pred8x8l_top_dc(
            buf: &mut [$pixel],
            src: usize,
            has_topleft: i32,
            has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let t = load_top8(buf, base, stride, has_topleft, has_topright);
            let dc = splat((t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7] + 4) >> 3);
            pred8x8l_dc_splat(buf, base, stride, dc);
        }

        pub fn pred8x8l_dc(
            buf: &mut [$pixel],
            src: usize,
            has_topleft: i32,
            has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let l = load_left8(buf, base, stride, has_topleft);
            let t = load_top8(buf, base, stride, has_topleft, has_topright);
            let dc = splat(
                (l[0] + l[1] + l[2] + l[3] + l[4] + l[5] + l[6] + l[7]
                    + t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]
                    + 8)
                    >> 4,
            );
            pred8x8l_dc_splat(buf, base, stride, dc);
        }

        pub fn pred8x8l_horizontal(
            buf: &mut [$pixel],
            src: usize,
            has_topleft: i32,
            _has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let l = load_left8(buf, base, stride, has_topleft);
            for y in 0..8 {
                let a = splat(l[y]);
                let row = pix_at(base, stride, 0, y);
                wn4pa(buf, row, a);
                wn4pa(buf, row + 4, a);
            }
        }

        pub fn pred8x8l_vertical(
            buf: &mut [$pixel],
            src: usize,
            has_topleft: i32,
            has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let t = load_top8(buf, base, stride, has_topleft, has_topright);
            for x in 0..8 {
                buf[pix_at(base, stride, x, 0)] = t[x] as $pixel;
            }
            let a = rn4pa(buf, pix_at(base, stride, 0, 0));
            let b = rn4pa(buf, pix_at(base, stride, 4, 0));
            for y in 1..8 {
                let row = pix_at(base, stride, 0, y);
                wn4pa(buf, row, a);
                wn4pa(buf, row + 4, b);
            }
        }

        pub fn pred8x8l_down_left(
            buf: &mut [$pixel],
            src: usize,
            has_topleft: i32,
            has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let t = load_top8(buf, base, stride, has_topleft, has_topright);
            let tr = load_topright8(buf, base, stride, has_topright);
            let (t0, t1, t2, t3, t4, t5, t6, t7) =
                (t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
            let (t8, t9, t10, t11, t12, t13, t14, t15) =
                (tr[0], tr[1], tr[2], tr[3], tr[4], tr[5], tr[6], tr[7]);
            pred_put!(buf, base, stride, $pixel, (0, 0, (t0 + 2 * t1 + t2 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 1, (t1 + 2 * t2 + t3 + 2) >> 2), (1, 0, (t1 + 2 * t2 + t3 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 2, (t2 + 2 * t3 + t4 + 2) >> 2), (1, 1, (t2 + 2 * t3 + t4 + 2) >> 2), (2, 0, (t2 + 2 * t3 + t4 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 3, (t3 + 2 * t4 + t5 + 2) >> 2), (1, 2, (t3 + 2 * t4 + t5 + 2) >> 2), (2, 1, (t3 + 2 * t4 + t5 + 2) >> 2), (3, 0, (t3 + 2 * t4 + t5 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 4, (t4 + 2 * t5 + t6 + 2) >> 2), (1, 3, (t4 + 2 * t5 + t6 + 2) >> 2), (2, 2, (t4 + 2 * t5 + t6 + 2) >> 2), (3, 1, (t4 + 2 * t5 + t6 + 2) >> 2), (4, 0, (t4 + 2 * t5 + t6 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 5, (t5 + 2 * t6 + t7 + 2) >> 2), (1, 4, (t5 + 2 * t6 + t7 + 2) >> 2), (2, 3, (t5 + 2 * t6 + t7 + 2) >> 2), (3, 2, (t5 + 2 * t6 + t7 + 2) >> 2), (4, 1, (t5 + 2 * t6 + t7 + 2) >> 2), (5, 0, (t5 + 2 * t6 + t7 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 6, (t6 + 2 * t7 + t8 + 2) >> 2), (1, 5, (t6 + 2 * t7 + t8 + 2) >> 2), (2, 4, (t6 + 2 * t7 + t8 + 2) >> 2), (3, 3, (t6 + 2 * t7 + t8 + 2) >> 2), (4, 2, (t6 + 2 * t7 + t8 + 2) >> 2), (5, 1, (t6 + 2 * t7 + t8 + 2) >> 2), (6, 0, (t6 + 2 * t7 + t8 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 7, (t7 + 2 * t8 + t9 + 2) >> 2), (1, 6, (t7 + 2 * t8 + t9 + 2) >> 2), (2, 5, (t7 + 2 * t8 + t9 + 2) >> 2), (3, 4, (t7 + 2 * t8 + t9 + 2) >> 2), (4, 3, (t7 + 2 * t8 + t9 + 2) >> 2), (5, 2, (t7 + 2 * t8 + t9 + 2) >> 2), (6, 1, (t7 + 2 * t8 + t9 + 2) >> 2), (7, 0, (t7 + 2 * t8 + t9 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (1, 7, (t8 + 2 * t9 + t10 + 2) >> 2), (2, 6, (t8 + 2 * t9 + t10 + 2) >> 2), (3, 5, (t8 + 2 * t9 + t10 + 2) >> 2), (4, 4, (t8 + 2 * t9 + t10 + 2) >> 2), (5, 3, (t8 + 2 * t9 + t10 + 2) >> 2), (6, 2, (t8 + 2 * t9 + t10 + 2) >> 2), (7, 1, (t8 + 2 * t9 + t10 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (2, 7, (t9 + 2 * t10 + t11 + 2) >> 2), (3, 6, (t9 + 2 * t10 + t11 + 2) >> 2), (4, 5, (t9 + 2 * t10 + t11 + 2) >> 2), (5, 4, (t9 + 2 * t10 + t11 + 2) >> 2), (6, 3, (t9 + 2 * t10 + t11 + 2) >> 2), (7, 2, (t9 + 2 * t10 + t11 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (3, 7, (t10 + 2 * t11 + t12 + 2) >> 2), (4, 6, (t10 + 2 * t11 + t12 + 2) >> 2), (5, 5, (t10 + 2 * t11 + t12 + 2) >> 2), (6, 4, (t10 + 2 * t11 + t12 + 2) >> 2), (7, 3, (t10 + 2 * t11 + t12 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (4, 7, (t11 + 2 * t12 + t13 + 2) >> 2), (5, 6, (t11 + 2 * t12 + t13 + 2) >> 2), (6, 5, (t11 + 2 * t12 + t13 + 2) >> 2), (7, 4, (t11 + 2 * t12 + t13 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (5, 7, (t12 + 2 * t13 + t14 + 2) >> 2), (6, 6, (t12 + 2 * t13 + t14 + 2) >> 2), (7, 5, (t12 + 2 * t13 + t14 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (6, 7, (t13 + 2 * t14 + t15 + 2) >> 2), (7, 6, (t13 + 2 * t14 + t15 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (7, 7, (t14 + 3 * t15 + 2) >> 2));
        }

        pub fn pred8x8l_down_right(
            buf: &mut [$pixel],
            src: usize,
            has_topleft: i32,
            _has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let t = load_top8(buf, base, stride, has_topleft, _has_topright);
            let l = load_left8(buf, base, stride, has_topleft);
            let lt = load_topleft8(buf, base, stride);
            let (t0, t1, t2, t3, t4, t5, t6, t7) =
                (t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
            let (l0, l1, l2, l3, l4, l5, l6, l7) =
                (l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7]);
            pred_put!(buf, base, stride, $pixel, (0, 7, (l7 + 2 * l6 + l5 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 6, (l6 + 2 * l5 + l4 + 2) >> 2), (1, 7, (l6 + 2 * l5 + l4 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 5, (l5 + 2 * l4 + l3 + 2) >> 2), (1, 6, (l5 + 2 * l4 + l3 + 2) >> 2), (2, 7, (l5 + 2 * l4 + l3 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 4, (l4 + 2 * l3 + l2 + 2) >> 2), (1, 5, (l4 + 2 * l3 + l2 + 2) >> 2), (2, 6, (l4 + 2 * l3 + l2 + 2) >> 2), (3, 7, (l4 + 2 * l3 + l2 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 3, (l3 + 2 * l2 + l1 + 2) >> 2), (1, 4, (l3 + 2 * l2 + l1 + 2) >> 2), (2, 5, (l3 + 2 * l2 + l1 + 2) >> 2), (3, 6, (l3 + 2 * l2 + l1 + 2) >> 2), (4, 7, (l3 + 2 * l2 + l1 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 2, (l2 + 2 * l1 + l0 + 2) >> 2), (1, 3, (l2 + 2 * l1 + l0 + 2) >> 2), (2, 4, (l2 + 2 * l1 + l0 + 2) >> 2), (3, 5, (l2 + 2 * l1 + l0 + 2) >> 2), (4, 6, (l2 + 2 * l1 + l0 + 2) >> 2), (5, 7, (l2 + 2 * l1 + l0 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 1, (l1 + 2 * l0 + lt + 2) >> 2), (1, 2, (l1 + 2 * l0 + lt + 2) >> 2), (2, 3, (l1 + 2 * l0 + lt + 2) >> 2), (3, 4, (l1 + 2 * l0 + lt + 2) >> 2), (4, 5, (l1 + 2 * l0 + lt + 2) >> 2), (5, 6, (l1 + 2 * l0 + lt + 2) >> 2), (6, 7, (l1 + 2 * l0 + lt + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 0, (l0 + 2 * lt + t0 + 2) >> 2), (1, 1, (l0 + 2 * lt + t0 + 2) >> 2), (2, 2, (l0 + 2 * lt + t0 + 2) >> 2), (3, 3, (l0 + 2 * lt + t0 + 2) >> 2), (4, 4, (l0 + 2 * lt + t0 + 2) >> 2), (5, 5, (l0 + 2 * lt + t0 + 2) >> 2), (6, 6, (l0 + 2 * lt + t0 + 2) >> 2), (7, 7, (l0 + 2 * lt + t0 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (1, 0, (lt + 2 * t0 + t1 + 2) >> 2), (2, 1, (lt + 2 * t0 + t1 + 2) >> 2), (3, 2, (lt + 2 * t0 + t1 + 2) >> 2), (4, 3, (lt + 2 * t0 + t1 + 2) >> 2), (5, 4, (lt + 2 * t0 + t1 + 2) >> 2), (6, 5, (lt + 2 * t0 + t1 + 2) >> 2), (7, 6, (lt + 2 * t0 + t1 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (2, 0, (t0 + 2 * t1 + t2 + 2) >> 2), (3, 1, (t0 + 2 * t1 + t2 + 2) >> 2), (4, 2, (t0 + 2 * t1 + t2 + 2) >> 2), (5, 3, (t0 + 2 * t1 + t2 + 2) >> 2), (6, 4, (t0 + 2 * t1 + t2 + 2) >> 2), (7, 5, (t0 + 2 * t1 + t2 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (3, 0, (t1 + 2 * t2 + t3 + 2) >> 2), (4, 1, (t1 + 2 * t2 + t3 + 2) >> 2), (5, 2, (t1 + 2 * t2 + t3 + 2) >> 2), (6, 3, (t1 + 2 * t2 + t3 + 2) >> 2), (7, 4, (t1 + 2 * t2 + t3 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (4, 0, (t2 + 2 * t3 + t4 + 2) >> 2), (5, 1, (t2 + 2 * t3 + t4 + 2) >> 2), (6, 2, (t2 + 2 * t3 + t4 + 2) >> 2), (7, 3, (t2 + 2 * t3 + t4 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (5, 0, (t3 + 2 * t4 + t5 + 2) >> 2), (6, 1, (t3 + 2 * t4 + t5 + 2) >> 2), (7, 2, (t3 + 2 * t4 + t5 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (6, 0, (t4 + 2 * t5 + t6 + 2) >> 2), (7, 1, (t4 + 2 * t5 + t6 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (7, 0, (t5 + 2 * t6 + t7 + 2) >> 2));
        }

        pub fn pred8x8l_vertical_right(
            buf: &mut [$pixel],
            src: usize,
            has_topleft: i32,
            _has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let t = load_top8(buf, base, stride, has_topleft, _has_topright);
            let l = load_left8(buf, base, stride, has_topleft);
            let lt = load_topleft8(buf, base, stride);
            let (t0, t1, t2, t3, t4, t5, t6, t7) =
                (t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
            let (l0, l1, l2, l3, l4, l5, l6, l7) =
                (l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7]);
            pred_put!(buf, base, stride, $pixel, (0, 6, (l5 + 2 * l4 + l3 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 7, (l6 + 2 * l5 + l4 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 4, (l3 + 2 * l2 + l1 + 2) >> 2), (1, 6, (l3 + 2 * l2 + l1 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 5, (l4 + 2 * l3 + l2 + 2) >> 2), (1, 7, (l4 + 2 * l3 + l2 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 2, (l1 + 2 * l0 + lt + 2) >> 2), (1, 4, (l1 + 2 * l0 + lt + 2) >> 2), (2, 6, (l1 + 2 * l0 + lt + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 3, (l2 + 2 * l1 + l0 + 2) >> 2), (1, 5, (l2 + 2 * l1 + l0 + 2) >> 2), (2, 7, (l2 + 2 * l1 + l0 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 1, (l0 + 2 * lt + t0 + 2) >> 2), (1, 3, (l0 + 2 * lt + t0 + 2) >> 2), (2, 5, (l0 + 2 * lt + t0 + 2) >> 2), (3, 7, (l0 + 2 * lt + t0 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 0, (lt + t0 + 1) >> 1), (1, 2, (lt + t0 + 1) >> 1), (2, 4, (lt + t0 + 1) >> 1), (3, 6, (lt + t0 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 1, (lt + 2 * t0 + t1 + 2) >> 2), (2, 3, (lt + 2 * t0 + t1 + 2) >> 2), (3, 5, (lt + 2 * t0 + t1 + 2) >> 2), (4, 7, (lt + 2 * t0 + t1 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (1, 0, (t0 + t1 + 1) >> 1), (2, 2, (t0 + t1 + 1) >> 1), (3, 4, (t0 + t1 + 1) >> 1), (4, 6, (t0 + t1 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (2, 1, (t0 + 2 * t1 + t2 + 2) >> 2), (3, 3, (t0 + 2 * t1 + t2 + 2) >> 2), (4, 5, (t0 + 2 * t1 + t2 + 2) >> 2), (5, 7, (t0 + 2 * t1 + t2 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (2, 0, (t1 + t2 + 1) >> 1), (3, 2, (t1 + t2 + 1) >> 1), (4, 4, (t1 + t2 + 1) >> 1), (5, 6, (t1 + t2 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (3, 1, (t1 + 2 * t2 + t3 + 2) >> 2), (4, 3, (t1 + 2 * t2 + t3 + 2) >> 2), (5, 5, (t1 + 2 * t2 + t3 + 2) >> 2), (6, 7, (t1 + 2 * t2 + t3 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (3, 0, (t2 + t3 + 1) >> 1), (4, 2, (t2 + t3 + 1) >> 1), (5, 4, (t2 + t3 + 1) >> 1), (6, 6, (t2 + t3 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (4, 1, (t2 + 2 * t3 + t4 + 2) >> 2), (5, 3, (t2 + 2 * t3 + t4 + 2) >> 2), (6, 5, (t2 + 2 * t3 + t4 + 2) >> 2), (7, 7, (t2 + 2 * t3 + t4 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (4, 0, (t3 + t4 + 1) >> 1), (5, 2, (t3 + t4 + 1) >> 1), (6, 4, (t3 + t4 + 1) >> 1), (7, 6, (t3 + t4 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (5, 1, (t3 + 2 * t4 + t5 + 2) >> 2), (6, 3, (t3 + 2 * t4 + t5 + 2) >> 2), (7, 5, (t3 + 2 * t4 + t5 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (5, 0, (t4 + t5 + 1) >> 1), (6, 2, (t4 + t5 + 1) >> 1), (7, 4, (t4 + t5 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (6, 1, (t4 + 2 * t5 + t6 + 2) >> 2), (7, 3, (t4 + 2 * t5 + t6 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (6, 0, (t5 + t6 + 1) >> 1), (7, 2, (t5 + t6 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (7, 1, (t5 + 2 * t6 + t7 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (7, 0, (t6 + t7 + 1) >> 1));
            let _ = (l7, t7);
        }

        pub fn pred8x8l_horizontal_down(
            buf: &mut [$pixel],
            src: usize,
            has_topleft: i32,
            _has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let t = load_top8(buf, base, stride, has_topleft, _has_topright);
            let l = load_left8(buf, base, stride, has_topleft);
            let lt = load_topleft8(buf, base, stride);
            let (t0, t1, t2, t3, t4, t5, t6) =
                (t[0], t[1], t[2], t[3], t[4], t[5], t[6]);
            let (l0, l1, l2, l3, l4, l5, l6, l7) =
                (l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7]);
            pred_put!(buf, base, stride, $pixel, (0, 7, (l6 + l7 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 7, (l5 + 2 * l6 + l7 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 6, (l5 + l6 + 1) >> 1), (2, 7, (l5 + l6 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 6, (l4 + 2 * l5 + l6 + 2) >> 2), (3, 7, (l4 + 2 * l5 + l6 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 5, (l4 + l5 + 1) >> 1), (2, 6, (l4 + l5 + 1) >> 1), (4, 7, (l4 + l5 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 5, (l3 + 2 * l4 + l5 + 2) >> 2), (3, 6, (l3 + 2 * l4 + l5 + 2) >> 2), (5, 7, (l3 + 2 * l4 + l5 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 4, (l3 + l4 + 1) >> 1), (2, 5, (l3 + l4 + 1) >> 1), (4, 6, (l3 + l4 + 1) >> 1), (6, 7, (l3 + l4 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 4, (l2 + 2 * l3 + l4 + 2) >> 2), (3, 5, (l2 + 2 * l3 + l4 + 2) >> 2), (5, 6, (l2 + 2 * l3 + l4 + 2) >> 2), (7, 7, (l2 + 2 * l3 + l4 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 3, (l2 + l3 + 1) >> 1), (2, 4, (l2 + l3 + 1) >> 1), (4, 5, (l2 + l3 + 1) >> 1), (6, 6, (l2 + l3 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 3, (l1 + 2 * l2 + l3 + 2) >> 2), (3, 4, (l1 + 2 * l2 + l3 + 2) >> 2), (5, 5, (l1 + 2 * l2 + l3 + 2) >> 2), (7, 6, (l1 + 2 * l2 + l3 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 2, (l1 + l2 + 1) >> 1), (2, 3, (l1 + l2 + 1) >> 1), (4, 4, (l1 + l2 + 1) >> 1), (6, 5, (l1 + l2 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 2, (l0 + 2 * l1 + l2 + 2) >> 2), (3, 3, (l0 + 2 * l1 + l2 + 2) >> 2), (5, 4, (l0 + 2 * l1 + l2 + 2) >> 2), (7, 5, (l0 + 2 * l1 + l2 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 1, (l0 + l1 + 1) >> 1), (2, 2, (l0 + l1 + 1) >> 1), (4, 3, (l0 + l1 + 1) >> 1), (6, 4, (l0 + l1 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 1, (lt + 2 * l0 + l1 + 2) >> 2), (3, 2, (lt + 2 * l0 + l1 + 2) >> 2), (5, 3, (lt + 2 * l0 + l1 + 2) >> 2), (7, 4, (lt + 2 * l0 + l1 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 0, (lt + l0 + 1) >> 1), (2, 1, (lt + l0 + 1) >> 1), (4, 2, (lt + l0 + 1) >> 1), (6, 3, (lt + l0 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 0, (l0 + 2 * lt + t0 + 2) >> 2), (3, 1, (l0 + 2 * lt + t0 + 2) >> 2), (5, 2, (l0 + 2 * lt + t0 + 2) >> 2), (7, 3, (l0 + 2 * lt + t0 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (2, 0, (t1 + 2 * t0 + lt + 2) >> 2), (4, 1, (t1 + 2 * t0 + lt + 2) >> 2), (6, 2, (t1 + 2 * t0 + lt + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (3, 0, (t2 + 2 * t1 + t0 + 2) >> 2), (5, 1, (t2 + 2 * t1 + t0 + 2) >> 2), (7, 2, (t2 + 2 * t1 + t0 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (4, 0, (t3 + 2 * t2 + t1 + 2) >> 2), (6, 1, (t3 + 2 * t2 + t1 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (5, 0, (t4 + 2 * t3 + t2 + 2) >> 2), (7, 1, (t4 + 2 * t3 + t2 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (6, 0, (t5 + 2 * t4 + t3 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (7, 0, (t6 + 2 * t5 + t4 + 2) >> 2));
        }

        pub fn pred8x8l_vertical_left(
            buf: &mut [$pixel],
            src: usize,
            _has_topleft: i32,
            has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let t = load_top8(buf, base, stride, _has_topleft, has_topright);
            let tr = load_topright8(buf, base, stride, has_topright);
            let (t0, t1, t2, t3, t4, t5, t6, t7) =
                (t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
            let (t8, t9, t10, t11, t12) = (tr[0], tr[1], tr[2], tr[3], tr[4]);
            pred_put!(buf, base, stride, $pixel, (0, 0, (t0 + t1 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (0, 1, (t0 + 2 * t1 + t2 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 2, (t1 + t2 + 1) >> 1), (1, 0, (t1 + t2 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (0, 3, (t1 + 2 * t2 + t3 + 2) >> 2), (1, 1, (t1 + 2 * t2 + t3 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 4, (t2 + t3 + 1) >> 1), (1, 2, (t2 + t3 + 1) >> 1), (2, 0, (t2 + t3 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (0, 5, (t2 + 2 * t3 + t4 + 2) >> 2), (1, 3, (t2 + 2 * t3 + t4 + 2) >> 2), (2, 1, (t2 + 2 * t3 + t4 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 6, (t3 + t4 + 1) >> 1), (1, 4, (t3 + t4 + 1) >> 1), (2, 2, (t3 + t4 + 1) >> 1), (3, 0, (t3 + t4 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (0, 7, (t3 + 2 * t4 + t5 + 2) >> 2), (1, 5, (t3 + 2 * t4 + t5 + 2) >> 2), (2, 3, (t3 + 2 * t4 + t5 + 2) >> 2), (3, 1, (t3 + 2 * t4 + t5 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (1, 6, (t4 + t5 + 1) >> 1), (2, 4, (t4 + t5 + 1) >> 1), (3, 2, (t4 + t5 + 1) >> 1), (4, 0, (t4 + t5 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 7, (t4 + 2 * t5 + t6 + 2) >> 2), (2, 5, (t4 + 2 * t5 + t6 + 2) >> 2), (3, 3, (t4 + 2 * t5 + t6 + 2) >> 2), (4, 1, (t4 + 2 * t5 + t6 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (2, 6, (t5 + t6 + 1) >> 1), (3, 4, (t5 + t6 + 1) >> 1), (4, 2, (t5 + t6 + 1) >> 1), (5, 0, (t5 + t6 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (2, 7, (t5 + 2 * t6 + t7 + 2) >> 2), (3, 5, (t5 + 2 * t6 + t7 + 2) >> 2), (4, 3, (t5 + 2 * t6 + t7 + 2) >> 2), (5, 1, (t5 + 2 * t6 + t7 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (3, 6, (t6 + t7 + 1) >> 1), (4, 4, (t6 + t7 + 1) >> 1), (5, 2, (t6 + t7 + 1) >> 1), (6, 0, (t6 + t7 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (3, 7, (t6 + 2 * t7 + t8 + 2) >> 2), (4, 5, (t6 + 2 * t7 + t8 + 2) >> 2), (5, 3, (t6 + 2 * t7 + t8 + 2) >> 2), (6, 1, (t6 + 2 * t7 + t8 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (4, 6, (t7 + t8 + 1) >> 1), (5, 4, (t7 + t8 + 1) >> 1), (6, 2, (t7 + t8 + 1) >> 1), (7, 0, (t7 + t8 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (4, 7, (t7 + 2 * t8 + t9 + 2) >> 2), (5, 5, (t7 + 2 * t8 + t9 + 2) >> 2), (6, 3, (t7 + 2 * t8 + t9 + 2) >> 2), (7, 1, (t7 + 2 * t8 + t9 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (5, 6, (t8 + t9 + 1) >> 1), (6, 4, (t8 + t9 + 1) >> 1), (7, 2, (t8 + t9 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (5, 7, (t8 + 2 * t9 + t10 + 2) >> 2), (6, 5, (t8 + 2 * t9 + t10 + 2) >> 2), (7, 3, (t8 + 2 * t9 + t10 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (6, 6, (t9 + t10 + 1) >> 1), (7, 4, (t9 + t10 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (6, 7, (t9 + 2 * t10 + t11 + 2) >> 2), (7, 5, (t9 + 2 * t10 + t11 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (7, 6, (t10 + t11 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (7, 7, (t10 + 2 * t11 + t12 + 2) >> 2));
        }

        pub fn pred8x8l_horizontal_up(
            buf: &mut [$pixel],
            src: usize,
            has_topleft: i32,
            _has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let l = load_left8(buf, base, stride, has_topleft);
            let (l0, l1, l2, l3, l4, l5, l6, l7) =
                (l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7]);
            pred_put!(buf, base, stride, $pixel, (0, 0, (l0 + l1 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 0, (l0 + 2 * l1 + l2 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 1, (l1 + l2 + 1) >> 1), (2, 0, (l1 + l2 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 1, (l1 + 2 * l2 + l3 + 2) >> 2), (3, 0, (l1 + 2 * l2 + l3 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 2, (l2 + l3 + 1) >> 1), (2, 1, (l2 + l3 + 1) >> 1), (4, 0, (l2 + l3 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 2, (l2 + 2 * l3 + l4 + 2) >> 2), (3, 1, (l2 + 2 * l3 + l4 + 2) >> 2), (5, 0, (l2 + 2 * l3 + l4 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 3, (l3 + l4 + 1) >> 1), (2, 2, (l3 + l4 + 1) >> 1), (4, 1, (l3 + l4 + 1) >> 1), (6, 0, (l3 + l4 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 3, (l3 + 2 * l4 + l5 + 2) >> 2), (3, 2, (l3 + 2 * l4 + l5 + 2) >> 2), (5, 1, (l3 + 2 * l4 + l5 + 2) >> 2), (7, 0, (l3 + 2 * l4 + l5 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 4, (l4 + l5 + 1) >> 1), (2, 3, (l4 + l5 + 1) >> 1), (4, 2, (l4 + l5 + 1) >> 1), (6, 1, (l4 + l5 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 4, (l4 + 2 * l5 + l6 + 2) >> 2), (3, 3, (l4 + 2 * l5 + l6 + 2) >> 2), (5, 2, (l4 + 2 * l5 + l6 + 2) >> 2), (7, 1, (l4 + 2 * l5 + l6 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 5, (l5 + l6 + 1) >> 1), (2, 4, (l5 + l6 + 1) >> 1), (4, 3, (l5 + l6 + 1) >> 1), (6, 2, (l5 + l6 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 5, (l5 + 2 * l6 + l7 + 2) >> 2), (3, 4, (l5 + 2 * l6 + l7 + 2) >> 2), (5, 3, (l5 + 2 * l6 + l7 + 2) >> 2), (7, 2, (l5 + 2 * l6 + l7 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 6, (l6 + l7 + 1) >> 1), (2, 5, (l6 + l7 + 1) >> 1), (4, 4, (l6 + l7 + 1) >> 1), (6, 3, (l6 + l7 + 1) >> 1));
            pred_put!(buf, base, stride, $pixel, (1, 6, (l6 + 3 * l7 + 2) >> 2), (3, 5, (l6 + 3 * l7 + 2) >> 2), (5, 4, (l6 + 3 * l7 + 2) >> 2), (7, 3, (l6 + 3 * l7 + 2) >> 2));
            pred_put!(buf, base, stride, $pixel, (0, 7, l7), (1, 7, l7), (2, 6, l7), (2, 7, l7), (3, 6, l7), (3, 7, l7), (4, 5, l7), (4, 6, l7), (4, 7, l7), (5, 5, l7), (5, 6, l7), (5, 7, l7), (6, 4, l7), (6, 5, l7), (6, 6, l7), (6, 7, l7), (7, 4, l7), (7, 5, l7), (7, 6, l7), (7, 7, l7));
        }

        // ===========================================================================
        // pred8x8l filter_add (2 functions)
        // ===========================================================================

        pub fn pred8x8l_vertical_filter_add(
            buf: &mut [$pixel],
            src: usize,
            block: &mut [$dct],
            has_topleft: i32,
            has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let t = load_top8(buf, base, stride, has_topleft, has_topright);
            for i in 0..8 {
                let mut v = t[i] as $pixel;
                for j in 0..7 {
                    v = (v as i32).wrapping_add(block[j * 8 + i] as i32) as $pixel;
                    buf[pix_at(base, stride, i, j)] = v;
                }
                buf[pix_at(base, stride, i, 7)] =
                    (v as i32).wrapping_add(block[56 + i] as i32) as $pixel;
            }
            block.fill(0);
        }

        pub fn pred8x8l_horizontal_filter_add(
            buf: &mut [$pixel],
            src: usize,
            block: &mut [$dct],
            has_topleft: i32,
            _has_topright: i32,
            _stride: isize,
        ) {
            let stride = _stride >> $shift;
            let base = src as isize;
            let l = load_left8(buf, base, stride, has_topleft);
            for i in 0..8 {
                let mut v = l[i] as $pixel;
                for j in 0..7 {
                    v = (v as i32).wrapping_add(block[i * 8 + j] as i32) as $pixel;
                    buf[pix_at(base, stride, j, i)] = v;
                }
                buf[pix_at(base, stride, 7, i)] =
                    (v as i32).wrapping_add(block[i * 8 + 7] as i32) as $pixel;
            }
            block.fill(0);
        }

        // ===========================================================================
        // pred4x4 / pred8x8l add (residual) variants
        // ===========================================================================

        pub fn pred4x4_vertical_add(buf: &mut [$pixel], src: usize, block: &mut [$dct], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            for i in 0..4 {
                let mut v = buf[pix_at(base, stride, i, -1)];
                for j in 0..3 {
                    v = (v as i32).wrapping_add(block[j * 4 + i] as i32) as $pixel;
                    buf[pix_at(base, stride, i, j)] = v;
                }
                buf[pix_at(base, stride, i, 3)] =
                    (v as i32).wrapping_add(block[12 + i] as i32) as $pixel;
            }
            block.fill(0);
        }

        pub fn pred4x4_horizontal_add(buf: &mut [$pixel], src: usize, block: &mut [$dct], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            for i in 0..4 {
                let mut v = buf[pix_at(base, stride, -1, i)];
                for j in 0..3 {
                    v = (v as i32).wrapping_add(block[i * 4 + j] as i32) as $pixel;
                    buf[pix_at(base, stride, j, i)] = v;
                }
                buf[pix_at(base, stride, 3, i)] =
                    (v as i32).wrapping_add(block[i * 4 + 3] as i32) as $pixel;
            }
            block.fill(0);
        }

        pub fn pred8x8l_vertical_add(buf: &mut [$pixel], src: usize, block: &mut [$dct], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            for i in 0..8 {
                let mut v = buf[pix_at(base, stride, i, -1)];
                for j in 0..7 {
                    v = (v as i32).wrapping_add(block[j * 8 + i] as i32) as $pixel;
                    buf[pix_at(base, stride, i, j)] = v;
                }
                buf[pix_at(base, stride, i, 7)] =
                    (v as i32).wrapping_add(block[56 + i] as i32) as $pixel;
            }
            block.fill(0);
        }

        pub fn pred8x8l_horizontal_add(buf: &mut [$pixel], src: usize, block: &mut [$dct], _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            for i in 0..8 {
                let mut v = buf[pix_at(base, stride, -1, i)];
                for j in 0..7 {
                    v = (v as i32).wrapping_add(block[i * 8 + j] as i32) as $pixel;
                    buf[pix_at(base, stride, j, i)] = v;
                }
                buf[pix_at(base, stride, 7, i)] =
                    (v as i32).wrapping_add(block[i * 8 + 7] as i32) as $pixel;
            }
            block.fill(0);
        }

        pub fn pred16x16_vertical_add(
            buf: &mut [$pixel],
            src: usize,
            block_offset: &[i32],
            block: &mut [$dct],
            _stride: isize,
        ) {
            for i in 0..16 {
                let sub_src = (src as isize + (block_offset[i] as isize >> $shift)) as usize;
                pred4x4_vertical_add(buf, sub_src, &mut block[i * 16..i * 16 + 16], _stride);
            }
        }

        pub fn pred16x16_horizontal_add(
            buf: &mut [$pixel],
            src: usize,
            block_offset: &[i32],
            block: &mut [$dct],
            _stride: isize,
        ) {
            for i in 0..16 {
                let sub_src = (src as isize + (block_offset[i] as isize >> $shift)) as usize;
                pred4x4_horizontal_add(buf, sub_src, &mut block[i * 16..i * 16 + 16], _stride);
            }
        }

        pub fn pred8x8_vertical_add(
            buf: &mut [$pixel],
            src: usize,
            block_offset: &[i32],
            block: &mut [$dct],
            _stride: isize,
        ) {
            for i in 0..4 {
                let sub_src = (src as isize + (block_offset[i] as isize >> $shift)) as usize;
                pred4x4_vertical_add(buf, sub_src, &mut block[i * 16..i * 16 + 16], _stride);
            }
        }

        pub fn pred8x16_vertical_add(
            buf: &mut [$pixel],
            src: usize,
            block_offset: &[i32],
            block: &mut [$dct],
            _stride: isize,
        ) {
            for i in 0..4 {
                let sub_src = (src as isize + (block_offset[i] as isize >> $shift)) as usize;
                pred4x4_vertical_add(buf, sub_src, &mut block[i * 16..i * 16 + 16], _stride);
            }
            for i in 4..8 {
                let sub_src = (src as isize + (block_offset[i + 4] as isize >> $shift)) as usize;
                pred4x4_vertical_add(buf, sub_src, &mut block[i * 16..i * 16 + 16], _stride);
            }
        }

        pub fn pred8x8_horizontal_add(
            buf: &mut [$pixel],
            src: usize,
            block_offset: &[i32],
            block: &mut [$dct],
            _stride: isize,
        ) {
            for i in 0..4 {
                let sub_src = (src as isize + (block_offset[i] as isize >> $shift)) as usize;
                pred4x4_horizontal_add(buf, sub_src, &mut block[i * 16..i * 16 + 16], _stride);
            }
        }

        pub fn pred8x16_horizontal_add(
            buf: &mut [$pixel],
            src: usize,
            block_offset: &[i32],
            block: &mut [$dct],
            _stride: isize,
        ) {
            for i in 0..4 {
                let sub_src = (src as isize + (block_offset[i] as isize >> $shift)) as usize;
                pred4x4_horizontal_add(buf, sub_src, &mut block[i * 16..i * 16 + 16], _stride);
            }
            for i in 4..8 {
                let sub_src = (src as isize + (block_offset[i + 4] as isize >> $shift)) as usize;
                pred4x4_horizontal_add(buf, sub_src, &mut block[i * 16..i * 16 + 16], _stride);
            }
        }

        // ===========================================================================
        // mad_cow DC chains (FUNC, not FUNCC)
        // ===========================================================================

        pub fn pred8x8_mad_cow_dc_l0t(buf: &mut [$pixel], src: usize, _stride: isize) {
            pred8x8_top_dc(buf, src, _stride);
            pred4x4_dc(buf, src, &[], _stride);
        }

        pub fn pred8x16_mad_cow_dc_l0t(buf: &mut [$pixel], src: usize, _stride: isize) {
            pred8x16_top_dc(buf, src, _stride);
            pred4x4_dc(buf, src, &[], _stride);
        }

        pub fn pred8x8_mad_cow_dc_0lt(buf: &mut [$pixel], src: usize, _stride: isize) {
            pred8x8_dc(buf, src, _stride);
            pred4x4_top_dc(buf, src, &[], _stride);
        }

        pub fn pred8x16_mad_cow_dc_0lt(buf: &mut [$pixel], src: usize, _stride: isize) {
            pred8x16_dc(buf, src, _stride);
            pred4x4_top_dc(buf, src, &[], _stride);
        }

        pub fn pred8x8_mad_cow_dc_l00(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            pred8x8_left_dc(buf, src, _stride);
            pred4x4_128_dc(buf, (base + 4 * stride) as usize, &[], _stride);
            pred4x4_128_dc(buf, (base + 4 * stride + 4) as usize, &[], _stride);
        }

        pub fn pred8x16_mad_cow_dc_l00(buf: &mut [$pixel], src: usize, _stride: isize) {
            let stride = _stride >> $shift;
            let base = src as isize;
            pred8x16_left_dc(buf, src, _stride);
            pred4x4_128_dc(buf, (base + 4 * stride) as usize, &[], _stride);
            pred4x4_128_dc(buf, (base + 4 * stride + 4) as usize, &[], _stride);
        }

        pub fn pred8x8_mad_cow_dc_0l0(buf: &mut [$pixel], src: usize, _stride: isize) {
            let base = src as isize;
            pred8x8_left_dc(buf, src, _stride);
            pred4x4_128_dc(buf, base as usize, &[], _stride);
            pred4x4_128_dc(buf, (base + 4) as usize, &[], _stride);
        }

        pub fn pred8x16_mad_cow_dc_0l0(buf: &mut [$pixel], src: usize, _stride: isize) {
            let base = src as isize;
            pred8x16_left_dc(buf, src, _stride);
            pred4x4_128_dc(buf, base as usize, &[], _stride);
            pred4x4_128_dc(buf, (base + 4) as usize, &[], _stride);
        }
    };
}

/// The four `BIT_DEPTH == 8`-only DC constants (`#if BIT_DEPTH == 8` in the
/// C template): `pred16x16_127_dc` / `pred16x16_129_dc` / `pred8x8_127_dc` /
/// `pred8x8_129_dc`.  Invoked only inside [`d8`], where the `impl_depth_module`
/// helpers (`splat`, `pred16x16_dc_splat`, `pred8x8_dc_splat`) are in scope.
macro_rules! impl_depth8_extra {
    ($pixel:ty) => {
        pub fn pred16x16_127_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let base = src as isize;
            pred16x16_dc_splat(buf, base, _stride, splat(((1 << 7) - 1) as i32));
        }
        pub fn pred16x16_129_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let base = src as isize;
            pred16x16_dc_splat(buf, base, _stride, splat(((1 << 7) + 1) as i32));
        }
        pub fn pred8x8_127_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let base = src as isize;
            pred8x8_dc_splat(buf, base, _stride, splat(((1 << 7) - 1) as i32));
        }
        pub fn pred8x8_129_dc(buf: &mut [$pixel], src: usize, _stride: isize) {
            let base = src as isize;
            pred8x8_dc_splat(buf, base, _stride, splat(((1 << 7) + 1) as i32));
        }
    };
}

pub mod d8 {
    impl_depth_module!(u8, u32, i16, 8, 0, 8, 0x0101_0101u32);
    impl_depth8_extra!(u8);
}
pub mod d9 {
    impl_depth_module!(u16, u64, i32, 16, 1, 9, 0x0001_0001_0001_0001u64);
}
pub mod d10 {
    impl_depth_module!(u16, u64, i32, 16, 1, 10, 0x0001_0001_0001_0001u64);
}
pub mod d12 {
    impl_depth_module!(u16, u64, i32, 16, 1, 12, 0x0001_0001_0001_0001u64);
}
pub mod d14 {
    impl_depth_module!(u16, u64, i32, 16, 1, 14, 0x0001_0001_0001_0001u64);
}

// ===========================================================================
// Unit tests (scalar sanity / known-answer).  The exhaustive bit-exact oracle
// is tests/oracle_video_h264pred_template.rs (gcc verbatim-C harness).
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// 16-wide d8 grid, 4x4 block at (4,4).  `stride` is a pixel count
    /// (cast to `isize` at the call sites).
    fn d8_grid() -> (Vec<u8>, usize, usize) {
        let buf = vec![0u8; 16 * 16];
        (buf, 4 + 4 * 16, 16)
    }

    #[test]
    fn pred4x4_dc_known_answer() {
        let (mut buf, src, stride) = d8_grid();
        // top row (y=3, x=4..7) = 10,20,30,40 ; left col (x=3, y=4..7) = 50,60,70,80
        for (i, v) in [10u8, 20, 30, 40].into_iter().enumerate() {
            buf[3 * 16 + 4 + i] = v;
        }
        for (i, v) in [50u8, 60, 70, 80].into_iter().enumerate() {
            buf[(4 + i) * 16 + 3] = v;
        }
        d8::pred4x4_dc(&mut buf, src, &[], stride as isize);
        // dc = (100 + 260 + 4) >> 3 = 45
        for y in 4..8 {
            for x in 4..8 {
                assert_eq!(buf[y * 16 + x], 45, "pixel ({x},{y})");
            }
        }
    }

    #[test]
    fn pred4x4_vertical_horizontal_copy() {
        let (mut buf, src, stride) = d8_grid();
        for i in 0..4 {
            buf[3 * 16 + 4 + i] = (i + 1) as u8; // top
            buf[(4 + i) * 16 + 3] = (10 + i) as u8; // left
        }
        d8::pred4x4_vertical(&mut buf, src, &[], stride as isize);
        for y in 4..8 {
            for x in 0..4 {
                assert_eq!(buf[y * 16 + 4 + x], (x + 1) as u8);
            }
        }
        d8::pred4x4_horizontal(&mut buf, src, &[], stride as isize);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(buf[(4 + y) * 16 + 4 + x], (10 + y) as u8);
            }
        }
    }

    #[test]
    fn dc_128_all_depths() {
        // 4x4 / 8x8 / 16x16 128_dc fill with 1 << (bd-1).
        let mut b8 = vec![0u8; 16 * 16];
        d8::pred4x4_128_dc(&mut b8, 4 + 4 * 16, &[], 16);
        d8::pred8x8_128_dc(&mut b8, 0, 16);
        d8::pred16x16_128_dc(&mut b8, 0, 16);
        assert!(b8.iter().all(|&v| v == 128));

        let mut b14 = vec![0u16; 16 * 16];
        d14::pred4x4_128_dc(&mut b14, 4 + 4 * 16, &[], 32);
        d14::pred8x8_128_dc(&mut b14, 0, 32);
        d14::pred16x16_128_dc(&mut b14, 0, 32);
        assert!(b14.iter().all(|&v| v == 8192));

        for (bd, val) in [(9u32, 256u16), (10, 512), (12, 2048)] {
            let mut b = vec![0u16; 16 * 16];
            match bd {
                9 => d9::pred16x16_128_dc(&mut b, 0, 32),
                10 => d10::pred16x16_128_dc(&mut b, 0, 32),
                12 => d12::pred16x16_128_dc(&mut b, 0, 32),
                _ => unreachable!(),
            }
            assert!(b.iter().all(|&v| v == val), "bd {bd}");
        }
    }

    #[test]
    fn plane_constant_boundary() {
        // A constant boundary (top = left = C) gives H = V = 0 and a flat
        // plane output == C for every bit depth.
        let c8 = 77u8;
        let mut b8 = vec![c8; 32 * 32];
        d8::pred16x16_plane(&mut b8, 4 + 4 * 32, 32);
        for y in 4..20 {
            for x in 4..20 {
                assert_eq!(b8[y * 32 + x], c8);
            }
        }
        let c14 = 3000u16;
        let mut b14 = vec![c14; 32 * 32];
        d14::pred16x16_plane(&mut b14, 4 + 4 * 32, 64);
        for y in 4..20 {
            for x in 4..20 {
                assert_eq!(b14[y * 32 + x], c14);
            }
        }
    }

    #[test]
    fn add_zeroes_block() {
        let (mut buf, src, stride) = d8_grid();
        let mut blk = [7i16; 16];
        d8::pred4x4_vertical_add(&mut buf, src, &mut blk, stride as isize);
        assert!(blk.iter().all(|&v| v == 0), "4x4 vertical_add must zero block");
        let mut blk = [7i16; 16];
        d8::pred4x4_horizontal_add(&mut buf, src, &mut blk, stride as isize);
        assert!(blk.iter().all(|&v| v == 0), "4x4 horizontal_add must zero block");

        let mut b14 = vec![0u16; 16 * 16];
        let mut blk = [7i32; 16];
        d14::pred4x4_vertical_add(&mut b14, 4 + 4 * 16, &mut blk, 32);
        assert!(blk.iter().all(|&v| v == 0));
        let mut blk = [7i32; 64];
        d14::pred8x8l_vertical_add(&mut b14, 4 * 16, &mut blk, 32);
        assert!(blk.iter().all(|&v| v == 0));
    }

    #[test]
    fn add_wrapping_truncation() {
        // v is a pixel: each residual add truncates to u8 (wrapping).
        let (mut buf, src, stride) = d8_grid();
        buf[src - stride] = 250; // pixel above the block (column 0)
        let mut blk = [10i16; 16]; // 250 + 10 = 260 -> 4 (u8 wrap)
        d8::pred4x4_vertical_add(&mut buf, src, &mut blk, stride as isize);
        // column 0: v = 250; +10 -> 4; +10 -> 14; +10 -> 24; +10 -> 34
        assert_eq!(buf[src], 4);
        assert_eq!(buf[src + stride], 14);
        assert_eq!(buf[src + 2 * stride], 24);
        assert_eq!(buf[src + 3 * stride], 34);
    }

    #[test]
    fn stride_zero_aliasing() {
        // stride 0 aliases every row onto the same bytes; the C sequential
        // read-modify-write order is reproduced.
        let mut buf = vec![0u8; 16];
        buf[3] = 5; // left column (x = -1 relative to src = 4)
        d8::pred4x4_horizontal(&mut buf, 4, &[], 0);
        // stride 0: all 4 rows alias buf[4]; left column buf[3] is replicated.
        assert_eq!(buf[4], 5);
    }

    #[test]
    fn horizontal_up_upstream_typo() {
        // pred4x4_horizontal_up reproduces the upstream typo
        // (l2 + 2*l3 + l3 + 2) >> 2 == (l2 + 3*l3 + 2) >> 2.
        let (mut buf, src, stride) = d8_grid();
        for (i, v) in [1u8, 2, 3, 4].into_iter().enumerate() {
            buf[(4 + i) * 16 + 3] = v; // l0..l3 = 1,2,3,4
        }
        d8::pred4x4_horizontal_up(&mut buf, src, &[], stride as isize);
        // (l2 + 3*l3 + 2) >> 2 = (3 + 12 + 2) >> 2 = 17 >> 2 = 4
        assert_eq!(buf[src + stride + 3], 4); // (3,1)
        assert_eq!(buf[src + 2 * stride + 1], 4); // (1,2)
        // tail cells are l3 = 4
        assert_eq!(buf[src + 3 * stride + 3], 4);
    }

    #[test]
    fn pred8x16_add_reads_offset_i_plus_4() {
        // Regression for the upstream quirk: pred8x16_*_add index the second
        // half of the sub-blocks with block_offset[i + 4] (i = 4..8), i.e.
        // byte-offsets 8..11, NOT 4..7.  bo[4..7] is a decoy pointing at a
        // sentinel region; the output must follow bo[8..11] and leave the
        // sentinel untouched.  (The oracle covers the i+4 indexing bit-exactly;
        // this pins it against future "simplification".)
        //
        // 8x16 block at (0,4) in an 8-wide grid, 2x4 sub-blocks, src = 32.
        const W: usize = 8;
        const H: usize = 28;
        let mut buf = vec![0xAAu8; W * H];
        for x in 0..W {
            buf[3 * W + x] = 0; // top border (row above the block)
        }
        let bo: [i32; 16] = [
            0, 4, 32, 36,        // 0..3   top half (sub0..3), rel to src=32
            128, 132, 160, 164,  // 4..7   DECOY -> sentinel rows 20,20,24,24
            64, 68, 96, 100,     // 8..11  bottom half (sub4..7), rel to src=32
            0, 0, 0, 0,          // 12..15 unused
        ];
        let mut blk = [0i16; 128]; // residuals 0 -> output == border == 0
        d8::pred8x16_vertical_add(&mut buf, 32, &bo, &mut blk, W as isize);
        for y in 4..20 {
            for x in 0..W {
                assert_eq!(buf[y * W + x], 0, "block ({x},{y})");
            }
        }
        for y in 20..H {
            for x in 0..W {
                assert_eq!(buf[y * W + x], 0xAA, "sentinel ({x},{y}) must not be written");
            }
        }
        assert!(blk.iter().all(|&v| v == 0), "block must be zeroed");

        let mut blk = [0i16; 128];
        d8::pred8x16_horizontal_add(&mut buf, 32, &bo, &mut blk, W as isize);
        assert!(blk.iter().all(|&v| v == 0));
    }

    #[test]
    fn cross_depth_constant_input() {
        // For a constant input C, pred4x4_vertical / dc / 128_dc reproduce C
        // (or the dc average) identically across bit depths.
        let c = 100i32;
        let mut b8 = vec![c as u8; 64];
        d8::pred4x4_vertical(&mut b8, 18, &[], 8);
        assert!(b8.iter().all(|&v| v == c as u8));

        let mut b14 = vec![c as u16; 64];
        d14::pred4x4_vertical(&mut b14, 18, &[], 16);
        assert!(b14.iter().all(|&v| v == c as u16));
    }
}
