//! `libavcodec/intrax8dsp.c` + `libavcodec/intrax8dsp.h` - literal port.
//!
//! IntraX8 (Intel Indeo X8 / "IntraX8" codec) spatial prediction, edge setup
//! and the intra block loop filter. Pure CPU, 8-bit pixels only.
//!
//! # C-to-Rust mapping
//!
//! * `x8_setup_spatial_compensation`, `spatial_compensation_0..11`,
//!   `x8_loop_filter`, `x8_h_loop_filter`, `x8_v_loop_filter` are `static`
//!   in C and only reachable through [`IntraX8DSPContext`] (installed by
//!   [`ff_intrax8dsp_init`]). They are exposed here as `pub` so callers and
//!   the oracle can invoke them directly.
//! * The C functions take a raw `src` / `ptr` pointer into the middle of a
//!   frame and read *before* it (left column `src-1`, top rows `src-stride`,
//!   `src-2*stride`, and `ptr[-5*a_stride]`). A safe Rust slice cannot index
//!   negative offsets, so [`x8_setup_spatial_compensation`],
//!   [`x8_h_loop_filter`] and [`x8_v_loop_filter`] take an extra `src_off`
//!   argument: the byte index of the C pointer within the supplied slice. The
//!   slice must therefore cover the surrounding context (at least
//!   `2*stride` bytes before `src_off` for the setup routine, and
//!   `5*a_stride` bytes before `src_off` for the loop filter).
//! * `spatial_compensation_0..11` read only the 41-byte edge buffer produced
//!   by the setup routine (`area1..area6+8`, all non-negative offsets) and
//!   write an 8x8 block at `dst` with `stride`; no `src_off` is needed.
//! * `x8_h_loop_filter` maps to `x8_loop_filter(src, stride, 1, qscale)` and
//!   `x8_v_loop_filter` to `x8_loop_filter(src, 1, stride, qscale)`.
//!
//! # Traps preserved from C
//!
//! * `left_sum` / `top_sum` in `spatial_compensation_0` are `uint16_t` and
//!   accumulate with **16-bit wraparound**; the final `(uint32_t) .. >> 16`
//!   is a logical shift of a wrapping 32-bit sum, truncated to `u8`.
//! * `x8_setup_spatial_compensation`'s `memset(dst, avg, n)` converts the
//!   `int avg` to `unsigned char` (truncation mod 256).
//! * The loop filter's `ptr[-1*a_stride] -= x` / `ptr[0] += x` are `uint8_t`
//!   compound assignments (truncation mod 256); `x` is sign-applied via
//!   `(x ^ sign) - sign` with `sign = m >> 31`.
//! * `spatial_compensation_5` / `_7` use `FFMIN` / branch predicates that
//!   index the edge buffer at non-obvious offsets (ported literally).
//!
//! # Documented limits
//!
//! * Out-of-range context reads panic (slice bounds) instead of the C
//!   undefined behaviour. Valid frame layouts are identical.
//! * No SIMD overrides exist for IntraX8 in upstream; the C reference is the
//!   only implementation.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::missing_panics_doc
)]

/// `FFMIN` (`libavutil/common.h`).
#[inline]
fn ffmin(a: i32, b: i32) -> i32 {
    if a > b { b } else { a }
}
/// `FFMAX` (`libavutil/common.h`).
#[inline]
fn ffmax(a: i32, b: i32) -> i32 {
    if a < b { b } else { a }
}
/// `FFABS` (`libavutil/common.h`).
#[inline]
fn ffabs(a: i32) -> i32 {
    if a >= 0 { a } else { -a }
}

/// Edge-buffer area offsets (the comment block at the top of intrax8dsp.c).
///
/// ```text
///  * area positions, #3 is 1 pixel only, other are 8 pixels
///  *    |66666666|
///  *   3|44444444|55555555|
///  * - -+--------+--------+
///  * 1 2|XXXXXXXX|
///  * 1 2|XXXXXXXX|  (8 rows)
///  * ^-start
/// ```
const AREA1: usize = 0;
const AREA2: usize = 8;
const AREA3: usize = 8 + 8;
const AREA4: usize = 8 + 8 + 1;
const AREA5: usize = 8 + 8 + 1 + 8;
const AREA6: usize = 8 + 8 + 1 + 16;

/// `zero_prediction_weights[64 * 2]` (verbatim).
pub const ZERO_PREDICTION_WEIGHTS: [u16; 128] = [
    640, 640, 669, 480, 708, 354, 748, 257,
    792, 198, 760, 143, 808, 101, 772, 72,
    480, 669, 537, 537, 598, 416, 661, 316,
    719, 250, 707, 185, 768, 134, 745, 97,
    354, 708, 416, 598, 488, 488, 564, 388,
    634, 317, 642, 241, 716, 179, 706, 132,
    257, 748, 316, 661, 388, 564, 469, 469,
    543, 395, 571, 311, 655, 238, 660, 180,
    198, 792, 250, 719, 317, 634, 395, 543,
    469, 469, 507, 380, 597, 299, 616, 231,
    161, 855, 206, 788, 266, 710, 340, 623,
    411, 548, 455, 455, 548, 366, 576, 288,
    122, 972, 159, 914, 211, 842, 276, 758,
    341, 682, 389, 584, 483, 483, 520, 390,
    110, 1172, 144, 1107, 193, 1028, 254, 932,
    317, 846, 366, 731, 458, 611, 499, 499,
];

/// `x8_setup_spatial_compensation` (`static` in C).
///
/// Collects the left column / top rows statistics and fills the 41-byte edge
/// buffer `dst` for the `spatial_compensation_*` routines. `src_off` is the
/// byte index of the C `src` pointer inside `src`.
pub fn x8_setup_spatial_compensation(
    src: &[u8],
    src_off: isize,
    dst: &mut [u8],
    stride: isize,
    range: &mut i32,
    psum: &mut i32,
    edges: i32,
) {
    if (edges & 3) == 3 {
        *psum = 0x80 * (8 + 1 + 8 + 2);
        *range = 0;
        dst[..16 + 1 + 16 + 8].fill(0x80);
        // this triggers flat_dc for sure. flat_dc avoids all (other)
        // prediction modes, but requires dc_level decoding.
        return;
    }

    let mut min_pix: i32 = 256;
    let mut max_pix: i32 = -1;
    let mut sum: i32 = 0;

    if (edges & 1) == 0 {
        // (mb_x != 0) // there is previous block on this row
        let mut ptr = src_off - 1; // left column, area 2
        for i in (0..8).rev() {
            let c = src[(ptr - 1) as usize]; // area1, same mb as area2
            dst[AREA1 + i] = c;
            let c = src[ptr as usize];

            sum += c as i32;
            min_pix = ffmin(min_pix, c as i32);
            max_pix = ffmax(max_pix, c as i32);
            dst[AREA2 + i] = c;

            ptr += stride;
        }
    }

    if (edges & 2) == 0 {
        // (mb_y != 0) // there is row above
        let ptr = src_off - stride; // top line
        let mut c = 0u8;
        for i in 0..8 {
            c = src[(ptr + i as isize) as usize];
            sum += c as i32;
            min_pix = ffmin(min_pix, c as i32);
            max_pix = ffmax(max_pix, c as i32);
        }
        if (edges & 4) != 0 {
            // last block on the row?
            dst[AREA5..AREA5 + 8].fill(c); // set with last pixel fr
            dst[AREA4..AREA4 + 8].copy_from_slice(&src[ptr as usize..ptr as usize + 8]);
        } else {
            dst[AREA4..AREA4 + 16].copy_from_slice(&src[ptr as usize..ptr as usize + 16]); // both area4 and 5
        }
        // area6 always present in the above block
        let p2 = ptr - stride;
        dst[AREA6..AREA6 + 8].copy_from_slice(&src[p2 as usize..p2 as usize + 8]);
    }

    // now calculate the stuff we need
    if (edges & 3) != 0 {
        // mb_x == 0 || mb_y == 0
        let avg = (sum + 4) >> 3;

        if (edges & 1) != 0 {
            // (mb_x == 0) implies mb_y != 0
            memset_u8(&mut dst[AREA1..AREA1 + 8 + 8 + 1], avg); // areas 1, 2, 3 are averaged
        } else {
            // implies y == 0 x != 0
            memset_u8(&mut dst[AREA3..AREA3 + 1 + 16 + 8], avg); // areas 3, 4, 5, 6
        }
        sum += avg * 9;
    } else {
        // the edge pixel, in the top line and left column
        let c = src[(src_off - 1 - stride) as usize];
        dst[AREA3] = c;
        sum += c as i32;
        // edge pixel is not part of the min/max
    }

    *range = max_pix - min_pix;
    sum += dst[AREA5] as i32 + dst[AREA5 + 1] as i32;
    *psum = sum;
}

/// `memset(dst, avg, n)` with `int avg` -> `unsigned char` truncation.
#[inline]
fn memset_u8(dst: &mut [u8], avg: i32) {
    let v = avg as u8;
    dst.fill(v);
}

/// `spatial_compensation_0` (`static` in C).
pub fn spatial_compensation_0(src: &[u8], dst: &mut [u8], stride: isize) {
    let mut left_sum = [[0u16; 8]; 2];
    let mut top_sum = [[0u16; 8]; 2];

    for i in 0..8 {
        let a = (src[AREA2 + 7 - i] as i32) << 4;
        for j in 0..8 {
            let p = (i as i32 - j as i32).unsigned_abs();
            left_sum[(p & 1) as usize][j] = left_sum[(p & 1) as usize][j]
                .wrapping_add((a >> (p >> 1)) as u16);
        }
    }

    for i in 0..8 {
        let a = (src[AREA4 + i] as i32) << 4;
        for j in 0..8 {
            let p = (i as i32 - j as i32).unsigned_abs();
            top_sum[(p & 1) as usize][j] = top_sum[(p & 1) as usize][j]
                .wrapping_add((a >> (p >> 1)) as u16);
        }
    }
    for i in 8..10 {
        let a = (src[AREA4 + i] as i32) << 4;
        for j in 5..8 {
            let p = (i as i32 - j as i32).unsigned_abs();
            top_sum[(p & 1) as usize][j] = top_sum[(p & 1) as usize][j]
                .wrapping_add((a >> (p >> 1)) as u16);
        }
    }
    for i in 10..12 {
        let a = (src[AREA4 + i] as i32) << 4;
        for j in 7..8 {
            let p = (i as i32 - j as i32).unsigned_abs();
            top_sum[(p & 1) as usize][j] = top_sum[(p & 1) as usize][j]
                .wrapping_add((a >> (p >> 1)) as u16);
        }
    }

    for i in 0..8 {
        top_sum[0][i] = top_sum[0][i].wrapping_add(
            (((top_sum[1][i] as i32) * 181 + 128) >> 8) as u16,
        ); // 181 is sqrt(2)/2
        left_sum[0][i] = left_sum[0][i].wrapping_add(
            (((left_sum[1][i] as i32) * 181 + 128) >> 8) as u16,
        );
    }

    for y in 0..8 {
        for x in 0..8 {
            let v = ((top_sum[0][x] as u32)
                .wrapping_mul(ZERO_PREDICTION_WEIGHTS[y * 16 + x * 2 + 0] as u32))
            .wrapping_add((left_sum[0][y] as u32)
                .wrapping_mul(ZERO_PREDICTION_WEIGHTS[y * 16 + x * 2 + 1] as u32))
            .wrapping_add(0x8000)
            >> 16;
            dst[(y as isize * stride + x as isize) as usize] = v as u8;
        }
    }
}

/// `spatial_compensation_1`.
pub fn spatial_compensation_1(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        for x in 0..8 {
            let s = AREA4 + ffmin(2 * y as i32 + x as i32 + 2, 15) as usize;
            dst[(y as isize * stride + x as isize) as usize] = src[s];
        }
    }
}

/// `spatial_compensation_2` (`AV_COPY64U`).
pub fn spatial_compensation_2(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        let o = (y as isize * stride) as usize;
        let s = AREA4 + 1 + y;
        dst[o..o + 8].copy_from_slice(&src[s..s + 8]);
    }
}

/// `spatial_compensation_3` (`AV_COPY64U`).
pub fn spatial_compensation_3(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        let o = (y as isize * stride) as usize;
        let s = AREA4 + ((y + 1) >> 1);
        dst[o..o + 8].copy_from_slice(&src[s..s + 8]);
    }
}

/// `spatial_compensation_4`.
pub fn spatial_compensation_4(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        for x in 0..8 {
            let v = (src[AREA4 + x] as i32 + src[AREA6 + x] as i32 + 1) >> 1;
            dst[(y as isize * stride + x as isize) as usize] = v as u8;
        }
    }
}

/// `spatial_compensation_5`.
pub fn spatial_compensation_5(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        for x in 0..8 {
            // The two index expressions are evaluated in `i32` (as in C) so
            // that `2*x - y` / `x - (y+1)/2` can be negative before the area
            // base is added; a `usize` subtraction would underflow.
            let v = if (2 * x as i32 - y as i32) < 0 {
                src[(AREA2 as i32 + 9 + 2 * x as i32 - y as i32) as usize]
            } else {
                src[(AREA4 as i32 + x as i32 - ((y as i32 + 1) >> 1)) as usize]
            };
            dst[(y as isize * stride + x as isize) as usize] = v;
        }
    }
}

/// `spatial_compensation_6` (`AV_COPY64U`).
pub fn spatial_compensation_6(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        let o = (y as isize * stride) as usize;
        let s = AREA3 - y;
        dst[o..o + 8].copy_from_slice(&src[s..s + 8]);
    }
}

/// `spatial_compensation_7`.
pub fn spatial_compensation_7(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        for x in 0..8 {
            let v = if (x as i32 - 2 * y as i32) > 0 {
                let a = src[AREA3 - 1 + x - 2 * y] as i32;
                let b = src[AREA3 + x - 2 * y] as i32;
                ((a + b + 1) >> 1) as u8
            } else {
                src[AREA2 + 8 - y + (x >> 1)]
            };
            dst[(y as isize * stride + x as isize) as usize] = v;
        }
    }
}

/// `spatial_compensation_8`.
pub fn spatial_compensation_8(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        for x in 0..8 {
            let v = (src[AREA1 + 7 - y] as i32 + src[AREA2 + 7 - y] as i32 + 1) >> 1;
            dst[(y as isize * stride + x as isize) as usize] = v as u8;
        }
    }
}

/// `spatial_compensation_9`.
pub fn spatial_compensation_9(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        for x in 0..8 {
            let s = AREA2 + 6 - ffmin(x as i32 + y as i32, 6) as usize;
            dst[(y as isize * stride + x as isize) as usize] = src[s];
        }
    }
}

/// `spatial_compensation_10`.
pub fn spatial_compensation_10(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        for x in 0..8 {
            let v = (src[AREA2 + 7 - y] as i32 * (8 - x as i32)
                + src[AREA4 + x] as i32 * x as i32
                + 4)
                >> 3;
            dst[(y as isize * stride + x as isize) as usize] = v as u8;
        }
    }
}

/// `spatial_compensation_11`.
pub fn spatial_compensation_11(src: &[u8], dst: &mut [u8], stride: isize) {
    for y in 0..8 {
        for x in 0..8 {
            let v = (src[AREA2 + 7 - y] as i32 * y as i32
                + src[AREA4 + x] as i32 * (8 - y as i32)
                + 4)
                >> 3;
            dst[(y as isize * stride + x as isize) as usize] = v as u8;
        }
    }
}

/// `x8_loop_filter` (`static` in C). `ptr_off` is the byte index of the C
/// `ptr` argument; `a_stride` / `b_stride` are the C parameters.
pub fn x8_loop_filter(
    ptr: &mut [u8],
    ptr_off: isize,
    a_stride: isize,
    b_stride: isize,
    quant: i32,
) {
    let ql = (quant + 10) >> 3;
    let mut base = ptr_off;

    for _ in 0..8 {
        let b = base;
        let a = a_stride;
        let p0 = ptr[(b - 5 * a) as usize] as i32;
        let p1 = ptr[(b - 4 * a) as usize] as i32;
        let p2 = ptr[(b - 3 * a) as usize] as i32;
        let p3 = ptr[(b - 2 * a) as usize] as i32;
        let p4 = ptr[(b - 1 * a) as usize] as i32;
        let p5 = ptr[b as usize] as i32;
        let p6 = ptr[(b + 1 * a) as usize] as i32;
        let p7 = ptr[(b + 2 * a) as usize] as i32;
        let p8 = ptr[(b + 3 * a) as usize] as i32;
        let p9 = ptr[(b + 4 * a) as usize] as i32;

        let mut t = (ffabs(p1 - p2) <= ql) as i32
            + (ffabs(p2 - p3) <= ql) as i32
            + (ffabs(p3 - p4) <= ql) as i32
            + (ffabs(p4 - p5) <= ql) as i32;

        // You need at least 1 to be able to reach a total score of 6.
        if t > 0 {
            t += (ffabs(p5 - p6) <= ql) as i32
                + (ffabs(p6 - p7) <= ql) as i32
                + (ffabs(p7 - p8) <= ql) as i32
                + (ffabs(p8 - p9) <= ql) as i32
                + (ffabs(p0 - p1) <= ql) as i32;
            if t >= 6 {
                let mut min;
                let mut max;

                min = p1;
                max = p1;
                min = ffmin(min, p3);
                max = ffmax(max, p3);
                min = ffmin(min, p5);
                max = ffmax(max, p5);
                min = ffmin(min, p8);
                max = ffmax(max, p8);
                if max - min < quant.wrapping_mul(2) {
                    // early stop
                    min = ffmin(min, p2);
                    max = ffmax(max, p2);
                    min = ffmin(min, p4);
                    max = ffmax(max, p4);
                    min = ffmin(min, p6);
                    max = ffmax(max, p6);
                    min = ffmin(min, p7);
                    max = ffmax(max, p7);
                    if max - min < quant.wrapping_mul(2) {
                        ptr[(b - 2 * a) as usize] = ((4 * p2 + 3 * p3 + 1 * p7 + 4) >> 3) as u8;
                        ptr[(b - 1 * a) as usize] = ((3 * p2 + 3 * p4 + 2 * p7 + 4) >> 3) as u8;
                        ptr[b as usize] = ((2 * p2 + 3 * p5 + 3 * p7 + 4) >> 3) as u8;
                        ptr[(b + 1 * a) as usize] = ((1 * p2 + 3 * p6 + 4 * p7 + 4) >> 3) as u8;
                        base += b_stride;
                        continue;
                    }
                }
            }
        }
        {
            let x0 = (2 * p3 - 5 * p4 + 5 * p5 - 2 * p6 + 4) >> 3;
            if ffabs(x0) < quant {
                let x1 = (2 * p1 - 5 * p2 + 5 * p3 - 2 * p4 + 4) >> 3;
                let x2 = (2 * p5 - 5 * p6 + 5 * p7 - 2 * p8 + 4) >> 3;

                let x = ffabs(x0) - ffmin(ffabs(x1), ffabs(x2));
                let m = p4 - p5;

                if x > 0 && (m ^ x0) < 0 {
                    let sign = m >> 31;
                    let mut m = (m ^ sign) - sign; // abs(m)
                    m >>= 1;

                    let mut x = 5 * x >> 3;

                    if x > m {
                        x = m;
                    }

                    let x = (x ^ sign) - sign;

                    let i0 = (b - 1 * a) as usize;
                    ptr[i0] = (ptr[i0] as i32 - x) as u8;
                    ptr[b as usize] = (ptr[b as usize] as i32 + x) as u8;
                }
            }
        }
        base += b_stride;
    }
}

/// `x8_h_loop_filter` = `x8_loop_filter(src, stride, 1, qscale)`.
pub fn x8_h_loop_filter(src: &mut [u8], src_off: isize, stride: isize, qscale: i32) {
    x8_loop_filter(src, src_off, stride, 1, qscale);
}

/// `x8_v_loop_filter` = `x8_loop_filter(src, 1, stride, qscale)`.
pub fn x8_v_loop_filter(src: &mut [u8], src_off: isize, stride: isize, qscale: i32) {
    x8_loop_filter(src, src_off, 1, stride, qscale);
}

/// `spatial_compensation` callback (`const uint8_t *src, uint8_t *dst,
/// ptrdiff_t stride`).
pub type SpatialCompensationFn = fn(src: &[u8], dst: &mut [u8], stride: isize);
/// `setup_spatial_compensation` callback (with the safe-Rust `src_off`).
pub type SetupSpatialCompensationFn = fn(
    src: &[u8],
    src_off: isize,
    dst: &mut [u8],
    stride: isize,
    range: &mut i32,
    psum: &mut i32,
    edges: i32,
);
/// `h_loop_filter` / `v_loop_filter` callback (with the safe-Rust `src_off`).
pub type LoopFilterFn = fn(src: &mut [u8], src_off: isize, stride: isize, qscale: i32);

/// `IntraX8DSPContext` (`intrax8dsp.h`).
#[derive(Clone, Copy)]
pub struct IntraX8DSPContext {
    pub v_loop_filter: LoopFilterFn,
    pub h_loop_filter: LoopFilterFn,
    pub spatial_compensation: [SpatialCompensationFn; 12],
    pub setup_spatial_compensation: SetupSpatialCompensationFn,
}

impl Default for IntraX8DSPContext {
    fn default() -> Self {
        let mut c = Self {
            v_loop_filter: x8_v_loop_filter,
            h_loop_filter: x8_h_loop_filter,
            spatial_compensation: [spatial_compensation_0; 12],
            setup_spatial_compensation: x8_setup_spatial_compensation,
        };
        ff_intrax8dsp_init(&mut c);
        c
    }
}

/// `av_cold void ff_intrax8dsp_init(IntraX8DSPContext *dsp)`.
pub fn ff_intrax8dsp_init(dsp: &mut IntraX8DSPContext) {
    dsp.h_loop_filter = x8_h_loop_filter;
    dsp.v_loop_filter = x8_v_loop_filter;
    dsp.setup_spatial_compensation = x8_setup_spatial_compensation;
    dsp.spatial_compensation[0] = spatial_compensation_0;
    dsp.spatial_compensation[1] = spatial_compensation_1;
    dsp.spatial_compensation[2] = spatial_compensation_2;
    dsp.spatial_compensation[3] = spatial_compensation_3;
    dsp.spatial_compensation[4] = spatial_compensation_4;
    dsp.spatial_compensation[5] = spatial_compensation_5;
    dsp.spatial_compensation[6] = spatial_compensation_6;
    dsp.spatial_compensation[7] = spatial_compensation_7;
    dsp.spatial_compensation[8] = spatial_compensation_8;
    dsp.spatial_compensation[9] = spatial_compensation_9;
    dsp.spatial_compensation[10] = spatial_compensation_10;
    dsp.spatial_compensation[11] = spatial_compensation_11;
}
