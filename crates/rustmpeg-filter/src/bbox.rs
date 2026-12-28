//! `libavfilter/bbox.c` — bounding-box detection (FFmpeg release/9.1).
//!
//! Literal port of the `BBOX(type, name)` macro instances `bbox_8()` /
//! `bbox_16()` and the public dispatcher `ff_calculate_bounding_box()`
//! from `libavfilter/bbox.h`. The scan is a direct translation of the C
//! `goto`-based nested loops: the left/right bounds index
//! `data[y * linesize + x]` directly, the top/bottom bounds walk a row
//! pointer that advances by `linesize`. Integer arithmetic is 32-bit
//! wrapping (C compiled with `-fwrapv`); a miss (no pixel `> min_val`)
//! returns 0 and leaves `bbox` untouched, a hit returns 1 and writes
//! `x1`/`y1`/`x2`/`y2`.
//!
//! Safety model: the C `const uint8_t *` / `const uint16_t *` parameters
//! become `&[u8]` / `&[u16]` slices. `linesize`/`w`/`h` stay `i32` to
//! match the C `int` — the loop sentinels (`w - 1`, `end_x >= start_x`)
//! and the `depth <= 8` dispatch depend on signed arithmetic. `linesize`
//! must be non-negative: the crate forbids `unsafe`, so a negative
//! stride cannot be expressed as a slice view. Out-of-range indices
//! panic, the safe equivalent of the C out-of-bounds read.
//!
//! The 16-bit dispatch (`depth > 8`) reinterprets the byte buffer as
//! native-endian `u16` samples, exactly like the C
//! `(const uint16_t *)data` cast; `linesize / 2` truncates toward zero
//! like C. An odd-length buffer drops its final byte (C would read it as
//! part of a `uint16_t`, which is out of bounds anyway).

/// `FFBoundingBox` from `libavfilter/bbox.h`.
///
/// Field order matches the C struct (`int x1, x2, y1, y2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FFBoundingBox {
    pub x1: i32,
    pub x2: i32,
    pub y1: i32,
    pub y2: i32,
}

/// The `BBOX(type, name)` macro from `bbox.c`, instantiated for `u8` and
/// `u16`. Each instance is the literal C scan: left bound, right bound,
/// top bound, bottom bound, then the four field writes.
macro_rules! bbox {
    ($name:ident, $ty:ty) => {
        /// One instantiation of the `BBOX(type, name)` scan macro.
        ///
        /// Returns 1 when at least one pixel is `> min_val` (and fills
        /// `bbox` with the smallest enclosing rectangle), 0 otherwise
        /// (`bbox` is not modified).
        pub fn $name(
            bbox: &mut FFBoundingBox,
            data: &[$ty],
            linesize: i32,
            w: i32,
            h: i32,
            min_val: i32,
        ) -> i32 {
            // left bound
            let mut start_x = 0i32;
            'outl: while start_x < w {
                let mut y = 0i32;
                while y < h {
                    let idx = y.wrapping_mul(linesize).wrapping_add(start_x);
                    if i32::from(data[idx as usize]) > min_val {
                        break 'outl;
                    }
                    y += 1;
                }
                start_x += 1;
            }
            if start_x == w {
                // no points found
                return 0;
            }

            // right bound
            let mut end_x = w.wrapping_sub(1);
            'outr: while end_x >= start_x {
                let mut y = 0i32;
                while y < h {
                    let idx = y.wrapping_mul(linesize).wrapping_add(end_x);
                    if i32::from(data[idx as usize]) > min_val {
                        break 'outr;
                    }
                    y += 1;
                }
                end_x = end_x.wrapping_sub(1);
            }

            // top bound
            let mut start_y = 0i32;
            let mut line = 0i32;
            'outt: while start_y < h {
                let mut x = 0i32;
                while x < w {
                    let idx = line.wrapping_add(x);
                    if i32::from(data[idx as usize]) > min_val {
                        break 'outt;
                    }
                    x += 1;
                }
                line = line.wrapping_add(linesize);
                start_y += 1;
            }

            // bottom bound
            let mut end_y = h.wrapping_sub(1);
            let mut line = h.wrapping_sub(1).wrapping_mul(linesize);
            'outb: while end_y >= start_y {
                let mut x = 0i32;
                while x < w {
                    let idx = line.wrapping_add(x);
                    if i32::from(data[idx as usize]) > min_val {
                        break 'outb;
                    }
                    x += 1;
                }
                line = line.wrapping_sub(linesize);
                end_y = end_y.wrapping_sub(1);
            }

            bbox.x1 = start_x;
            bbox.y1 = start_y;
            bbox.x2 = end_x;
            bbox.y2 = end_y;
            1
        }
    };
}

bbox!(bbox_8, u8);
bbox!(bbox_16, u16);

/// `ff_calculate_bounding_box()` from `libavfilter/bbox.c`.
///
/// Dispatches on `depth`: `depth <= 8` runs the 8-bit scan, anything
/// else the 16-bit scan (with `linesize / 2`). Returns 1 when at least
/// one pixel is `> min_val` (and fills `bbox`), 0 otherwise (`bbox` is
/// not modified).
pub fn ff_calculate_bounding_box(
    bbox: &mut FFBoundingBox,
    data: &[u8],
    linesize: i32,
    w: i32,
    h: i32,
    min_val: i32,
    depth: i32,
) -> i32 {
    if depth <= 8 {
        bbox_8(bbox, data, linesize, w, h, min_val)
    } else {
        // C: bbox_16(bbox, (const uint16_t *)data, linesize / 2, w, h, min_val).
        // Safe native-endian reinterpretation of the byte buffer (the crate
        // forbids `unsafe`, so no pointer cast).
        let samples: Vec<u16> = data
            .chunks_exact(2)
            .map(|c| u16::from_ne_bytes([c[0], c[1]]))
            .collect();
        bbox_16(bbox, &samples, linesize / 2, w, h, min_val)
    }
}
