//! Electronic Arts IDCT - literal port of `libavcodec/eaidct.c`
//! (release/9.1).
//!
//! `ff_ea_idct_put_c` is the 8x8 inverse DCT shared by the EA TGQ/TQI/MAD
//! decoders (`eatgq`, `eatqi`, `eamad`). The column pass writes into an
//! `int16_t` temp block; the row pass clips `(x >> 4)` to `[0, 255]` before
//! storing. All arithmetic is plain C `int` (i32) with arithmetic shifts;
//! the only intentional wrap is `block[0] += 4` assigned back to `int16_t`.

/// `ASQRT` - `(1/sqrt(2)) << 8`.
const ASQRT: i32 = 181;
/// `A4` - `cos(pi/8) * sqrt(2) << 9`.
const A4: i32 = 669;
/// `A2` - `sin(pi/8) * sqrt(2) << 9`.
const A2: i32 = 277;
/// `A5` - `sin(pi/8) << 9`.
const A5: i32 = 196;

/// `av_clip_uint8`.
#[inline]
fn clip_uint8(a: i32) -> u8 {
    if (a as u32) < 256 {
        a as u8
    } else if a < 0 {
        0
    } else {
        255
    }
}

/// `IDCT_TRANSFORM(dest, s0..s7, d0..d7, munge, src)`.
///
/// `src_idx` is the source index vector; the eight results are returned in
/// `d0..d7` order with `munge` already applied.
#[inline]
fn idct_transform(src: &[i16; 64], src_idx: [usize; 8], munge: fn(i32) -> i32) -> [i32; 8] {
    let s = |i: usize| src[src_idx[i]] as i32;
    let a1 = s(1) + s(7);
    let a7 = s(1) - s(7);
    let a5 = s(5) + s(3);
    let a3 = s(5) - s(3);
    let a2 = s(2) + s(6);
    let a6 = (ASQRT * (s(2) - s(6))) >> 8;
    let a0 = s(0) + s(4);
    let a4 = s(0) - s(4);
    let t = ((A4 - A5) * a7 - A5 * a3) >> 9;
    let b0 = t + a1 + a5;
    let b1 = t + ((ASQRT * (a1 - a5)) >> 8);
    let u = ((A2 + A5) * a3 + A5 * a7) >> 9;
    let b2 = u + ((ASQRT * (a1 - a5)) >> 8);
    let b3 = u;
    let vals = [
        a0 + a2 + a6 + b0,
        a4 + a6 + b1,
        a4 - a6 + b2,
        a0 - a2 - a6 + b3,
        a0 - a2 - a6 - b3,
        a4 - a6 - b2,
        a4 + a6 - b1,
        a0 + a2 + a6 - b0,
    ];
    let mut out = [0i32; 8];
    for i in 0..8 {
        out[i] = munge(vals[i]);
    }
    out
}

/// `MUNGE_NONE`.
fn munge_none(x: i32) -> i32 {
    x
}

/// `MUNGE_8BIT`: `av_clip_uint8((x) >> 4)`.
fn munge_8bit(x: i32) -> i32 {
    clip_uint8(x >> 4) as i32
}

/// `ea_idct_col`: one column of the 8x8 block (stride 8), writing back into
/// the transposed temp block.
fn ea_idct_col(temp: &mut [i16; 64], i: usize, block: &[i16; 64]) {
    let mut col = [0i16; 64];
    for k in 0..8 {
        col[k * 8] = block[i + k * 8];
    }
    if (col[8] | col[16] | col[24] | col[32] | col[40] | col[48] | col[56]) == 0 {
        for k in 0..8 {
            temp[i + k * 8] = col[0];
        }
    } else {
        let out = idct_transform(&col, [0, 8, 16, 24, 32, 40, 48, 56], munge_none);
        for k in 0..8 {
            temp[i + k * 8] = out[k] as i16;
        }
    }
}

/// `ff_ea_idct_put_c`: full 8x8 EA IDCT into `dst` with `linesize` bytes per
/// row. `block[0]` is biased by 4 in place.
pub fn ff_ea_idct_put(dst: &mut [u8], linesize: usize, block: &mut [i16; 64]) {
    block[0] = block[0].wrapping_add(4);
    let mut temp = [0i16; 64];
    for i in 0..8 {
        ea_idct_col(&mut temp, i, block);
    }
    for i in 0..8 {
        let mut row = [0i16; 64];
        row[..8].copy_from_slice(&temp[8 * i..8 * i + 8]);
        let out = idct_transform(&row, [0, 1, 2, 3, 4, 5, 6, 7], munge_8bit);
        for j in 0..8 {
            if let Some(p) = dst.get_mut(i * linesize + j) {
                *p = out[j] as u8;
            }
        }
    }
}
