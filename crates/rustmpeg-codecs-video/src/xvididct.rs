//! Xvid MPEG-4 IDCT - literal port of `libavcodec/xvididct.c`
//! (release/9.1).
//!
//! "Walken IDCT", an alternative IDCT implementation for decoding
//! compatibility whose error profile matches the MMX/MMXEXT/SSE2 Xvid
//! kernels. Row passes use the `TAB04/TAB17/TAB26/TAB35` constants and wrap
//! in `unsigned` arithmetic; the column pass is a fixed-point butterfly with
//! `MULT(c, x, n) = (int)((c * (unsigned)x)) >> n`.
//!
//! The C registration glue (`ff_xvid_idct_init`) fills an `IDCTDSPContext`;
//! this crate has no such context, so [`IdctDsp`] mirrors the four fields the
//! function actually touches and the port keeps the exact assignments.

/// `ROW_SHIFT`.
const ROW_SHIFT: u32 = 11;
/// `COL_SHIFT`.
const COL_SHIFT: u32 = 6;

const RND0: i32 = 65536;
const RND1: i32 = 3597;
const RND2: i32 = 2260;
const RND3: i32 = 1203;
const RND4: i32 = 0;
const RND5: i32 = 120;
const RND6: i32 = 512;
const RND7: i32 = 512;

const TAB04: [i32; 7] = [22725, 21407, 19266, 16384, 12873, 8867, 4520];
const TAB17: [i32; 7] = [31521, 29692, 26722, 22725, 17855, 12299, 6270];
const TAB26: [i32; 7] = [29692, 27969, 25172, 21407, 16819, 11585, 5906];
const TAB35: [i32; 7] = [26722, 25172, 22654, 19266, 15137, 10426, 5315];

/// `idct_row`: one 8-sample row, in place. Returns false for an all-zero
/// row (the caller's `rows` bitmask then stays clear).
fn idct_row(input: &mut [i16], tab: &[i32; 7], rnd: i32) -> bool {
    let c1 = tab[0] as u32;
    let c2 = tab[1] as u32;
    let c3 = tab[2] as u32;
    let c4 = tab[3] as u32;
    let c5 = tab[4] as u32;
    let c6 = tab[5] as u32;
    let c7 = tab[6] as u32;

    let right = (input[5] as i32) | (input[6] as i32) | (input[7] as i32);
    let left = (input[1] as i32) | (input[2] as i32) | (input[3] as i32);
    if !(right != 0 || input[4] != 0) {
        let k = c4
            .wrapping_mul(input[0] as u32)
            .wrapping_add(rnd as u32);
        if left != 0 {
            let a0 = k.wrapping_add(c2.wrapping_mul(input[2] as u32));
            let a1 = k.wrapping_add(c6.wrapping_mul(input[2] as u32));
            let a2 = k.wrapping_sub(c6.wrapping_mul(input[2] as u32));
            let a3 = k.wrapping_sub(c2.wrapping_mul(input[2] as u32));

            let b0 = c1
                .wrapping_mul(input[1] as u32)
                .wrapping_add(c3.wrapping_mul(input[3] as u32)) as i32;
            let b1 = c3
                .wrapping_mul(input[1] as u32)
                .wrapping_sub(c7.wrapping_mul(input[3] as u32)) as i32;
            let b2 = c5
                .wrapping_mul(input[1] as u32)
                .wrapping_sub(c1.wrapping_mul(input[3] as u32)) as i32;
            let b3 = c7
                .wrapping_mul(input[1] as u32)
                .wrapping_sub(c5.wrapping_mul(input[3] as u32)) as i32;

            input[0] = ((a0.wrapping_add(b0 as u32)) as i32 >> ROW_SHIFT) as i16;
            input[1] = ((a1.wrapping_add(b1 as u32)) as i32 >> ROW_SHIFT) as i16;
            input[2] = ((a2.wrapping_add(b2 as u32)) as i32 >> ROW_SHIFT) as i16;
            input[3] = ((a3.wrapping_add(b3 as u32)) as i32 >> ROW_SHIFT) as i16;
            input[4] = ((a3.wrapping_sub(b3 as u32)) as i32 >> ROW_SHIFT) as i16;
            input[5] = ((a2.wrapping_sub(b2 as u32)) as i32 >> ROW_SHIFT) as i16;
            input[6] = ((a1.wrapping_sub(b1 as u32)) as i32 >> ROW_SHIFT) as i16;
            input[7] = ((a0.wrapping_sub(b0 as u32)) as i32 >> ROW_SHIFT) as i16;
        } else {
            let a0 = k as i32 >> ROW_SHIFT;
            if a0 != 0 {
                input[0] = a0 as i16;
                input[1] = a0 as i16;
                input[2] = a0 as i16;
                input[3] = a0 as i16;
                input[4] = a0 as i16;
                input[5] = a0 as i16;
                input[6] = a0 as i16;
                input[7] = a0 as i16;
            } else {
                return false;
            }
        }
    } else if !(left != 0 || right != 0) {
        let a0 = (rnd as u32)
            .wrapping_add(c4.wrapping_mul((input[0] as i32).wrapping_add(input[4] as i32) as u32))
            as i32
            >> ROW_SHIFT;
        let a1 = (rnd as u32)
            .wrapping_add(c4.wrapping_mul((input[0] as i32).wrapping_sub(input[4] as i32) as u32))
            as i32
            >> ROW_SHIFT;

        input[0] = a0 as i16;
        input[3] = a0 as i16;
        input[4] = a0 as i16;
        input[7] = a0 as i16;
        input[1] = a1 as i16;
        input[2] = a1 as i16;
        input[5] = a1 as i16;
        input[6] = a1 as i16;
    } else {
        let k = c4
            .wrapping_mul(input[0] as u32)
            .wrapping_add(rnd as u32);
        let a0 = k
            .wrapping_add(c2.wrapping_mul(input[2] as u32))
            .wrapping_add(c4.wrapping_mul(input[4] as u32))
            .wrapping_add(c6.wrapping_mul(input[6] as u32));
        let a1 = k
            .wrapping_add(c6.wrapping_mul(input[2] as u32))
            .wrapping_sub(c4.wrapping_mul(input[4] as u32))
            .wrapping_sub(c2.wrapping_mul(input[6] as u32));
        let a2 = k
            .wrapping_sub(c6.wrapping_mul(input[2] as u32))
            .wrapping_sub(c4.wrapping_mul(input[4] as u32))
            .wrapping_add(c2.wrapping_mul(input[6] as u32));
        let a3 = k
            .wrapping_sub(c2.wrapping_mul(input[2] as u32))
            .wrapping_add(c4.wrapping_mul(input[4] as u32))
            .wrapping_sub(c6.wrapping_mul(input[6] as u32));

        let b0 = c1
            .wrapping_mul(input[1] as u32)
            .wrapping_add(c3.wrapping_mul(input[3] as u32))
            .wrapping_add(c5.wrapping_mul(input[5] as u32))
            .wrapping_add(c7.wrapping_mul(input[7] as u32));
        let b1 = c3
            .wrapping_mul(input[1] as u32)
            .wrapping_sub(c7.wrapping_mul(input[3] as u32))
            .wrapping_sub(c1.wrapping_mul(input[5] as u32))
            .wrapping_sub(c5.wrapping_mul(input[7] as u32));
        let b2 = c5
            .wrapping_mul(input[1] as u32)
            .wrapping_sub(c1.wrapping_mul(input[3] as u32))
            .wrapping_add(c7.wrapping_mul(input[5] as u32))
            .wrapping_add(c3.wrapping_mul(input[7] as u32));
        let b3 = c7
            .wrapping_mul(input[1] as u32)
            .wrapping_sub(c5.wrapping_mul(input[3] as u32))
            .wrapping_add(c3.wrapping_mul(input[5] as u32))
            .wrapping_sub(c1.wrapping_mul(input[7] as u32));

        input[0] = ((a0.wrapping_add(b0)) as i32 >> ROW_SHIFT) as i16;
        input[1] = ((a1.wrapping_add(b1)) as i32 >> ROW_SHIFT) as i16;
        input[2] = ((a2.wrapping_add(b2)) as i32 >> ROW_SHIFT) as i16;
        input[3] = ((a3.wrapping_add(b3)) as i32 >> ROW_SHIFT) as i16;
        input[4] = ((a3.wrapping_sub(b3)) as i32 >> ROW_SHIFT) as i16;
        input[5] = ((a2.wrapping_sub(b2)) as i32 >> ROW_SHIFT) as i16;
        input[6] = ((a1.wrapping_sub(b1)) as i32 >> ROW_SHIFT) as i16;
        input[7] = ((a0.wrapping_sub(b0)) as i32 >> ROW_SHIFT) as i16;
    }
    true
}

/// `TAN1`.
const TAN1: i32 = 0x32EC;
/// `TAN2`.
const TAN2: i32 = 0x6A0A;
/// `TAN3`.
const TAN3: i32 = 0xAB0E;
/// `SQRT2`.
const SQRT2: i32 = 0x5A82;

/// `MULT(c, x, n)`: `(unsigned)((int)((c) * (unsigned)(x)) >> (n))`.
#[inline]
fn mult(c: i32, x: i32, n: u32) -> i32 {
    ((c as u32).wrapping_mul(x as u32) as i32) >> n
}

/// `BUTTERFLY(a, b, tmp)`.
#[inline]
fn butterfly(a: &mut i32, b: &mut i32) {
    let tmp = a.wrapping_add(*b);
    *b = a.wrapping_sub(*b);
    *a = tmp;
}

/// `idct_col_8`.
fn idct_col_8(input: &mut [i16]) {
    // odd
    let mut mm4 = input[7 * 8] as i32;
    let mut mm5 = input[5 * 8] as i32;
    let mut mm6 = input[3 * 8] as i32;
    let mut mm7 = input[1 * 8] as i32;

    let mut mm0 = mult(TAN1, mm4, 16).wrapping_add(mm7);
    let mut mm1 = mult(TAN1, mm7, 16).wrapping_sub(mm4);
    let mut mm2 = mult(TAN3, mm5, 16).wrapping_add(mm6);
    let mut mm3 = mult(TAN3, mm6, 16).wrapping_sub(mm5);

    mm7 = mm0.wrapping_add(mm2);
    mm4 = mm1.wrapping_sub(mm3);
    mm0 = mm0.wrapping_sub(mm2);
    mm1 = mm1.wrapping_add(mm3);
    mm6 = mm0.wrapping_add(mm1);
    mm5 = mm0.wrapping_sub(mm1);
    mm5 = 2i32.wrapping_mul(mult(SQRT2, mm5, 16)); // 2*sqrt2
    mm6 = 2i32.wrapping_mul(mult(SQRT2, mm6, 16));

    // even
    mm1 = input[2 * 8] as i32;
    mm2 = input[6 * 8] as i32;
    mm3 = mult(TAN2, mm2, 16).wrapping_add(mm1);
    mm2 = mult(TAN2, mm1, 16).wrapping_sub(mm2);

    let mut mm0 = (input[0 * 8] as i32).wrapping_add(input[4 * 8] as i32);
    let mut mm1 = (input[0 * 8] as i32).wrapping_sub(input[4 * 8] as i32);

    butterfly(&mut mm0, &mut mm3);
    butterfly(&mut mm0, &mut mm7);
    input[8 * 0] = (mm0 >> COL_SHIFT) as i16;
    input[8 * 7] = (mm7 >> COL_SHIFT) as i16;
    butterfly(&mut mm3, &mut mm4);
    input[8 * 3] = (mm3 >> COL_SHIFT) as i16;
    input[8 * 4] = (mm4 >> COL_SHIFT) as i16;

    butterfly(&mut mm1, &mut mm2);
    butterfly(&mut mm1, &mut mm6);
    input[8 * 1] = (mm1 >> COL_SHIFT) as i16;
    input[8 * 6] = (mm6 >> COL_SHIFT) as i16;
    butterfly(&mut mm2, &mut mm5);
    input[8 * 2] = (mm2 >> COL_SHIFT) as i16;
    input[8 * 5] = (mm5 >> COL_SHIFT) as i16;
}

/// `idct_col_4`.
fn idct_col_4(input: &mut [i16]) {
    // odd
    let mut mm0 = input[1 * 8] as i32;
    let mut mm2 = input[3 * 8] as i32;

    let mut mm1 = mult(TAN1, mm0, 16);
    let mut mm3 = mult(TAN3, mm2, 16);

    let mut mm7 = mm0.wrapping_add(mm2);
    let mut mm4 = mm1.wrapping_sub(mm3);
    mm0 = mm0.wrapping_sub(mm2);
    mm1 = mm1.wrapping_add(mm3);
    let mut mm6 = mm0.wrapping_add(mm1);
    let mut mm5 = mm0.wrapping_sub(mm1);
    mm6 = 2i32.wrapping_mul(mult(SQRT2, mm6, 16));
    mm5 = 2i32.wrapping_mul(mult(SQRT2, mm5, 16));

    // even
    mm0 = input[0 * 8] as i32;
    mm1 = mm0;
    mm3 = input[2 * 8] as i32;
    mm2 = mult(TAN2, mm3, 16);

    butterfly(&mut mm0, &mut mm3);
    butterfly(&mut mm0, &mut mm7);
    input[8 * 0] = (mm0 >> COL_SHIFT) as i16;
    input[8 * 7] = (mm7 >> COL_SHIFT) as i16;
    butterfly(&mut mm3, &mut mm4);
    input[8 * 3] = (mm3 >> COL_SHIFT) as i16;
    input[8 * 4] = (mm4 >> COL_SHIFT) as i16;

    butterfly(&mut mm1, &mut mm2);
    butterfly(&mut mm1, &mut mm6);
    input[8 * 1] = (mm1 >> COL_SHIFT) as i16;
    input[8 * 6] = (mm6 >> COL_SHIFT) as i16;
    butterfly(&mut mm2, &mut mm5);
    input[8 * 2] = (mm2 >> COL_SHIFT) as i16;
    input[8 * 5] = (mm5 >> COL_SHIFT) as i16;
}

/// `idct_col_3`.
fn idct_col_3(input: &mut [i16]) {
    // odd
    let mut mm7 = input[1 * 8] as i32;
    let mut mm4 = mult(TAN1, mm7, 16);

    let mut mm6 = mm7.wrapping_add(mm4);
    let mut mm5 = mm7.wrapping_sub(mm4);
    mm6 = 2i32.wrapping_mul(mult(SQRT2, mm6, 16));
    mm5 = 2i32.wrapping_mul(mult(SQRT2, mm5, 16));

    // even
    let mut mm0 = input[0 * 8] as i32;
    let mut mm1 = mm0;
    let mut mm3 = input[2 * 8] as i32;
    let mut mm2 = mult(TAN2, mm3, 16);

    butterfly(&mut mm0, &mut mm3);
    butterfly(&mut mm0, &mut mm7);
    input[8 * 0] = (mm0 >> COL_SHIFT) as i16;
    input[8 * 7] = (mm7 >> COL_SHIFT) as i16;
    butterfly(&mut mm3, &mut mm4);
    input[8 * 3] = (mm3 >> COL_SHIFT) as i16;
    input[8 * 4] = (mm4 >> COL_SHIFT) as i16;

    butterfly(&mut mm1, &mut mm2);
    butterfly(&mut mm1, &mut mm6);
    input[8 * 1] = (mm1 >> COL_SHIFT) as i16;
    input[8 * 6] = (mm6 >> COL_SHIFT) as i16;
    butterfly(&mut mm2, &mut mm5);
    input[8 * 2] = (mm2 >> COL_SHIFT) as i16;
    input[8 * 5] = (mm5 >> COL_SHIFT) as i16;
}

/// `ff_xvid_idct`.
pub fn ff_xvid_idct(block: &mut [i16; 64]) {
    let mut rows: i32 = 0x07;

    idct_row(&mut block[0..8], &TAB04, RND0);
    idct_row(&mut block[8..16], &TAB17, RND1);
    idct_row(&mut block[16..24], &TAB26, RND2);
    if idct_row(&mut block[24..32], &TAB35, RND3) {
        rows |= 0x08;
    }
    if idct_row(&mut block[32..40], &TAB04, RND4) {
        rows |= 0x10;
    }
    if idct_row(&mut block[40..48], &TAB35, RND5) {
        rows |= 0x20;
    }
    if idct_row(&mut block[48..56], &TAB26, RND6) {
        rows |= 0x40;
    }
    if idct_row(&mut block[56..64], &TAB17, RND7) {
        rows |= 0x80;
    }

    if rows & 0xF0 != 0 {
        for i in 0..8 {
            idct_col_8(&mut block[i..]);
        }
    } else if rows & 0x08 != 0 {
        for i in 0..8 {
            idct_col_4(&mut block[i..]);
        }
    } else {
        for i in 0..8 {
            idct_col_3(&mut block[i..]);
        }
    }
}

/// `ff_put_pixels_clamped_c` (idctdsp.c) for an 8x8 block.
fn put_pixels_clamped(block: &[i16; 64], dest: &mut [u8], line_size: usize) {
    for y in 0..8 {
        for x in 0..8 {
            if let Some(p) = dest.get_mut(y * line_size + x) {
                *p = clip_uint8(block[y * 8 + x] as i32);
            }
        }
    }
}

/// `ff_add_pixels_clamped_c` (idctdsp.c) for an 8x8 block.
fn add_pixels_clamped(block: &[i16; 64], dest: &mut [u8], line_size: usize) {
    for y in 0..8 {
        for x in 0..8 {
            if let Some(p) = dest.get_mut(y * line_size + x) {
                *p = clip_uint8(*p as i32 + block[y * 8 + x] as i32);
            }
        }
    }
}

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

/// `xvid_idct_put`.
pub fn xvid_idct_put(dest: &mut [u8], line_size: usize, block: &mut [i16; 64]) {
    ff_xvid_idct(block);
    put_pixels_clamped(block, dest, line_size);
}

/// `xvid_idct_add`.
pub fn xvid_idct_add(dest: &mut [u8], line_size: usize, block: &mut [i16; 64]) {
    ff_xvid_idct(block);
    add_pixels_clamped(block, dest, line_size);
}

/// `FF_IDCT_PERM_NONE`.
pub const FF_IDCT_PERM_NONE: i32 = 0;

/// The subset of `IDCTDSPContext` that `ff_xvid_idct_init` writes.
pub struct IdctDsp {
    pub idct_put: fn(&mut [u8], usize, &mut [i16; 64]),
    pub idct_add: fn(&mut [u8], usize, &mut [i16; 64]),
    pub idct: fn(&mut [i16; 64]),
    pub perm_type: i32,
}

impl Default for IdctDsp {
    fn default() -> Self {
        Self {
            idct_put: |_, _, _| {},
            idct_add: |_, _, _| {},
            idct: |_| {},
            perm_type: -1,
        }
    }
}

/// `ff_xvid_idct_init` (the x86/MIPS SIMD dispatch is a separate entry in
/// PROGRESS and is not built here).
pub fn ff_xvid_idct_init(c: &mut IdctDsp) {
    c.idct_put = xvid_idct_put;
    c.idct_add = xvid_idct_add;
    c.idct = ff_xvid_idct;
    c.perm_type = FF_IDCT_PERM_NONE;
}
