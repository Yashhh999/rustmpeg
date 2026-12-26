//! `libavcodec/jrevdct.c` - Independent JPEG Group reference IDCT (C port).

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss, clippy::too_many_lines)]

const DCTSIZE: usize = 8;
const PASS1_BITS: i32 = 2;
const CONST_BITS: i32 = 13;

#[inline(always)]
fn fix(x: f64) -> i32 { ((x * ((1i32 << CONST_BITS) as f64)) + 0.5) as i32 }
#[inline(always)]
fn multiply(var: i32, c: i32) -> i32 { var * c }
#[inline(always)]
fn descale(x: i32, n: i32) -> i32 { (x + (1i32 << (n - 1))) >> n }

// Constants
const FIX_0_298631336: i32 = 2446;
const FIX_0_390180644: i32 = 3196;
const FIX_0_541196100: i32 = 4433;
const FIX_0_765366865: i32 = 6270;
const FIX_0_899976223: i32 = 7373;
const FIX_1_175875602: i32 = 9633;
const FIX_1_501321110: i32 = 12299;
const FIX_1_847759065: i32 = 15137;
const FIX_1_961570560: i32 = 16069;
const FIX_2_053119869: i32 = 16819;
const FIX_2_562915447: i32 = 20995;
const FIX_3_072711026: i32 = 25172;
const FIX_0_211164243: i32 = 1730;
const FIX_0_275899380: i32 = 2260;
const FIX_0_509795579: i32 = 4176;
const FIX_0_601344887: i32 = 4926;
const FIX_0_785694958: i32 = 6436;
const FIX_1_061594337: i32 = 8697;
const FIX_1_111140466: i32 = 9102;
const FIX_1_306562965: i32 = 10703;
const FIX_1_387039845: i32 = 11363;
const FIX_1_451774981: i32 = 11893;
const FIX_1_662939225: i32 = 13623;
const FIX_2_172734803: i32 = 17799;

fn clamp_i16(x: i32) -> i16 {
    if x < i16::MIN as i32 { i16::MIN } else if x > i16::MAX as i32 { i16::MAX } else { x as i16 }
}

pub fn ff_j_rev_dct(data: &mut [i16; 64]) {
    let mut workspace = [0i16; 64];

    // Pass 1: process rows.
    for row in 0..8 {
        let off = row * 8;
        let d0 = data[off + 0] as i32;
        let d2 = data[off + 1] as i32; // per C: dataptr[1] maps to d2 etc (permuted)
        let d4 = data[off + 2] as i32;
        let d6 = data[off + 3] as i32;
        let d1 = data[off + 4] as i32;
        let d3 = data[off + 5] as i32;
        let d5 = data[off + 6] as i32;
        let d7 = data[off + 7] as i32;

        if (d1 | d2 | d3 | d4 | d5 | d6 | d7) == 0 {
            let dcval = (d0 << PASS1_BITS) as i16;
            for j in 0..8 { workspace[off + j] = dcval; }
            continue;
        }

        // Even part
        let (tmp10, tmp11, tmp12, tmp13) = if d6 != 0 {
            if d2 != 0 {
                let z1 = multiply(d2 + d6, FIX_0_541196100);
                let tmp2 = z1 + multiply(-d6, FIX_1_847759065);
                let tmp3 = z1 + multiply(d2, FIX_0_765366865);
                let tmp0 = (d0 + d4) << CONST_BITS;
                let tmp1 = (d0 - d4) << CONST_BITS;
                (tmp0 + tmp3, tmp1 + tmp2, tmp1 - tmp2, tmp0 - tmp3)
            } else {
                let tmp2 = multiply(-d6, FIX_1_306562965);
                let tmp3 = multiply(d6, FIX_0_541196100);
                let tmp0 = (d0 + d4) << CONST_BITS;
                let tmp1 = (d0 - d4) << CONST_BITS;
                (tmp0 + tmp3, tmp1 + tmp2, tmp1 - tmp2, tmp0 - tmp3)
            }
        } else if d2 != 0 {
            let tmp2 = multiply(d2, FIX_0_541196100);
            let tmp3 = multiply(d2, FIX_1_306562965);
            let tmp0 = (d0 + d4) << CONST_BITS;
            let tmp1 = (d0 - d4) << CONST_BITS;
            (tmp0 + tmp3, tmp1 + tmp2, tmp1 - tmp2, tmp0 - tmp3)
        } else {
            let t0 = (d0 + d4) << CONST_BITS;
            let t1 = (d0 - d4) << CONST_BITS;
            (t0, t1, t1, t0)
        };

        // Odd part
        let (tmp0, tmp1, tmp2, tmp3) = odd_part(d1, d3, d5, d7);

        workspace[off + 0] = descale(tmp10 + tmp3, CONST_BITS - PASS1_BITS) as i16;
        workspace[off + 7] = descale(tmp10 - tmp3, CONST_BITS - PASS1_BITS) as i16;
        workspace[off + 1] = descale(tmp11 + tmp2, CONST_BITS - PASS1_BITS) as i16;
        workspace[off + 6] = descale(tmp11 - tmp2, CONST_BITS - PASS1_BITS) as i16;
        workspace[off + 2] = descale(tmp12 + tmp1, CONST_BITS - PASS1_BITS) as i16;
        workspace[off + 5] = descale(tmp12 - tmp1, CONST_BITS - PASS1_BITS) as i16;
        workspace[off + 3] = descale(tmp13 + tmp0, CONST_BITS - PASS1_BITS) as i16;
        workspace[off + 4] = descale(tmp13 - tmp0, CONST_BITS - PASS1_BITS) as i16;
    }

    // Pass 2: process columns.
    for col in 0..8 {
        let d0 = workspace[8 * 0 + col] as i32;
        let d1 = workspace[8 * 1 + col] as i32;
        let d2 = workspace[8 * 2 + col] as i32;
        let d3 = workspace[8 * 3 + col] as i32;
        let d4 = workspace[8 * 4 + col] as i32;
        let d5 = workspace[8 * 5 + col] as i32;
        let d6 = workspace[8 * 6 + col] as i32;
        let d7 = workspace[8 * 7 + col] as i32;

        let (tmp10, tmp11, tmp12, tmp13) = if d6 != 0 {
            if d2 != 0 {
                let z1 = multiply(d2 + d6, FIX_0_541196100);
                let tmp2 = z1 + multiply(-d6, FIX_1_847759065);
                let tmp3 = z1 + multiply(d2, FIX_0_765366865);
                let tmp0 = (d0 + d4) << CONST_BITS;
                let tmp1 = (d0 - d4) << CONST_BITS;
                (tmp0 + tmp3, tmp1 + tmp2, tmp1 - tmp2, tmp0 - tmp3)
            } else {
                let tmp2 = multiply(-d6, FIX_1_306562965);
                let tmp3 = multiply(d6, FIX_0_541196100);
                let tmp0 = (d0 + d4) << CONST_BITS;
                let tmp1 = (d0 - d4) << CONST_BITS;
                (tmp0 + tmp3, tmp1 + tmp2, tmp1 - tmp2, tmp0 - tmp3)
            }
        } else if d2 != 0 {
            let tmp2 = multiply(d2, FIX_0_541196100);
            let tmp3 = multiply(d2, FIX_1_306562965);
            let tmp0 = (d0 + d4) << CONST_BITS;
            let tmp1 = (d0 - d4) << CONST_BITS;
            (tmp0 + tmp3, tmp1 + tmp2, tmp1 - tmp2, tmp0 - tmp3)
        } else {
            let t0 = (d0 + d4) << CONST_BITS;
            let t1 = (d0 - d4) << CONST_BITS;
            (t0, t1, t1, t0)
        };

        let (tmp0, tmp1, tmp2, tmp3) = odd_part(d1, d3, d5, d7);

        data[8 * 0 + col] = descale(tmp10 + tmp3, CONST_BITS + PASS1_BITS + 3) as i16;
        data[8 * 7 + col] = descale(tmp10 - tmp3, CONST_BITS + PASS1_BITS + 3) as i16;
        data[8 * 1 + col] = descale(tmp11 + tmp2, CONST_BITS + PASS1_BITS + 3) as i16;
        data[8 * 6 + col] = descale(tmp11 - tmp2, CONST_BITS + PASS1_BITS + 3) as i16;
        data[8 * 2 + col] = descale(tmp12 + tmp1, CONST_BITS + PASS1_BITS + 3) as i16;
        data[8 * 5 + col] = descale(tmp12 - tmp1, CONST_BITS + PASS1_BITS + 3) as i16;
        data[8 * 3 + col] = descale(tmp13 + tmp0, CONST_BITS + PASS1_BITS + 3) as i16;
        data[8 * 4 + col] = descale(tmp13 - tmp0, CONST_BITS + PASS1_BITS + 3) as i16;
    }
}

#[inline(always)]
fn odd_part(d1: i32, d3: i32, d5: i32, d7: i32) -> (i32, i32, i32, i32) {
    // Port of the full sparse odd-part from jrevdct.c
    if d7 != 0 {
        if d5 != 0 {
            if d3 != 0 {
                if d1 != 0 {
                    let z1 = d7 + d1;
                    let z2 = d5 + d3;
                    let z3 = d7 + d3;
                    let z4 = d5 + d1;
                    let z5 = multiply(z3 + z4, FIX_1_175875602);
                    let mut tmp0 = multiply(d7, FIX_0_298631336);
                    let mut tmp1 = multiply(d5, FIX_2_053119869);
                    let mut tmp2 = multiply(d3, FIX_3_072711026);
                    let mut tmp3 = multiply(d1, FIX_1_501321110);
                    let z1v = multiply(-z1, FIX_0_899976223);
                    let z2v = multiply(-z2, FIX_2_562915447);
                    let mut z3v = multiply(-z3, FIX_1_961570560);
                    let mut z4v = multiply(-z4, FIX_0_390180644);
                    z3v += z5; z4v += z5;
                    tmp0 += z1v + z3v;
                    tmp1 += z2v + z4v;
                    tmp2 += z2v + z3v;
                    tmp3 += z1v + z4v;
                    (tmp0, tmp1, tmp2, tmp3)
                } else {
                    let z2 = d5 + d3;
                    let z3 = d7 + d3;
                    let z5 = multiply(z3 + d5, FIX_1_175875602);
                    let mut tmp0 = multiply(d7, FIX_0_298631336);
                    let mut tmp1 = multiply(d5, FIX_2_053119869);
                    let mut tmp2 = multiply(d3, FIX_3_072711026);
                    let z1v = multiply(-d7, FIX_0_899976223);
                    let z2v = multiply(-z2, FIX_2_562915447);
                    let mut z3v = multiply(-z3, FIX_1_961570560);
                    let mut z4v = multiply(-d5, FIX_0_390180644);
                    z3v += z5; z4v += z5;
                    tmp0 += z1v + z3v;
                    tmp1 += z2v + z4v;
                    tmp2 += z2v + z3v;
                    let tmp3 = z1v + z4v;
                    (tmp0,tmp1,tmp2,tmp3)
                }
            } else if d1 != 0 {
                let z1 = d7 + d1;
                let z3 = d7; // matches C in second half? wait - in C: z3 = d7; (see pass2 case) but pass1 had z3=d7+d3 with d3==0 so z3=d7. Also z4=d5+d1
                // but we need to be careful; in pass1 C uses z3 = d7 + d3 (d3==0) => d7. In pass2 C uses z3=d7.
                let z4 = d5 + d1;
                let z5 = multiply(z3 + z4, FIX_1_175875602);
                let mut tmp0 = multiply(d7, FIX_0_298631336);
                let mut tmp1 = multiply(d5, FIX_2_053119869);
                let mut tmp3 = multiply(d1, FIX_1_501321110);
                let z1v = multiply(-z1, FIX_0_899976223);
                let z2v = multiply(-d5, FIX_2_562915447);
                let mut z3v = multiply(-d7, FIX_1_961570560);
                let mut z4v = multiply(-z4, FIX_0_390180644);
                z3v += z5; z4v += z5;
                tmp0 += z1v + z3v;
                tmp1 += z2v + z4v;
                let tmp2 = z2v + z3v;
                tmp3 += z1v + z4v;
                (tmp0,tmp1,tmp2,tmp3)
            } else {
                let mut tmp0 = multiply(-d7, FIX_0_601344887);
                let z1v = multiply(-d7, FIX_0_899976223);
                let mut z3v = multiply(-d7, FIX_1_961570560);
                let mut tmp1 = multiply(-d5, FIX_0_509795579);
                let z2v = multiply(-d5, FIX_2_562915447);
                let mut z4v = multiply(-d5, FIX_0_390180644);
                let z5 = multiply(d5 + d7, FIX_1_175875602);
                z3v += z5; z4v += z5;
                tmp0 += z3v;
                tmp1 += z4v;
                let tmp2 = z2v + z3v;
                let tmp3 = z1v + z4v;
                (tmp0,tmp1,tmp2,tmp3)
            }
        } else { // d5 == 0
            if d3 != 0 {
                if d1 != 0 {
                    let z1 = d7 + d1;
                    let z3 = d7 + d3;
                    let z5 = multiply(z3 + d1, FIX_1_175875602);
                    let mut tmp0 = multiply(d7, FIX_0_298631336);
                    let mut tmp2 = multiply(d3, FIX_3_072711026);
                    let mut tmp3 = multiply(d1, FIX_1_501321110);
                    let z1v = multiply(-z1, FIX_0_899976223);
                    let z2v = multiply(-d3, FIX_2_562915447);
                    let mut z3v = multiply(-z3, FIX_1_961570560);
                    let mut z4v = multiply(-d1, FIX_0_390180644);
                    z3v += z5; z4v += z5;
                    tmp0 += z1v + z3v;
                    let tmp1 = z2v + z4v;
                    tmp2 += z2v + z3v;
                    tmp3 += z1v + z4v;
                    (tmp0,tmp1,tmp2,tmp3)
                } else {
                    let z3 = d7 + d3;
                    let mut tmp0 = multiply(-d7, FIX_0_601344887);
                    let z1v = multiply(-d7, FIX_0_899976223);
                    let mut tmp2 = multiply(d3, FIX_0_509795579);
                    let z2v = multiply(-d3, FIX_2_562915447);
                    let z5 = multiply(z3, FIX_1_175875602);
                    let mut z3v = multiply(-z3, FIX_0_785694958);
                    tmp0 += z3v;
                    let tmp1 = z2v + z5;
                    tmp2 += z3v;
                    let tmp3 = z1v + z5;
                    (tmp0,tmp1,tmp2,tmp3)
                }
            } else if d1 != 0 {
                let z1 = d7 + d1;
                let z5 = multiply(z1, FIX_1_175875602);
                let z1v = multiply(z1, FIX_0_275899380);
                let z3v = multiply(-d7, FIX_1_961570560);
                let mut tmp0 = multiply(-d7, FIX_1_662939225);
                let z4v = multiply(-d1, FIX_0_390180644);
                let mut tmp3 = multiply(d1, FIX_1_111140466);
                tmp0 += z1v;
                let tmp1 = z4v + z5;
                let tmp2 = z3v + z5;
                tmp3 += z1v;
                (tmp0,tmp1,tmp2,tmp3)
            } else {
                let tmp0 = multiply(-d7, FIX_1_387039845);
                let tmp1 = multiply(d7, FIX_1_175875602);
                let tmp2 = multiply(-d7, FIX_0_785694958);
                let tmp3 = multiply(d7, FIX_0_275899380);
                (tmp0,tmp1,tmp2,tmp3)
            }
        }
    } else { // d7 == 0
        if d5 != 0 {
            if d3 != 0 {
                if d1 != 0 {
                    let z2 = d5 + d3;
                    let z4 = d5 + d1;
                    let z5 = multiply(d3 + z4, FIX_1_175875602);
                    let mut tmp1 = multiply(d5, FIX_2_053119869);
                    let mut tmp2 = multiply(d3, FIX_3_072711026);
                    let mut tmp3 = multiply(d1, FIX_1_501321110);
                    let z1v = multiply(-d1, FIX_0_899976223);
                    let z2v = multiply(-z2, FIX_2_562915447);
                    let mut z3v = multiply(-d3, FIX_1_961570560);
                    let mut z4v = multiply(-z4, FIX_0_390180644);
                    z3v += z5; z4v += z5;
                    let tmp0 = z1v + z3v;
                    tmp1 += z2v + z4v;
                    tmp2 += z2v + z3v;
                    tmp3 += z1v + z4v;
                    (tmp0,tmp1,tmp2,tmp3)
                } else {
                    let z2 = d5 + d3;
                    let z5 = multiply(z2, FIX_1_175875602);
                    let mut tmp1 = multiply(d5, FIX_1_662939225);
                    let z4v = multiply(-d5, FIX_0_390180644);
                    let z2v = multiply(-z2, FIX_1_387039845);
                    let mut tmp2 = multiply(d3, FIX_1_111140466);
                    let z3v = multiply(-d3, FIX_1_961570560);
                    let tmp0 = z3v + z5;
                    tmp1 += z2v;
                    tmp2 += z2v;
                    let tmp3 = z4v + z5;
                    (tmp0,tmp1,tmp2,tmp3)
                }
            } else if d1 != 0 {
                let z4 = d5 + d1;
                let z5 = multiply(z4, FIX_1_175875602);
                let z1v = multiply(-d1, FIX_0_899976223);
                let mut tmp3 = multiply(d1, FIX_0_601344887);
                let mut tmp1 = multiply(-d5, FIX_0_509795579);
                let z2v = multiply(-d5, FIX_2_562915447);
                let z4v = multiply(z4, FIX_0_785694958);
                let tmp0 = z1v + z5;
                tmp1 += z4v;
                let tmp2 = z2v + z5;
                tmp3 += z4v;
                (tmp0,tmp1,tmp2,tmp3)
            } else {
                let tmp0 = multiply(d5, FIX_1_175875602);
                let tmp1 = multiply(d5, FIX_0_275899380);
                let tmp2 = multiply(-d5, FIX_1_387039845);
                let tmp3 = multiply(d5, FIX_0_785694958);
                (tmp0,tmp1,tmp2,tmp3)
            }
        } else if d3 != 0 {
            if d1 != 0 {
                let z5 = d1 + d3;
                let mut tmp3 = multiply(d1, FIX_0_211164243);
                let mut tmp2 = multiply(-d3, FIX_1_451774981);
                let z1v = multiply(d1, FIX_1_061594337);
                let z2v = multiply(-d3, FIX_2_172734803);
                let z4v = multiply(z5, FIX_0_785694958);
                let z5v = multiply(z5, FIX_1_175875602);
                let tmp0 = z1v - z4v;
                let tmp1 = z2v + z4v;
                tmp2 += z5v;
                tmp3 += z5v;
                (tmp0,tmp1,tmp2,tmp3)
            } else {
                let tmp0 = multiply(-d3, FIX_0_785694958);
                let tmp1 = multiply(-d3, FIX_1_387039845);
                let tmp2 = multiply(-d3, FIX_0_275899380);
                let tmp3 = multiply(d3, FIX_1_175875602);
                (tmp0,tmp1,tmp2,tmp3)
            }
        } else if d1 != 0 {
            let tmp0 = multiply(d1, FIX_0_275899380);
            let tmp1 = multiply(d1, FIX_0_785694958);
            let tmp2 = multiply(d1, FIX_1_175875602);
            let tmp3 = multiply(d1, FIX_1_387039845);
            (tmp0,tmp1,tmp2,tmp3)
        } else {
            (0,0,0,0)
        }
    }
}


pub fn ff_j_rev_dct4(data: &mut [i16; 64]) {
    // Literal-ish port of j_rev_dct4: operates on 4x4 placed in 8-stride block.
    const DCTSTRIDE: usize = 8;
    let mut tmp = [0i32; 64];
    data[0] += 4;
    // Pass 1: rows (4 rows)
    for row in 0..4 {
        let off = row * DCTSTRIDE;
        let d0 = data[off + 0] as i32;
        let d2 = data[off + 1] as i32;
        let d4 = data[off + 2] as i32;
        let d6 = data[off + 3] as i32;
        if (d2 | d4 | d6) == 0 {
            let dcval = (d0 << PASS1_BITS) as i16;
            tmp[off + 0] = dcval as i32;
            tmp[off + 1] = dcval as i32;
            tmp[off + 2] = dcval as i32;
            tmp[off + 3] = dcval as i32;
            continue;
        }
        let (tmp10, tmp11, tmp12, tmp13) = if d6 != 0 {
            if d2 != 0 {
                let z1 = multiply(d2 + d6, FIX_0_541196100);
                let t2 = z1 + multiply(-d6, FIX_1_847759065);
                let t3 = z1 + multiply(d2, FIX_0_765366865);
                let t0 = (d0 + d4) << CONST_BITS;
                let t1 = (d0 - d4) << CONST_BITS;
                (t0 + t3, t1 + t2, t1 - t2, t0 - t3)
            } else {
                let t2 = multiply(-d6, FIX_1_306562965);
                let t3 = multiply(d6, FIX_0_541196100);
                let t0 = (d0 + d4) << CONST_BITS;
                let t1 = (d0 - d4) << CONST_BITS;
                (t0 + t3, t1 + t2, t1 - t2, t0 - t3)
            }
        } else if d2 != 0 {
            let t2 = multiply(d2, FIX_0_541196100);
            let t3 = multiply(d2, FIX_1_306562965);
            let t0 = (d0 + d4) << CONST_BITS;
            let t1 = (d0 - d4) << CONST_BITS;
            (t0 + t3, t1 + t2, t1 - t2, t0 - t3)
        } else {
            let t0 = (d0 + d4) << CONST_BITS;
            let t1 = (d0 - d4) << CONST_BITS;
            (t0, t1, t1, t0)
        };
        tmp[off + 0] = descale(tmp10, CONST_BITS - PASS1_BITS);
        tmp[off + 1] = descale(tmp11, CONST_BITS - PASS1_BITS);
        tmp[off + 2] = descale(tmp12, CONST_BITS - PASS1_BITS);
        tmp[off + 3] = descale(tmp13, CONST_BITS - PASS1_BITS);
    }
    // Pass 2: columns
    for col in 0..4 {
        let d0 = tmp[8 * 0 + col];
        let d2 = tmp[8 * 1 + col];
        let d4 = tmp[8 * 2 + col];
        let d6 = tmp[8 * 3 + col];
        let (tmp10, tmp11, tmp12, tmp13) = if d6 != 0 {
            if d2 != 0 {
                let z1 = multiply(d2 + d6, FIX_0_541196100);
                let t2 = z1 + multiply(-d6, FIX_1_847759065);
                let t3 = z1 + multiply(d2, FIX_0_765366865);
                let t0 = (d0 + d4) << CONST_BITS;
                let t1 = (d0 - d4) << CONST_BITS;
                (t0 + t3, t1 + t2, t1 - t2, t0 - t3)
            } else {
                let t2 = multiply(-d6, FIX_1_306562965);
                let t3 = multiply(d6, FIX_0_541196100);
                let t0 = (d0 + d4) << CONST_BITS;
                let t1 = (d0 - d4) << CONST_BITS;
                (t0 + t3, t1 + t2, t1 - t2, t0 - t3)
            }
        } else if d2 != 0 {
            let t2 = multiply(d2, FIX_0_541196100);
            let t3 = multiply(d2, FIX_1_306562965);
            let t0 = (d0 + d4) << CONST_BITS;
            let t1 = (d0 - d4) << CONST_BITS;
            (t0 + t3, t1 + t2, t1 - t2, t0 - t3)
        } else {
            let t0 = (d0 + d4) << CONST_BITS;
            let t1 = (d0 - d4) << CONST_BITS;
            (t0, t1, t1, t0)
        };
        data[DCTSTRIDE * 0 + col] = (tmp10 >> (CONST_BITS + PASS1_BITS + 3)) as i16;
        data[DCTSTRIDE * 1 + col] = (tmp11 >> (CONST_BITS + PASS1_BITS + 3)) as i16;
        data[DCTSTRIDE * 2 + col] = (tmp12 >> (CONST_BITS + PASS1_BITS + 3)) as i16;
        data[DCTSTRIDE * 3 + col] = (tmp13 >> (CONST_BITS + PASS1_BITS + 3)) as i16;
    }
}

pub fn ff_j_rev_dct2(data: &mut [i16; 64]) {
    const DCTSTRIDE: usize = 8;
    data[0] += 4;
    let d00 = data[0 + 0 * DCTSTRIDE] as i32 + data[1 + 0 * DCTSTRIDE] as i32;
    let d01 = data[0 + 0 * DCTSTRIDE] as i32 - data[1 + 0 * DCTSTRIDE] as i32;
    let d10 = data[0 + 1 * DCTSTRIDE] as i32 + data[1 + 1 * DCTSTRIDE] as i32;
    let d11 = data[0 + 1 * DCTSTRIDE] as i32 - data[1 + 1 * DCTSTRIDE] as i32;
    data[0 + 0 * DCTSTRIDE] = ((d00 + d10) >> 3) as i16;
    data[1 + 0 * DCTSTRIDE] = ((d01 + d11) >> 3) as i16;
    data[0 + 1 * DCTSTRIDE] = ((d00 - d10) >> 3) as i16;
    data[1 + 1 * DCTSTRIDE] = ((d01 - d11) >> 3) as i16;
}

pub fn ff_j_rev_dct1(data: &mut [i16; 64]) {
    data[0] = ((data[0] as i32 + 4) >> 3) as i16;
}

pub fn ff_jref_idct_put(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    ff_j_rev_dct(block);
    crate::idctdsp::ff_put_pixels_clamped_c(block, dest, line_size);
}

pub fn ff_jref_idct_add(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    ff_j_rev_dct(block);
    crate::idctdsp::ff_add_pixels_clamped_c(block, dest, line_size);
}
