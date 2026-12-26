//! `libavcodec/jfdctint.c` / `jfdctint_template.c` (C reference port, 8/10-bit).

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss)]

const DCTSIZE: usize = 8;

#[inline(always)] fn descale(x: i32, n: i32) -> i32 { (x + (1 << (n - 1))) >> n }

// constants CONST_BITS=13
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

fn row_fdct(data: &mut [i16; 64], pass1_bits: i32) {
    for ctr in 0..DCTSIZE {
        let off = ctr * 8;
        let tmp0 = data[off+0] as i32 + data[off+7] as i32;
        let tmp7 = data[off+0] as i32 - data[off+7] as i32;
        let tmp1 = data[off+1] as i32 + data[off+6] as i32;
        let tmp6 = data[off+1] as i32 - data[off+6] as i32;
        let tmp2 = data[off+2] as i32 + data[off+5] as i32;
        let tmp5 = data[off+2] as i32 - data[off+5] as i32;
        let tmp3 = data[off+3] as i32 + data[off+4] as i32;
        let tmp4 = data[off+3] as i32 - data[off+4] as i32;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        data[off] = ((tmp10 + tmp11) << pass1_bits) as i16;
        data[off+4] = ((tmp10 - tmp11) << pass1_bits) as i16;
        let z1 = (tmp12 + tmp13) * FIX_0_541196100;
        data[off+2] = descale(z1 + tmp13 * FIX_0_765366865, 13 - pass1_bits) as i16;
        data[off+6] = descale(z1 + tmp12 * (-FIX_1_847759065), 13 - pass1_bits) as i16;

        let z1 = tmp4 + tmp7;
        let z2 = tmp5 + tmp6;
        let z3 = tmp4 + tmp6;
        let z4 = tmp5 + tmp7;
        let z5 = (z3 + z4) * FIX_1_175875602;
        let tmp4m = tmp4 * FIX_0_298631336;
        let tmp5m = tmp5 * FIX_2_053119869;
        let tmp6m = tmp6 * FIX_3_072711026;
        let tmp7m = tmp7 * FIX_1_501321110;
        let z1m = z1 * (-FIX_0_899976223);
        let z2m = z2 * (-FIX_2_562915447);
        let z3m = z3 * (-FIX_1_961570560) + z5;
        let z4m = z4 * (-FIX_0_390180644) + z5;
        data[off+7] = descale(tmp4m + z1m + z3m, 13 - pass1_bits) as i16;
        data[off+5] = descale(tmp5m + z2m + z4m, 13 - pass1_bits) as i16;
        data[off+3] = descale(tmp6m + z2m + z3m, 13 - pass1_bits) as i16;
        data[off+1] = descale(tmp7m + z1m + z4m, 13 - pass1_bits) as i16;
    }
}

fn fdct_islow(data: &mut [i16; 64], pass1_bits: i32, out_shift: i32) {
    row_fdct(data, pass1_bits);
    for ctr in 0..DCTSIZE {
        let off = ctr;
        let tmp0 = data[8*0+off] as i32 + data[8*7+off] as i32;
        let tmp7 = data[8*0+off] as i32 - data[8*7+off] as i32;
        let tmp1 = data[8*1+off] as i32 + data[8*6+off] as i32;
        let tmp6 = data[8*1+off] as i32 - data[8*6+off] as i32;
        let tmp2 = data[8*2+off] as i32 + data[8*5+off] as i32;
        let tmp5 = data[8*2+off] as i32 - data[8*5+off] as i32;
        let tmp3 = data[8*3+off] as i32 + data[8*4+off] as i32;
        let tmp4 = data[8*3+off] as i32 - data[8*4+off] as i32;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        data[8*0+off] = descale(tmp10 + tmp11, out_shift) as i16;
        data[8*4+off] = descale(tmp10 - tmp11, out_shift) as i16;
        let z1 = (tmp12 + tmp13) * FIX_0_541196100;
        data[8*2+off] = descale(z1 + tmp13 * FIX_0_765366865, 13 + out_shift) as i16;
        data[8*6+off] = descale(z1 + tmp12 * (-FIX_1_847759065), 13 + out_shift) as i16;

        let z1 = tmp4 + tmp7;
        let z2 = tmp5 + tmp6;
        let z3 = tmp4 + tmp6;
        let z4 = tmp5 + tmp7;
        let z5 = (z3 + z4) * FIX_1_175875602;
        let tmp4m = tmp4 * FIX_0_298631336;
        let tmp5m = tmp5 * FIX_2_053119869;
        let tmp6m = tmp6 * FIX_3_072711026;
        let tmp7m = tmp7 * FIX_1_501321110;
        let z1m = z1 * (-FIX_0_899976223);
        let z2m = z2 * (-FIX_2_562915447);
        let z3m = z3 * (-FIX_1_961570560) + z5;
        let z4m = z4 * (-FIX_0_390180644) + z5;
        data[8*7+off] = descale(tmp4m + z1m + z3m, 13 + out_shift) as i16;
        data[8*5+off] = descale(tmp5m + z2m + z4m, 13 + out_shift) as i16;
        data[8*3+off] = descale(tmp6m + z2m + z3m, 13 + out_shift) as i16;
        data[8*1+off] = descale(tmp7m + z1m + z4m, 13 + out_shift) as i16;
    }
}

fn fdct248_islow(data: &mut [i16; 64], pass1_bits: i32, out_shift: i32) {
    row_fdct(data, pass1_bits);
    for ctr in 0..DCTSIZE {
        let off = ctr;
        let tmp0 = data[8*0+off] as i32 + data[8*1+off] as i32;
        let tmp1 = data[8*2+off] as i32 + data[8*3+off] as i32;
        let tmp2 = data[8*4+off] as i32 + data[8*5+off] as i32;
        let tmp3 = data[8*6+off] as i32 + data[8*7+off] as i32;
        let tmp4 = data[8*0+off] as i32 - data[8*1+off] as i32;
        let tmp5 = data[8*2+off] as i32 - data[8*3+off] as i32;
        let tmp6 = data[8*4+off] as i32 - data[8*5+off] as i32;
        let tmp7 = data[8*6+off] as i32 - data[8*7+off] as i32;

        let tmp10 = tmp0 + tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let tmp13 = tmp0 - tmp3;
        data[8*0+off] = descale(tmp10 + tmp11, out_shift) as i16;
        data[8*4+off] = descale(tmp10 - tmp11, out_shift) as i16;
        let z1 = (tmp12 + tmp13) * FIX_0_541196100;
        data[8*2+off] = descale(z1 + tmp13 * FIX_0_765366865, 13 + out_shift) as i16;
        data[8*6+off] = descale(z1 + tmp12 * (-FIX_1_847759065), 13 + out_shift) as i16;

        let tmp10 = tmp4 + tmp7;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp5 - tmp6;
        let tmp13 = tmp4 - tmp7;
        data[8*1+off] = descale(tmp10 + tmp11, out_shift) as i16;
        data[8*5+off] = descale(tmp10 - tmp11, out_shift) as i16;
        let z1 = (tmp12 + tmp13) * FIX_0_541196100;
        data[8*3+off] = descale(z1 + tmp13 * FIX_0_765366865, 13 + out_shift) as i16;
        data[8*7+off] = descale(z1 + tmp12 * (-FIX_1_847759065), 13 + out_shift) as i16;
    }
}

pub fn ff_jpeg_fdct_islow_8(data: &mut [i16; 64]) { fdct_islow(data, 4, 4); }
pub fn ff_jpeg_fdct_islow_10(data: &mut [i16; 64]) { fdct_islow(data, 1, 2); }
pub fn ff_fdct248_islow_8(data: &mut [i16; 64]) { fdct248_islow(data, 4, 4); }
pub fn ff_fdct248_islow_10(data: &mut [i16; 64]) { fdct248_islow(data, 1, 2); }
