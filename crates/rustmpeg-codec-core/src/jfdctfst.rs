//! `libavcodec/jfdctfst.c` - IJG fast integer FDCT (AAN).

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss)]

const DCTSIZE: usize = 8;
const CONST_BITS: i32 = 8;
const FIX_0_382683433: i32 = 98;
const FIX_0_541196100: i32 = 139;
const FIX_0_707106781: i32 = 181;
const FIX_1_306562965: i32 = 334;

#[inline(always)]
fn descale(x: i32, n: i32) -> i32 { x >> n } // no accurate rounding (USE_ACCURATE_ROUNDING not defined)
#[inline(always)]
fn multiply(var: i32, c: i32) -> i32 { descale(var * c, CONST_BITS) as i16 as i32 }

fn row_fdct(data: &mut [i16; 64]) {
    for ctr in 0..8 {
        let off = ctr * 8;
        let tmp0 = data[off + 0] as i32 + data[off + 7] as i32;
        let tmp7 = data[off + 0] as i32 - data[off + 7] as i32;
        let tmp1 = data[off + 1] as i32 + data[off + 6] as i32;
        let tmp6 = data[off + 1] as i32 - data[off + 6] as i32;
        let tmp2 = data[off + 2] as i32 + data[off + 5] as i32;
        let tmp5 = data[off + 2] as i32 - data[off + 5] as i32;
        let tmp3 = data[off + 3] as i32 + data[off + 4] as i32;
        let tmp4 = data[off + 3] as i32 - data[off + 4] as i32;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        data[off + 0] = (tmp10 + tmp11) as i16;
        data[off + 4] = (tmp10 - tmp11) as i16;
        let z1 = multiply(tmp12 + tmp13, FIX_0_707106781);
        data[off + 2] = (tmp13 + z1) as i16;
        data[off + 6] = (tmp13 - z1) as i16;

        let tmp10 = tmp4 + tmp5;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp6 + tmp7;
        let z5 = multiply(tmp10 - tmp12, FIX_0_382683433);
        let z2 = multiply(tmp10, FIX_0_541196100) + z5;
        let z4 = multiply(tmp12, FIX_1_306562965) + z5;
        let z3 = multiply(tmp11, FIX_0_707106781);
        let z11 = tmp7 + z3;
        let z13 = tmp7 - z3;
        data[off + 5] = (z13 + z2) as i16;
        data[off + 3] = (z13 - z2) as i16;
        data[off + 1] = (z11 + z4) as i16;
        data[off + 7] = (z11 - z4) as i16;
    }
}

pub fn ff_fdct_ifast(data: &mut [i16; 64]) {
    row_fdct(data);
    for ctr in 0..8 {
        let off = ctr;
        let tmp0 = data[8*0 + off] as i32 + data[8*7 + off] as i32;
        let tmp7 = data[8*0 + off] as i32 - data[8*7 + off] as i32;
        let tmp1 = data[8*1 + off] as i32 + data[8*6 + off] as i32;
        let tmp6 = data[8*1 + off] as i32 - data[8*6 + off] as i32;
        let tmp2 = data[8*2 + off] as i32 + data[8*5 + off] as i32;
        let tmp5 = data[8*2 + off] as i32 - data[8*5 + off] as i32;
        let tmp3 = data[8*3 + off] as i32 + data[8*4 + off] as i32;
        let tmp4 = data[8*3 + off] as i32 - data[8*4 + off] as i32;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        data[8*0 + off] = (tmp10 + tmp11) as i16;
        data[8*4 + off] = (tmp10 - tmp11) as i16;
        let z1 = multiply(tmp12 + tmp13, FIX_0_707106781);
        data[8*2 + off] = (tmp13 + z1) as i16;
        data[8*6 + off] = (tmp13 - z1) as i16;

        let tmp10 = tmp4 + tmp5;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp6 + tmp7;
        let z5 = multiply(tmp10 - tmp12, FIX_0_382683433);
        let z2 = multiply(tmp10, FIX_0_541196100) + z5;
        let z4 = multiply(tmp12, FIX_1_306562965) + z5;
        let z3 = multiply(tmp11, FIX_0_707106781);
        let z11 = tmp7 + z3;
        let z13 = tmp7 - z3;
        data[8*5 + off] = (z13 + z2) as i16;
        data[8*3 + off] = (z13 - z2) as i16;
        data[8*1 + off] = (z11 + z4) as i16;
        data[8*7 + off] = (z11 - z4) as i16;
    }
}

pub fn ff_fdct_ifast248(data: &mut [i16; 64]) {
    row_fdct(data);
    for ctr in 0..8 {
        let off = ctr;
        let tmp0 = data[8*0 + off] as i32 + data[8*1 + off] as i32;
        let tmp1 = data[8*2 + off] as i32 + data[8*3 + off] as i32;
        let tmp2 = data[8*4 + off] as i32 + data[8*5 + off] as i32;
        let tmp3 = data[8*6 + off] as i32 + data[8*7 + off] as i32;
        let tmp4 = data[8*0 + off] as i32 - data[8*1 + off] as i32;
        let tmp5 = data[8*2 + off] as i32 - data[8*3 + off] as i32;
        let tmp6 = data[8*4 + off] as i32 - data[8*5 + off] as i32;
        let tmp7 = data[8*6 + off] as i32 - data[8*7 + off] as i32;

        let tmp10 = tmp0 + tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let tmp13 = tmp0 - tmp3;
        data[8*0 + off] = (tmp10 + tmp11) as i16;
        data[8*4 + off] = (tmp10 - tmp11) as i16;
        let z1 = multiply(tmp12 + tmp13, FIX_0_707106781);
        data[8*2 + off] = (tmp13 + z1) as i16;
        data[8*6 + off] = (tmp13 - z1) as i16;

        let tmp10 = tmp4 + tmp7;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp5 - tmp6;
        let tmp13 = tmp4 - tmp7;
        data[8*1 + off] = (tmp10 + tmp11) as i16;
        data[8*5 + off] = (tmp10 - tmp11) as i16;
        let z1 = multiply(tmp12 + tmp13, FIX_0_707106781);
        data[8*3 + off] = (tmp13 + z1) as i16;
        data[8*7 + off] = (tmp13 - z1) as i16;
    }
}
