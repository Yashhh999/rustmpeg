//! `libavcodec/faandct.c` - Floating point AAN DCT (C reference port).

const B0: f32 = 1.000000000000000000000000000000000000;
const B1: f32 = 0.720959822006947913789091890943021267;
const B2: f32 = 0.765366864730179543456919968060797734;
const B3: f32 = 0.850430094767256448766702844371412325;
const B4: f32 = 1.000000000000000000000000000000000000;
const B5: f32 = 1.272758580572833938461007018281767032;
const B6: f32 = 1.847759065022573512256366378793576574;
const B7: f32 = 3.624509785411551372409941227504289587;

const A1: f32 = std::f32::consts::FRAC_1_SQRT_2; // cos(pi*4/16)
const A2: f32 = 0.54119610014619698435; // cos(pi*6/16)sqrt(2)
const A5: f32 = 0.38268343236508977170; // cos(pi*6/16)
const A4: f32 = 1.30656296487637652774; // cos(pi*2/16)sqrt(2)

static POSTSCALE: [f32; 64] = [
    B0*B0, B0*B1, B0*B2, B0*B3, B0*B4, B0*B5, B0*B6, B0*B7,
    B1*B0, B1*B1, B1*B2, B1*B3, B1*B4, B1*B5, B1*B6, B1*B7,
    B2*B0, B2*B1, B2*B2, B2*B3, B2*B4, B2*B5, B2*B6, B2*B7,
    B3*B0, B3*B1, B3*B2, B3*B3, B3*B4, B3*B5, B3*B6, B3*B7,
    B4*B0, B4*B1, B4*B2, B4*B3, B4*B4, B4*B5, B4*B6, B4*B7,
    B5*B0, B5*B1, B5*B2, B5*B3, B5*B4, B5*B5, B5*B6, B5*B7,
    B6*B0, B6*B1, B6*B2, B6*B3, B6*B4, B6*B5, B6*B6, B6*B7,
    B7*B0, B7*B1, B7*B2, B7*B3, B7*B4, B7*B5, B7*B6, B7*B7,
];

#[inline]
fn lrintf(x: f32) -> i32 {
    // C lrintf uses current rounding mode (default: nearest-even).
    // Rust doesn't expose lrintf; emulate nearest-even.
    let r = x.round_ties_even();
    r as i32
}

fn row_fdct(temp: &mut [f32; 64], data: &[i16; 64]) {
    let mut i = 0usize;
    while i < 8 * 8 {
        let tmp0 = data[0 + i] as f32 + data[7 + i] as f32;
        let tmp7 = data[0 + i] as f32 - data[7 + i] as f32;
        let tmp1 = data[1 + i] as f32 + data[6 + i] as f32;
        let tmp6 = data[1 + i] as f32 - data[6 + i] as f32;
        let tmp2 = data[2 + i] as f32 + data[5 + i] as f32;
        let tmp5 = data[2 + i] as f32 - data[5 + i] as f32;
        let tmp3 = data[3 + i] as f32 + data[4 + i] as f32;
        let tmp4 = data[3 + i] as f32 - data[4 + i] as f32;

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        temp[0 + i] = tmp10 + tmp11;
        temp[4 + i] = tmp10 - tmp11;

        let tmp12 = (tmp12 + tmp13) * A1;
        temp[2 + i] = tmp13 + tmp12;
        temp[6 + i] = tmp13 - tmp12;

        let tmp4 = tmp4 + tmp5;
        let tmp5 = tmp5 + tmp6;
        let tmp6 = tmp6 + tmp7;

        let z2 = tmp4 * (A2 + A5) - tmp6 * A5;
        let z4 = tmp6 * (A4 - A5) + tmp4 * A5;

        let tmp5 = tmp5 * A1;

        let z11 = tmp7 + tmp5;
        let z13 = tmp7 - tmp5;

        temp[5 + i] = z13 + z2;
        temp[3 + i] = z13 - z2;
        temp[1 + i] = z11 + z4;
        temp[7 + i] = z11 - z4;
        i += 8;
    }
}

pub fn ff_faandct(data: &mut [i16; 64]) {
    let mut temp = [0.0f32; 64];
    // emms_c() no-op
    row_fdct(&mut temp, data);

    for i in 0..8 {
        let tmp0 = temp[8 * 0 + i] + temp[8 * 7 + i];
        let tmp7 = temp[8 * 0 + i] - temp[8 * 7 + i];
        let tmp1 = temp[8 * 1 + i] + temp[8 * 6 + i];
        let tmp6 = temp[8 * 1 + i] - temp[8 * 6 + i];
        let tmp2 = temp[8 * 2 + i] + temp[8 * 5 + i];
        let tmp5 = temp[8 * 2 + i] - temp[8 * 5 + i];
        let tmp3 = temp[8 * 3 + i] + temp[8 * 4 + i];
        let tmp4 = temp[8 * 3 + i] - temp[8 * 4 + i];

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        data[8 * 0 + i] = lrintf(POSTSCALE[8 * 0 + i] * (tmp10 + tmp11)) as i16;
        data[8 * 4 + i] = lrintf(POSTSCALE[8 * 4 + i] * (tmp10 - tmp11)) as i16;

        let tmp12 = (tmp12 + tmp13) * A1;
        data[8 * 2 + i] = lrintf(POSTSCALE[8 * 2 + i] * (tmp13 + tmp12)) as i16;
        data[8 * 6 + i] = lrintf(POSTSCALE[8 * 6 + i] * (tmp13 - tmp12)) as i16;

        let tmp4 = tmp4 + tmp5;
        let tmp5 = tmp5 + tmp6;
        let tmp6 = tmp6 + tmp7;

        let z2 = tmp4 * (A2 + A5) - tmp6 * A5;
        let z4 = tmp6 * (A4 - A5) + tmp4 * A5;
        let tmp5 = tmp5 * A1;
        let z11 = tmp7 + tmp5;
        let z13 = tmp7 - tmp5;

        data[8 * 5 + i] = lrintf(POSTSCALE[8 * 5 + i] * (z13 + z2)) as i16;
        data[8 * 3 + i] = lrintf(POSTSCALE[8 * 3 + i] * (z13 - z2)) as i16;
        data[8 * 1 + i] = lrintf(POSTSCALE[8 * 1 + i] * (z11 + z4)) as i16;
        data[8 * 7 + i] = lrintf(POSTSCALE[8 * 7 + i] * (z11 - z4)) as i16;
    }
}

pub fn ff_faandct248(data: &mut [i16; 64]) {
    let mut temp = [0.0f32; 64];
    // emms_c() no-op
    row_fdct(&mut temp, data);

    for i in 0..8 {
        let tmp0 = temp[8 * 0 + i] + temp[8 * 1 + i];
        let tmp1 = temp[8 * 2 + i] + temp[8 * 3 + i];
        let tmp2 = temp[8 * 4 + i] + temp[8 * 5 + i];
        let tmp3 = temp[8 * 6 + i] + temp[8 * 7 + i];
        let tmp4 = temp[8 * 0 + i] - temp[8 * 1 + i];
        let tmp5 = temp[8 * 2 + i] - temp[8 * 3 + i];
        let tmp6 = temp[8 * 4 + i] - temp[8 * 5 + i];
        let tmp7 = temp[8 * 6 + i] - temp[8 * 7 + i];

        let tmp10 = tmp0 + tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        let tmp13 = tmp0 - tmp3;

        data[8 * 0 + i] = lrintf(POSTSCALE[8 * 0 + i] * (tmp10 + tmp11)) as i16;
        data[8 * 4 + i] = lrintf(POSTSCALE[8 * 4 + i] * (tmp10 - tmp11)) as i16;

        let tmp12 = (tmp12 + tmp13) * A1;
        data[8 * 2 + i] = lrintf(POSTSCALE[8 * 2 + i] * (tmp13 + tmp12)) as i16;
        data[8 * 6 + i] = lrintf(POSTSCALE[8 * 6 + i] * (tmp13 - tmp12)) as i16;

        let tmp10 = tmp4 + tmp7;
        let tmp11 = tmp5 + tmp6;
        let tmp12 = tmp5 - tmp6;
        let tmp13 = tmp4 - tmp7;

        data[8 * 1 + i] = lrintf(POSTSCALE[8 * 0 + i] * (tmp10 + tmp11)) as i16;
        data[8 * 5 + i] = lrintf(POSTSCALE[8 * 4 + i] * (tmp10 - tmp11)) as i16;

        let tmp12 = (tmp12 + tmp13) * A1;
        data[8 * 3 + i] = lrintf(POSTSCALE[8 * 2 + i] * (tmp13 + tmp12)) as i16;
        data[8 * 7 + i] = lrintf(POSTSCALE[8 * 6 + i] * (tmp13 - tmp12)) as i16;
    }
}
