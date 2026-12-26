//! `libavcodec/dct32_template.c` / `dct32_float.c` / `dct32_fixed.c` (C reference port).
//! 32-point DCT used by mpegaudio.

#![allow(clippy::excessive_precision)]

#[inline(always)]
fn mulh(a: i32, b: i32) -> i32 {
    (((a as i64) * (b as i64)) >> 32) as i32
}

// FIXHR constants (same for float and fixed; fixed uses integer rounded form)
const fn fixhr(a: f64) -> i32 {
    ((a * ((1u64 << 32) as f64)) + 0.5) as i64 as i32
}

const COS0_0:  i32 = fixhr(0.50060299823519630134/2.0);
const COS0_1:  i32 = fixhr(0.50547095989754365998/2.0);
const COS0_2:  i32 = fixhr(0.51544730992262454697/2.0);
const COS0_3:  i32 = fixhr(0.53104259108978417447/2.0);
const COS0_4:  i32 = fixhr(0.55310389603444452782/2.0);
const COS0_5:  i32 = fixhr(0.58293496820613387367/2.0);
const COS0_6:  i32 = fixhr(0.62250412303566481615/2.0);
const COS0_7:  i32 = fixhr(0.67480834145500574602/2.0);
const COS0_8:  i32 = fixhr(0.74453627100229844977/2.0);
const COS0_9:  i32 = fixhr(0.83934964541552703873/2.0);
const COS0_10: i32 = fixhr(0.97256823786196069369/2.0);
const COS0_11: i32 = fixhr(1.16943993343288495515/4.0);
const COS0_12: i32 = fixhr(1.48416461631416627724/4.0);
const COS0_13: i32 = fixhr(2.05778100995341155085/8.0);
const COS0_14: i32 = fixhr(3.40760841846871878570/8.0);
const COS0_15: i32 = fixhr(10.19000812354805681150/32.0);
const COS1_0: i32 = fixhr(0.50241928618815570551/2.0);
const COS1_1: i32 = fixhr(0.52249861493968888062/2.0);
const COS1_2: i32 = fixhr(0.56694403481635770368/2.0);
const COS1_3: i32 = fixhr(0.64682178335999012954/2.0);
const COS1_4: i32 = fixhr(0.78815462345125022473/2.0);
const COS1_5: i32 = fixhr(1.06067768599034747134/4.0);
const COS1_6: i32 = fixhr(1.72244709823833392782/4.0);
const COS1_7: i32 = fixhr(5.10114861868916385802/16.0);
const COS2_0: i32 = fixhr(0.50979557910415916894/2.0);
const COS2_1: i32 = fixhr(0.60134488693504528054/2.0);
const COS2_2: i32 = fixhr(0.89997622313641570463/2.0);
const COS2_3: i32 = fixhr(2.56291544774150617881/8.0);
const COS3_0: i32 = fixhr(0.54119610014619698439/2.0);
const COS3_1: i32 = fixhr(1.30656296487637652785/4.0);
const COS4_0: i32 = fixhr(std::f64::consts::FRAC_1_SQRT_2/2.0);

macro_rules! bf {
    ($val_a:expr, $val_b:expr, $tmp0:ident, $tmp1:ident, $c:expr, $s:expr, $mul:expr) => {{
        $tmp0 = $val_a + $val_b;
        $tmp1 = $val_a - $val_b;
        $val_a = $tmp0;
        $val_b = $mul($tmp1, $c, 1i32 << ($s));
    }};
}
#[inline(always)] fn mulh3_fixed(x: u32, y: i32, s: i32) -> u32 {
    // MULH((s)*(x), y) ; s*x in C is unsigned*int => unsigned, passed as int to MULH
    let a = ((s as i64) * (x as u32 as i64)) as i32;
    mulh(a, y) as u32
}
#[inline(always)] fn mulh3_float(x: f32, y: f32, s: i32) -> f32 { (s as f32) * y * x }

#[allow(clippy::too_many_lines)]
pub fn ff_dct32_float(dst: &mut [f32; 32], src: &[f32; 32]) {
    // float path: INTFLOAT=float, SUINTFLOAT=float
    macro_rules! C { ($a:expr) => { $a as f32 }; }
    const COS0_0: f32 = 0.50060299823519630134f64 as f32 / 2.0;
    const COS0_1: f32 = 0.50547095989754365998f64 as f32 / 2.0;
    const COS0_2: f32 = 0.51544730992262454697f64 as f32 / 2.0;
    const COS0_3: f32 = 0.53104259108978417447f64 as f32 / 2.0;
    const COS0_4: f32 = 0.55310389603444452782f64 as f32 / 2.0;
    const COS0_5: f32 = 0.58293496820613387367f64 as f32 / 2.0;
    const COS0_6: f32 = 0.62250412303566481615f64 as f32 / 2.0;
    const COS0_7: f32 = 0.67480834145500574602f64 as f32 / 2.0;
    const COS0_8: f32 = 0.74453627100229844977f64 as f32 / 2.0;
    const COS0_9: f32 = 0.83934964541552703873f64 as f32 / 2.0;
    const COS0_10:f32 = 0.97256823786196069369f64 as f32 / 2.0;
    const COS0_11:f32 = 1.16943993343288495515f64 as f32 / 4.0;
    const COS0_12:f32 = 1.48416461631416627724f64 as f32 / 4.0;
    const COS0_13:f32 = 2.05778100995341155085f64 as f32 / 8.0;
    const COS0_14:f32 = 3.40760841846871878570f64 as f32 / 8.0;
    const COS0_15:f32 = 10.19000812354805681150f64 as f32 / 32.0;
    const COS1_0: f32 = 0.50241928618815570551f64 as f32 / 2.0;
    const COS1_1: f32 = 0.52249861493968888062f64 as f32 / 2.0;
    const COS1_2: f32 = 0.56694403481635770368f64 as f32 / 2.0;
    const COS1_3: f32 = 0.64682178335999012954f64 as f32 / 2.0;
    const COS1_4: f32 = 0.78815462345125022473f64 as f32 / 2.0;
    const COS1_5: f32 = 1.06067768599034747134f64 as f32 / 4.0;
    const COS1_6: f32 = 1.72244709823833392782f64 as f32 / 4.0;
    const COS1_7: f32 = 5.10114861868916385802f64 as f32 / 16.0;
    const COS2_0: f32 = 0.50979557910415916894f64 as f32 / 2.0;
    const COS2_1: f32 = 0.60134488693504528054f64 as f32 / 2.0;
    const COS2_2: f32 = 0.89997622313641570463f64 as f32 / 2.0;
    const COS2_3: f32 = 2.56291544774150617881f64 as f32 / 8.0;
    const COS3_0: f32 = 0.54119610014619698439f64 as f32 / 2.0;
    const COS3_1: f32 = 1.30656296487637652785f64 as f32 / 4.0;
    const COS4_0: f32 = std::f32::consts::FRAC_1_SQRT_2 / 2.0;

    let mut tmp0: f32; let mut tmp1: f32;
    let mut val0 = src[0];  let mut val1 = src[1];  let mut val2 = src[2];  let mut val3 = src[3];
    let mut val4 = src[4];  let mut val5 = src[5];  let mut val6 = src[6];  let mut val7 = src[7];
    let mut val8 = src[8];  let mut val9 = src[9];  let mut val10= src[10]; let mut val11= src[11];
    let mut val12= src[12]; let mut val13= src[13]; let mut val14= src[14]; let mut val15= src[15];
    let mut val16= src[16]; let mut val17= src[17]; let mut val18= src[18]; let mut val19= src[19];
    let mut val20= src[20]; let mut val21= src[21]; let mut val22= src[22]; let mut val23= src[23];
    let mut val24= src[24]; let mut val25= src[25]; let mut val26= src[26]; let mut val27= src[27];
    let mut val28= src[28]; let mut val29= src[29]; let mut val30= src[30]; let mut val31= src[31];

    macro_rules! BF { ($a:ident,$b:ident,$c:expr,$s:expr) => {{ tmp0=$a+$b; tmp1=$a-$b; $a=tmp0; $b=mulh3_float(tmp1,$c,1i32<<$s); }}; }
    macro_rules! BF0 { ($a:ident,$b:ident,$ai:expr,$bi:expr,$c:expr,$s:expr) => {{ tmp0=src[$ai]+src[$bi]; tmp1=src[$ai]-src[$bi]; $a=tmp0; $b=mulh3_float(tmp1,$c,1i32<<$s); }}; }
    macro_rules! BF1 { ($a:ident,$b:ident,$c:ident,$d:ident) => {{ BF!($a,$b,COS4_0,1); BF!($c,$d,-COS4_0,1); $c += $d; }}; }
    macro_rules! BF2 { ($a:ident,$b:ident,$c:ident,$d:ident) => {{ BF!($a,$b,COS4_0,1); BF!($c,$d,-COS4_0,1); $c += $d; $a += $c; $c += $b; $b += $d; }}; }

    BF0!(val0, val31, 0,31, COS0_0, 1);
    BF0!(val15,val16,15,16, COS0_15,5);
    BF!(val0, val15, COS1_0, 1);
    BF!(val16,val31,-COS1_0,1);
    BF0!(val7, val24, 7,24, COS0_7, 1);
    BF0!(val8, val23, 8,23, COS0_8, 1);
    BF!(val7, val8,  COS1_7, 4);
    BF!(val23,val24,-COS1_7,4);
    BF!(val0, val7,  COS2_0, 1);
    BF!(val8, val15,-COS2_0,1);
    BF!(val16,val23, COS2_0, 1);
    BF!(val24,val31,-COS2_0,1);
    BF0!(val3, val28, 3,28, COS0_3, 1);
    BF0!(val12,val19,12,19, COS0_12,2);
    BF!(val3, val12, COS1_3, 1);
    BF!(val19,val28,-COS1_3,1);
    BF0!(val4, val27, 4,27, COS0_4, 1);
    BF0!(val11,val20,11,20, COS0_11,2);
    BF!(val4, val11, COS1_4, 1);
    BF!(val20,val27,-COS1_4,1);
    BF!(val3, val4,  COS2_3, 3);
    BF!(val11,val12,-COS2_3,3);
    BF!(val19,val20, COS2_3, 3);
    BF!(val27,val28,-COS2_3,3);
    BF!(val0, val3,  COS3_0, 1);
    BF!(val4, val7, -COS3_0, 1);
    BF!(val8, val11, COS3_0, 1);
    BF!(val12,val15,-COS3_0, 1);
    BF!(val16,val19, COS3_0, 1);
    BF!(val20,val23,-COS3_0, 1);
    BF!(val24,val27, COS3_0, 1);
    BF!(val28,val31,-COS3_0, 1);

    BF0!(val1, val30, 1,30, COS0_1, 1);
    BF0!(val14,val17,14,17, COS0_14,3);
    BF!(val1, val14, COS1_1, 1);
    BF!(val17,val30,-COS1_1,1);
    BF0!(val6, val25, 6,25, COS0_6, 1);
    BF0!(val9, val22, 9,22, COS0_9, 1);
    BF!(val6, val9,  COS1_6, 2);
    BF!(val22,val25,-COS1_6,2);
    BF!(val1, val6,  COS2_1, 1);
    BF!(val9, val14,-COS2_1,1);
    BF!(val17,val22, COS2_1, 1);
    BF!(val25,val30,-COS2_1,1);

    BF0!(val2, val29, 2,29, COS0_2, 1);
    BF0!(val13,val18,13,18, COS0_13,3);
    BF!(val2, val13, COS1_2, 1);
    BF!(val18,val29,-COS1_2,1);
    BF0!(val5, val26, 5,26, COS0_5, 1);
    BF0!(val10,val21,10,21, COS0_10,1);
    BF!(val5, val10, COS1_5, 2);
    BF!(val21,val26,-COS1_5,2);
    BF!(val2, val5,  COS2_2, 1);
    BF!(val10,val13,-COS2_2,1);
    BF!(val18,val21, COS2_2, 1);
    BF!(val26,val29,-COS2_2,1);
    BF!(val1, val2,  COS3_1, 2);
    BF!(val5, val6, -COS3_1, 2);
    BF!(val9, val10, COS3_1, 2);
    BF!(val13,val14,-COS3_1, 2);
    BF!(val17,val18, COS3_1, 2);
    BF!(val21,val22,-COS3_1, 2);
    BF!(val25,val26, COS3_1, 2);
    BF!(val29,val30,-COS3_1, 2);

    BF1!(val0, val1, val2, val3);
    BF2!(val4, val5, val6, val7);
    BF1!(val8, val9, val10,val11);
    BF2!(val12,val13,val14,val15);
    BF1!(val16,val17,val18,val19);
    BF2!(val20,val21,val22,val23);
    BF1!(val24,val25,val26,val27);
    BF2!(val28,val29,val30,val31);

    val8 += val12; val12 += val10; val10 += val14; val14 += val9;
    val9 += val13;  val13 += val11; val11 += val15;

    dst[ 0]=val0; dst[16]=val1; dst[ 8]=val2; dst[24]=val3;
    dst[ 4]=val4; dst[20]=val5; dst[12]=val6; dst[28]=val7;
    dst[ 2]=val8; dst[18]=val9; dst[10]=val10;dst[26]=val11;
    dst[ 6]=val12;dst[22]=val13;dst[14]=val14;dst[30]=val15;

    val24 += val28; val28 += val26; val26 += val30; val30 += val25;
    val25 += val29; val29 += val27; val27 += val31;

    dst[ 1]=val16+val24; dst[17]=val17+val25; dst[ 9]=val18+val26; dst[25]=val19+val27;
    dst[ 5]=val20+val28; dst[21]=val21+val29; dst[13]=val22+val30; dst[29]=val23+val31;
    dst[ 3]=val24+val20; dst[19]=val25+val21; dst[11]=val26+val22; dst[27]=val27+val23;
    dst[ 7]=val28+val18; dst[23]=val29+val19; dst[15]=val30+val17; dst[31]=val31;
}

#[allow(clippy::too_many_lines)]
pub fn ff_dct32_fixed(dst: &mut [i32; 32], src: &[i32; 32]) {
    // fixed path: INTFLOAT=int, SUINTFLOAT=unsigned
    let mut val0: u32 = 0;  let mut val1: u32 = 0;  let mut val2: u32 = 0;  let mut val3: u32 = 0;
    let mut val4: u32 = 0;  let mut val5: u32 = 0;  let mut val6: u32 = 0;  let mut val7: u32 = 0;
    let mut val8: u32 = 0;  let mut val9: u32 = 0;  let mut val10:u32 = 0;  let mut val11:u32 = 0;
    let mut val12:u32 = 0;  let mut val13:u32 = 0;  let mut val14:u32 = 0;  let mut val15:u32 = 0;
    let mut val16:u32 = 0;  let mut val17:u32 = 0;  let mut val18:u32 = 0;  let mut val19:u32 = 0;
    let mut val20:u32 = 0;  let mut val21:u32 = 0;  let mut val22:u32 = 0;  let mut val23:u32 = 0;
    let mut val24:u32 = 0;  let mut val25:u32 = 0;  let mut val26:u32 = 0;  let mut val27:u32 = 0;
    let mut val28:u32 = 0;  let mut val29:u32 = 0;  let mut val30:u32 = 0;  let mut val31:u32 = 0;

    #[inline(always)] fn bf(a: &mut u32, b: &mut u32, c: i32, s: i32) {
        let tmp0 = a.wrapping_add(*b);
        let tmp1 = a.wrapping_sub(*b);
        *a = tmp0;
        *b = mulh3_fixed(tmp1, c, 1i32 << s);
    }
    #[inline(always)] fn bf0(a: &mut u32, b: &mut u32, ai: u32, bi: u32, c: i32, s: i32) {
        let tmp0 = ai.wrapping_add(bi);
        let tmp1 = ai.wrapping_sub(bi);
        *a = tmp0;
        *b = mulh3_fixed(tmp1, c, 1i32 << s);
    }
    #[inline(always)] fn bf1(a: &mut u32, b: &mut u32, c: &mut u32, d: &mut u32) {
        bf(a,b,COS4_0,1); bf(c,d,-COS4_0,1); *c = c.wrapping_add(*d);
    }
    #[inline(always)] fn bf2(a: &mut u32, b: &mut u32, c: &mut u32, d: &mut u32) {
        bf(a,b,COS4_0,1); bf(c,d,-COS4_0,1); *c = c.wrapping_add(*d); *a = a.wrapping_add(*c); *c = c.wrapping_add(*b); *b = b.wrapping_add(*d);
    }
    let t = |i:usize| src[i] as u32;

    bf0(&mut val0, &mut val31, t(0),t(31), COS0_0, 1);
    bf0(&mut val15,&mut val16,t(15),t(16), COS0_15,5);
    bf(&mut val0, &mut val15, COS1_0, 1);
    bf(&mut val16,&mut val31,-COS1_0,1);
    bf0(&mut val7, &mut val24, t(7),t(24), COS0_7, 1);
    bf0(&mut val8, &mut val23, t(8),t(23), COS0_8, 1);
    bf(&mut val7, &mut val8,  COS1_7, 4);
    bf(&mut val23,&mut val24,-COS1_7,4);
    bf(&mut val0, &mut val7,  COS2_0, 1);
    bf(&mut val8, &mut val15,-COS2_0,1);
    bf(&mut val16,&mut val23, COS2_0, 1);
    bf(&mut val24,&mut val31,-COS2_0,1);
    bf0(&mut val3, &mut val28, t(3),t(28), COS0_3, 1);
    bf0(&mut val12,&mut val19,t(12),t(19), COS0_12,2);
    bf(&mut val3, &mut val12, COS1_3, 1);
    bf(&mut val19,&mut val28,-COS1_3,1);
    bf0(&mut val4, &mut val27, t(4),t(27), COS0_4, 1);
    bf0(&mut val11,&mut val20,t(11),t(20), COS0_11,2);
    bf(&mut val4, &mut val11, COS1_4, 1);
    bf(&mut val20,&mut val27,-COS1_4,1);
    bf(&mut val3, &mut val4,  COS2_3, 3);
    bf(&mut val11,&mut val12,-COS2_3,3);
    bf(&mut val19,&mut val20, COS2_3, 3);
    bf(&mut val27,&mut val28,-COS2_3,3);
    bf(&mut val0, &mut val3,  COS3_0, 1);
    bf(&mut val4, &mut val7, -COS3_0, 1);
    bf(&mut val8, &mut val11, COS3_0, 1);
    bf(&mut val12,&mut val15,-COS3_0, 1);
    bf(&mut val16,&mut val19, COS3_0, 1);
    bf(&mut val20,&mut val23,-COS3_0, 1);
    bf(&mut val24,&mut val27, COS3_0, 1);
    bf(&mut val28,&mut val31,-COS3_0, 1);

    bf0(&mut val1, &mut val30, t(1),t(30), COS0_1, 1);
    bf0(&mut val14,&mut val17,t(14),t(17), COS0_14,3);
    bf(&mut val1, &mut val14, COS1_1, 1);
    bf(&mut val17,&mut val30,-COS1_1,1);
    bf0(&mut val6, &mut val25, t(6),t(25), COS0_6, 1);
    bf0(&mut val9, &mut val22, t(9),t(22), COS0_9, 1);
    bf(&mut val6, &mut val9,  COS1_6, 2);
    bf(&mut val22,&mut val25,-COS1_6,2);
    bf(&mut val1, &mut val6,  COS2_1, 1);
    bf(&mut val9, &mut val14,-COS2_1,1);
    bf(&mut val17,&mut val22, COS2_1, 1);
    bf(&mut val25,&mut val30,-COS2_1,1);

    bf0(&mut val2, &mut val29, t(2),t(29), COS0_2, 1);
    bf0(&mut val13,&mut val18,t(13),t(18), COS0_13,3);
    bf(&mut val2, &mut val13, COS1_2, 1);
    bf(&mut val18,&mut val29,-COS1_2,1);
    bf0(&mut val5, &mut val26, t(5),t(26), COS0_5, 1);
    bf0(&mut val10,&mut val21,t(10),t(21), COS0_10,1);
    bf(&mut val5, &mut val10, COS1_5, 2);
    bf(&mut val21,&mut val26,-COS1_5,2);
    bf(&mut val2, &mut val5,  COS2_2, 1);
    bf(&mut val10,&mut val13,-COS2_2,1);
    bf(&mut val18,&mut val21, COS2_2, 1);
    bf(&mut val26,&mut val29,-COS2_2,1);
    bf(&mut val1, &mut val2,  COS3_1, 2);
    bf(&mut val5, &mut val6, -COS3_1, 2);
    bf(&mut val9, &mut val10, COS3_1, 2);
    bf(&mut val13,&mut val14,-COS3_1, 2);
    bf(&mut val17,&mut val18, COS3_1, 2);
    bf(&mut val21,&mut val22,-COS3_1, 2);
    bf(&mut val25,&mut val26, COS3_1, 2);
    bf(&mut val29,&mut val30,-COS3_1, 2);

    bf1(&mut val0, &mut val1, &mut val2, &mut val3);
    bf2(&mut val4, &mut val5, &mut val6, &mut val7);
    bf1(&mut val8, &mut val9, &mut val10,&mut val11);
    bf2(&mut val12,&mut val13,&mut val14,&mut val15);
    bf1(&mut val16,&mut val17,&mut val18,&mut val19);
    bf2(&mut val20,&mut val21,&mut val22,&mut val23);
    bf1(&mut val24,&mut val25,&mut val26,&mut val27);
    bf2(&mut val28,&mut val29,&mut val30,&mut val31);

    val8 = val8.wrapping_add(val12); val12 = val12.wrapping_add(val10); val10 = val10.wrapping_add(val14); val14 = val14.wrapping_add(val9);
    val9 = val9.wrapping_add(val13);  val13 = val13.wrapping_add(val11); val11 = val11.wrapping_add(val15);

    dst[ 0]=val0 as i32; dst[16]=val1 as i32; dst[ 8]=val2 as i32; dst[24]=val3 as i32;
    dst[ 4]=val4 as i32; dst[20]=val5 as i32; dst[12]=val6 as i32; dst[28]=val7 as i32;
    dst[ 2]=val8 as i32; dst[18]=val9 as i32; dst[10]=val10 as i32;dst[26]=val11 as i32;
    dst[ 6]=val12 as i32;dst[22]=val13 as i32;dst[14]=val14 as i32;dst[30]=val15 as i32;

    val24 = val24.wrapping_add(val28); val28 = val28.wrapping_add(val26); val26 = val26.wrapping_add(val30); val30 = val30.wrapping_add(val25);
    val25 = val25.wrapping_add(val29); val29 = val29.wrapping_add(val27); val27 = val27.wrapping_add(val31);

    dst[ 1]=(val16.wrapping_add(val24)) as i32; dst[17]=(val17.wrapping_add(val25)) as i32; dst[ 9]=(val18.wrapping_add(val26)) as i32; dst[25]=(val19.wrapping_add(val27)) as i32;
    dst[ 5]=(val20.wrapping_add(val28)) as i32; dst[21]=(val21.wrapping_add(val29)) as i32; dst[13]=(val22.wrapping_add(val30)) as i32; dst[29]=(val23.wrapping_add(val31)) as i32;
    dst[ 3]=(val24.wrapping_add(val20)) as i32; dst[19]=(val25.wrapping_add(val21)) as i32; dst[11]=(val26.wrapping_add(val22)) as i32; dst[27]=(val27.wrapping_add(val23)) as i32;
    dst[ 7]=(val28.wrapping_add(val18)) as i32; dst[23]=(val29.wrapping_add(val19)) as i32; dst[15]=(val30.wrapping_add(val17)) as i32; dst[31]=val31 as i32;
}

