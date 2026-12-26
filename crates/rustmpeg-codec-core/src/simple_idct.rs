// simple_idct: literal port of libavcodec/simple_idct_template.c (FFmpeg release/9.1)
//
// Note: C only applies the DC-only row fast path when IN_IDCT_DEPTH == 16.
// For IN_IDCT_DEPTH == 32 (int32_10bit) the fast path is disabled in C
// ("TODO: Add DC-only support for int32_t input"), so we must not take it.

#[derive(Clone, Copy)]
struct P { w1:i32,w2:i32,w3:i32,w4:i32,w5:i32,w6:i32,w7:i32,row_shift:i32,col_shift:i32,dc_shift:i32, dc_shortcut: bool }

const P8: P  = P{w1:22725,w2:21407,w3:19266,w4:16383,w5:12873,w6:8867, w7:4520, row_shift:11, col_shift:20, dc_shift:3, dc_shortcut:true};
const P10: P = P{w1:22725,w2:21407,w3:19265,w4:16384,w5:12873,w6:8867, w7:4520, row_shift:12, col_shift:19, dc_shift:2, dc_shortcut:true};
const P10_32: P = P{w1:22725,w2:21407,w3:19265,w4:16384,w5:12873,w6:8867,w7:4520,row_shift:13,col_shift:21,dc_shift:2, dc_shortcut:false};
const P12: P = P{w1:45451,w2:42813,w3:38531,w4:32767,w5:25746,w6:17734,w7:9041,row_shift:16,col_shift:17,dc_shift:-1, dc_shortcut:true};

#[inline(always)]
fn dc_temp(v: i16, p: P, extra_shift: i32) -> i16 {
    let s = p.dc_shift - extra_shift;
    if s >= 0 { ((v as i32) << s) as i16 }
    else { (((v as i32) + (1 << (-s - 1))) >> (-s)) as i16 }
}

fn idct_row_cond_dc(block: &mut [i16; 64], row: usize, p: P, extra_shift: i32) {
    let off = row * 8;
    let all_zero = block[off+1]==0 && block[off+2]==0 && block[off+3]==0 && block[off+4]==0 && block[off+5]==0 && block[off+6]==0 && block[off+7]==0;
    if all_zero && p.dc_shortcut { let t = dc_temp(block[off], p, extra_shift); for i in 0..8 { block[off+i] = t; } return; }
    // When dc_shortcut is false (int32_10bit), fall through to full computation
    // even for DC-only rows, matching C (IN_IDCT_DEPTH==32 path).

    let mut a0 = p.w4.wrapping_mul(block[off + 0] as i32).wrapping_add(1 << (p.row_shift + extra_shift - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(p.w2.wrapping_mul(block[off + 2] as i32));
    a1 = a1.wrapping_add(p.w6.wrapping_mul(block[off + 2] as i32));
    a2 = a2.wrapping_sub(p.w6.wrapping_mul(block[off + 2] as i32));
    a3 = a3.wrapping_sub(p.w2.wrapping_mul(block[off + 2] as i32));

    let mut b0 = p.w1.wrapping_mul(block[off + 1] as i32).wrapping_add(p.w3.wrapping_mul(block[off + 3] as i32));
    let mut b1 = p.w3.wrapping_mul(block[off + 1] as i32).wrapping_add((-p.w7).wrapping_mul(block[off + 3] as i32));
    let mut b2 = p.w5.wrapping_mul(block[off + 1] as i32).wrapping_add((-p.w1).wrapping_mul(block[off + 3] as i32));
    let mut b3 = p.w7.wrapping_mul(block[off + 1] as i32).wrapping_add((-p.w5).wrapping_mul(block[off + 3] as i32));

    if block[off+4]!=0 || block[off+5]!=0 || block[off+6]!=0 || block[off+7]!=0 {
        a0 = a0.wrapping_add(p.w4.wrapping_mul(block[off + 4] as i32)).wrapping_add(p.w6.wrapping_mul(block[off + 6] as i32));
        a1 = a1.wrapping_add((-p.w4).wrapping_mul(block[off + 4] as i32)).wrapping_add((-p.w2).wrapping_mul(block[off + 6] as i32));
        a2 = a2.wrapping_add((-p.w4).wrapping_mul(block[off + 4] as i32)).wrapping_add(p.w2.wrapping_mul(block[off + 6] as i32));
        a3 = a3.wrapping_add(p.w4.wrapping_mul(block[off + 4] as i32)).wrapping_add((-p.w6).wrapping_mul(block[off + 6] as i32));

        b0 = b0.wrapping_add(p.w5.wrapping_mul(block[off + 5] as i32));
        b0 = b0.wrapping_add(p.w7.wrapping_mul(block[off + 7] as i32));
        b1 = b1.wrapping_add((-p.w1).wrapping_mul(block[off + 5] as i32));
        b1 = b1.wrapping_add((-p.w5).wrapping_mul(block[off + 7] as i32));
        b2 = b2.wrapping_add(p.w7.wrapping_mul(block[off + 5] as i32));
        b2 = b2.wrapping_add(p.w3.wrapping_mul(block[off + 7] as i32));
        b3 = b3.wrapping_add(p.w3.wrapping_mul(block[off + 5] as i32));
        b3 = b3.wrapping_add((-p.w1).wrapping_mul(block[off + 7] as i32));
    }

    let s = p.row_shift + extra_shift;
    block[off + 0] = (a0.wrapping_add(b0) >> s) as i16;
    block[off + 7] = (a0.wrapping_sub(b0) >> s) as i16;
    block[off + 1] = (a1.wrapping_add(b1) >> s) as i16;
    block[off + 6] = (a1.wrapping_sub(b1) >> s) as i16;
    block[off + 2] = (a2.wrapping_add(b2) >> s) as i16;
    block[off + 5] = (a2.wrapping_sub(b2) >> s) as i16;
    block[off + 3] = (a3.wrapping_add(b3) >> s) as i16;
    block[off + 4] = (a3.wrapping_sub(b3) >> s) as i16;
}

#[inline(always)]
fn col_core(block: &[i16; 64], col: usize, p: P) -> (i32,i32,i32,i32,i32,i32,i32,i32) {
    let bias = (1i32 << (p.col_shift - 1)) / p.w4;
    let mut a0 = p.w4.wrapping_mul((block[col + 8*0] as i32).wrapping_add(bias));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(p.w2.wrapping_mul(block[col + 8*2] as i32));
    a1 = a1.wrapping_add(p.w6.wrapping_mul(block[col + 8*2] as i32));
    a2 = a2.wrapping_add((-p.w6).wrapping_mul(block[col + 8*2] as i32));
    a3 = a3.wrapping_add((-p.w2).wrapping_mul(block[col + 8*2] as i32));

    let mut b0 = p.w1.wrapping_mul(block[col + 8*1] as i32);
    let mut b1 = p.w3.wrapping_mul(block[col + 8*1] as i32);
    let mut b2 = p.w5.wrapping_mul(block[col + 8*1] as i32);
    let mut b3 = p.w7.wrapping_mul(block[col + 8*1] as i32);

    b0 = b0.wrapping_add(p.w3.wrapping_mul(block[col + 8*3] as i32));
    b1 = b1.wrapping_add((-p.w7).wrapping_mul(block[col + 8*3] as i32));
    b2 = b2.wrapping_add((-p.w1).wrapping_mul(block[col + 8*3] as i32));
    b3 = b3.wrapping_add((-p.w5).wrapping_mul(block[col + 8*3] as i32));

    if block[col + 8*4] != 0 {
        a0 = a0.wrapping_add(p.w4.wrapping_mul(block[col + 8*4] as i32));
        a1 = a1.wrapping_add((-p.w4).wrapping_mul(block[col + 8*4] as i32));
        a2 = a2.wrapping_add((-p.w4).wrapping_mul(block[col + 8*4] as i32));
        a3 = a3.wrapping_add(p.w4.wrapping_mul(block[col + 8*4] as i32));
    }
    if block[col + 8*5] != 0 {
        b0 = b0.wrapping_add(p.w5.wrapping_mul(block[col + 8*5] as i32));
        b1 = b1.wrapping_add((-p.w1).wrapping_mul(block[col + 8*5] as i32));
        b2 = b2.wrapping_add(p.w7.wrapping_mul(block[col + 8*5] as i32));
        b3 = b3.wrapping_add(p.w3.wrapping_mul(block[col + 8*5] as i32));
    }
    if block[col + 8*6] != 0 {
        a0 = a0.wrapping_add(p.w6.wrapping_mul(block[col + 8*6] as i32));
        a1 = a1.wrapping_add((-p.w2).wrapping_mul(block[col + 8*6] as i32));
        a2 = a2.wrapping_add(p.w2.wrapping_mul(block[col + 8*6] as i32));
        a3 = a3.wrapping_add((-p.w6).wrapping_mul(block[col + 8*6] as i32));
    }
    if block[col + 8*7] != 0 {
        b0 = b0.wrapping_add(p.w7.wrapping_mul(block[col + 8*7] as i32));
        b1 = b1.wrapping_add((-p.w5).wrapping_mul(block[col + 8*7] as i32));
        b2 = b2.wrapping_add(p.w3.wrapping_mul(block[col + 8*7] as i32));
        b3 = b3.wrapping_add((-p.w1).wrapping_mul(block[col + 8*7] as i32));
    }
    (a0,a1,a2,a3,b0,b1,b2,b3)
}

fn idct_sparse_col(block: &mut [i16; 64], col: usize, p: P) {
    let (a0,a1,a2,a3,b0,b1,b2,b3) = col_core(block, col, p);
    let s = p.col_shift;
    block[col + 8*0] = (a0.wrapping_add(b0) >> s) as i16;
    block[col + 8*1] = (a1.wrapping_add(b1) >> s) as i16;
    block[col + 8*2] = (a2.wrapping_add(b2) >> s) as i16;
    block[col + 8*3] = (a3.wrapping_add(b3) >> s) as i16;
    block[col + 8*4] = (a3.wrapping_sub(b3) >> s) as i16;
    block[col + 8*5] = (a2.wrapping_sub(b2) >> s) as i16;
    block[col + 8*6] = (a1.wrapping_sub(b1) >> s) as i16;
    block[col + 8*7] = (a0.wrapping_sub(b0) >> s) as i16;
}

#[inline(always)] fn av_clip_uint8(x: i32) -> u8 { if x & !0xFF != 0 { (!x >> 31) as u8 } else { x as u8 } }

fn idct_sparse_col_put(dest: &mut [u8], line_size: isize, block: &[i16; 64], col: usize, p: P) {
    let (a0,a1,a2,a3,b0,b1,b2,b3) = col_core(block, col, p);
    let s = p.col_shift;
    let mut off = col;
    let vals = [(a0.wrapping_add(b0))>>s,(a1.wrapping_add(b1))>>s,(a2.wrapping_add(b2))>>s,(a3.wrapping_add(b3))>>s,(a3.wrapping_sub(b3))>>s,(a2.wrapping_sub(b2))>>s,(a1.wrapping_sub(b1))>>s,(a0.wrapping_sub(b0))>>s];
    for i in 0..8 { dest[off] = av_clip_uint8(vals[i]); off = (off as isize + line_size) as usize; }
}
fn idct_sparse_col_add(dest: &mut [u8], line_size: isize, block: &[i16; 64], col: usize, p: P) {
    let (a0,a1,a2,a3,b0,b1,b2,b3) = col_core(block, col, p);
    let s = p.col_shift;
    let mut off = col;
    let vals = [(a0.wrapping_add(b0))>>s,(a1.wrapping_add(b1))>>s,(a2.wrapping_add(b2))>>s,(a3.wrapping_add(b3))>>s,(a3.wrapping_sub(b3))>>s,(a2.wrapping_sub(b2))>>s,(a1.wrapping_sub(b1))>>s,(a0.wrapping_sub(b0))>>s];
    for i in 0..8 { dest[off] = av_clip_uint8(dest[off] as i32 + vals[i]); off = (off as isize + line_size) as usize; }
}

fn idct(p: P, block: &mut [i16; 64]) { for i in 0..8 { idct_row_cond_dc(block, i, p, 0); } for i in 0..8 { idct_sparse_col(block, i, p); } }
fn idct_put(p: P, dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) { for i in 0..8 { idct_row_cond_dc(block, i, p, 0); } for i in 0..8 { idct_sparse_col_put(dest, line_size, block, i, p); } }
fn idct_add(p: P, dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) { for i in 0..8 { idct_row_cond_dc(block, i, p, 0); } for i in 0..8 { idct_sparse_col_add(dest, line_size, block, i, p); } }

pub fn ff_simple_idct_int16_8bit(block: &mut [i16; 64]) { idct(P8, block); }
pub fn ff_simple_idct_put_int16_8bit(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) { idct_put(P8, dest, line_size, block); }
pub fn ff_simple_idct_add_int16_8bit(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) { idct_add(P8, dest, line_size, block); }
pub fn ff_simple_idct_int16_10bit(block: &mut [i16; 64]) { idct(P10, block); }
pub fn ff_simple_idct_put_int16_10bit(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) { idct_put(P10, dest, line_size, block); }
pub fn ff_simple_idct_add_int16_10bit(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) { idct_add(P10, dest, line_size, block); }
pub fn ff_simple_idct_int32_10bit(block: &mut [i16; 64]) { idct(P10_32, block); }
pub fn ff_simple_idct_put_int32_10bit(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) { idct_put(P10_32, dest, line_size, block); }
pub fn ff_simple_idct_add_int32_10bit(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) { idct_add(P10_32, dest, line_size, block); }
pub fn ff_simple_idct_int16_12bit(block: &mut [i16; 64]) { idct(P12, block); }
pub fn ff_simple_idct_put_int16_12bit(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) { idct_put(P12, dest, line_size, block); }
pub fn ff_simple_idct_add_int16_12bit(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) { idct_add(P12, dest, line_size, block); }

// ---- 2x4x8 / 4x8 / 8x4 / 4x4 variants (FFmpeg simple_idct.c) ----

#[inline(always)]
fn idct4col_put(dest: &mut [u8], line_size: isize, col: &[i16; 64], col_off: usize) {
    // CN_SHIFT=12, C1=2676, C2=1108, C_SHIFT=17
    const C1: i32 = 2676;
    const C2: i32 = 1108;
    const C_SHIFT: i32 = 17;
    const CN_SHIFT: i32 = 12;
    let a0 = col[col_off + 8 * 0] as i32;
    let a1 = col[col_off + 8 * 2] as i32;
    let a2 = col[col_off + 8 * 4] as i32;
    let a3 = col[col_off + 8 * 6] as i32;
    let c0 = ((a0 + a2) * (1 << (CN_SHIFT - 1))) + (1 << (C_SHIFT - 1));
    let c2 = ((a0 - a2) * (1 << (CN_SHIFT - 1))) + (1 << (C_SHIFT - 1));
    let c1 = a1 * C1 + a3 * C2;
    let c3 = a1 * C2 - a3 * C1;
    let mut off = col_off;
    dest[off] = av_clip_uint8((c0 + c1) >> C_SHIFT);
    off = (off as isize + line_size) as usize;
    dest[off] = av_clip_uint8((c2 + c3) >> C_SHIFT);
    off = (off as isize + line_size) as usize;
    dest[off] = av_clip_uint8((c2 - c3) >> C_SHIFT);
    off = (off as isize + line_size) as usize;
    dest[off] = av_clip_uint8((c0 - c1) >> C_SHIFT);
}

pub fn ff_simple_idct248_put(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    // butterfly
    for i in 0..4 {
        let base = i * 2 * 8;
        for k in 0..8 {
            let a0 = block[base + k];
            let a1 = block[base + 8 + k];
            block[base + k] = a0.wrapping_add(a1);
            block[base + 8 + k] = a0.wrapping_sub(a1);
        }
    }
    // IDCT8 on each line
    for i in 0..8 {
        idct_row_cond_dc(block, i, P8, 0);
    }
    // IDCT4 and store
    for i in 0..8 {
        idct4col_put(dest, 2 * line_size, block, i);
        let dest2_off = (line_size) as usize;
        idct4col_put_off(dest, dest2_off + i, 2 * line_size, block, 8 + i);
    }
}

#[inline(always)]
fn idct4col_put_off(dest: &mut [u8], dest_off: usize, line_size: isize, col: &[i16; 64], col_off: usize) {
    const C1: i32 = 2676;
    const C2: i32 = 1108;
    const C_SHIFT: i32 = 17;
    const CN_SHIFT: i32 = 12;
    let a0 = col[col_off + 8 * 0] as i32;
    let a1 = col[col_off + 8 * 2] as i32;
    let a2 = col[col_off + 8 * 4] as i32;
    let a3 = col[col_off + 8 * 6] as i32;
    let c0 = ((a0 + a2) * (1 << (CN_SHIFT - 1))) + (1 << (C_SHIFT - 1));
    let c2 = ((a0 - a2) * (1 << (CN_SHIFT - 1))) + (1 << (C_SHIFT - 1));
    let c1 = a1 * C1 + a3 * C2;
    let c3 = a1 * C2 - a3 * C1;
    let mut off = dest_off;
    dest[off] = av_clip_uint8((c0 + c1) >> C_SHIFT);
    off = (off as isize + line_size) as usize;
    dest[off] = av_clip_uint8((c2 + c3) >> C_SHIFT);
    off = (off as isize + line_size) as usize;
    dest[off] = av_clip_uint8((c2 - c3) >> C_SHIFT);
    off = (off as isize + line_size) as usize;
    dest[off] = av_clip_uint8((c0 - c1) >> C_SHIFT);
}

#[inline(always)]
fn idct4col_add(dest: &mut [u8], line_size: isize, col: &[i16; 64], col_off: usize) {
    // WMV2 variant: CN_SHIFT=12, C1=3784, C2=1567, C3=2896, C_SHIFT=17
    const C1: i32 = 3784;
    const C2: i32 = 1567;
    const C3: i32 = 2896;
    const C_SHIFT: i32 = 17;
    let a0 = col[col_off + 8 * 0] as i32;
    let a1 = col[col_off + 8 * 1] as i32;
    let a2 = col[col_off + 8 * 2] as i32;
    let a3 = col[col_off + 8 * 3] as i32;
    let c0 = (a0 + a2) * C3 + (1 << (C_SHIFT - 1));
    let c2 = (a0 - a2) * C3 + (1 << (C_SHIFT - 1));
    let c1 = a1 * C1 + a3 * C2;
    let c3 = a1 * C2 - a3 * C1;
    let mut off = col_off;
    dest[off] = av_clip_uint8(dest[off] as i32 + ((c0 + c1) >> C_SHIFT));
    off = (off as isize + line_size) as usize;
    dest[off] = av_clip_uint8(dest[off] as i32 + ((c2 + c3) >> C_SHIFT));
    off = (off as isize + line_size) as usize;
    dest[off] = av_clip_uint8(dest[off] as i32 + ((c2 - c3) >> C_SHIFT));
    off = (off as isize + line_size) as usize;
    dest[off] = av_clip_uint8(dest[off] as i32 + ((c0 - c1) >> C_SHIFT));
}

#[inline(always)]
fn idct4row(row: &mut [i16; 64], row_off: usize) {
    // Match C: c0..c3 are unsigned, shifts are logical.
    const R1: i32 = 30274;
    const R2: i32 = 12540;
    const R3: i32 = 23170;
    const R_SHIFT: u32 = 11;
    let a0 = row[row_off + 0] as i32;
    let a1 = row[row_off + 1] as i32;
    let a2 = row[row_off + 2] as i32;
    let a3 = row[row_off + 3] as i32;
    let c0 = ((a0 + a2) * R3 + (1 << (R_SHIFT - 1))) as u32;
    let c2 = ((a0 - a2) * R3 + (1 << (R_SHIFT - 1))) as u32;
    let c1 = (a1 * R1 + a3 * R2) as u32;
    let c3 = (a1 * R2 - a3 * R1) as u32;
    row[row_off + 0] = (c0.wrapping_add(c1) >> R_SHIFT) as i16;
    row[row_off + 1] = (c2.wrapping_add(c3) >> R_SHIFT) as i16;
    row[row_off + 2] = (c2.wrapping_sub(c3) >> R_SHIFT) as i16;
    row[row_off + 3] = (c0.wrapping_sub(c1) >> R_SHIFT) as i16;
}

pub fn ff_simple_idct84_add(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    for i in 0..4 {
        idct_row_cond_dc(block, i, P8, 0);
    }
    for i in 0..8 {
        idct4col_add(dest, line_size, block, i);
    }
}

pub fn ff_simple_idct48_add(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    for i in 0..8 {
        idct4row(block, i * 8);
    }
    for i in 0..4 {
        idct_sparse_col_add(dest, line_size, block, i, P8);
    }
}

pub fn ff_simple_idct44_add(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    for i in 0..4 {
        idct4row(block, i * 8);
    }
    for i in 0..4 {
        idct4col_add(dest, line_size, block, i);
    }
}
