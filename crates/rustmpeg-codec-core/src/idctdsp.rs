//! `libavcodec/idctdsp.c` / `idctdsp.h` - literal port of IDCT DSP context.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use crate::avcodec::AVCodecContext;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum IdctPermutationType {
    FfIdctPermNone = 0,
    FfIdctPermLibmpeg2 = 1,
    FfIdctPermSimple = 2,
    FfIdctPermTranspose = 3,
    FfIdctPermParttrans = 4,
    FfIdctPermSse2 = 5,
}
pub use IdctPermutationType::*;

pub fn ff_permute_scantable(dst: &mut [u8; 64], src: &[u8; 64], permutation: &[u8; 64]) {
    for i in 0..64 {
        let j = src[i] as usize;
        dst[i] = permutation[j];
    }
}

pub fn ff_init_scantable_permutation(idct_permutation: &mut [u8; 64], perm_type: IdctPermutationType) {
    match perm_type {
        FfIdctPermNone => {
            for i in 0..64 { idct_permutation[i] = i as u8; }
        }
        FfIdctPermLibmpeg2 => {
            for i in 0..64 { idct_permutation[i] = ((i & 0x38) | ((i & 6) >> 1) | ((i & 1) << 2)) as u8; }
        }
        FfIdctPermTranspose => {
            for i in 0..64 { idct_permutation[i] = (((i & 7) << 3) | (i >> 3)) as u8; }
        }
        FfIdctPermParttrans => {
            for i in 0..64 { idct_permutation[i] = ((i & 0x24) | ((i & 3) << 3) | ((i >> 3) & 3)) as u8; }
        }
        _ => {
            // Fallback: identity (C logs error; we keep deterministic).
            for i in 0..64 { idct_permutation[i] = i as u8; }
        }
    }
}

#[inline(always)]
fn av_clip_uint8(x: i32) -> u8 {
    if x & !0xFF != 0 { (!x >> 31) as u8 } else { x as u8 }
}

pub fn ff_put_pixels_clamped_c(block: &[i16], pixels: &mut [u8], line_size: isize) {
    let mut off: isize = 0;
    let mut b = 0usize;
    for _ in 0..8 {
        let o = row_off_usize(off);
        pixels[o] = av_clip_uint8(block[b] as i32);
        pixels[o + 1] = av_clip_uint8(block[b + 1] as i32);
        pixels[o + 2] = av_clip_uint8(block[b + 2] as i32);
        pixels[o + 3] = av_clip_uint8(block[b + 3] as i32);
        pixels[o + 4] = av_clip_uint8(block[b + 4] as i32);
        pixels[o + 5] = av_clip_uint8(block[b + 5] as i32);
        pixels[o + 6] = av_clip_uint8(block[b + 6] as i32);
        pixels[o + 7] = av_clip_uint8(block[b + 7] as i32);
        off += line_size;
        b += 8;
    }
}

fn put_pixels_clamped4_c(block: &[i16], pixels: &mut [u8], line_size: isize) {
    let mut off: isize = 0;
    let mut b = 0usize;
    for _ in 0..4 {
        let o = row_off_usize(off);
        pixels[o] = av_clip_uint8(block[b] as i32);
        pixels[o + 1] = av_clip_uint8(block[b + 1] as i32);
        pixels[o + 2] = av_clip_uint8(block[b + 2] as i32);
        pixels[o + 3] = av_clip_uint8(block[b + 3] as i32);
        off += line_size;
        b += 8;
    }
}

fn put_pixels_clamped2_c(block: &[i16], pixels: &mut [u8], line_size: isize) {
    let mut off: isize = 0;
    let mut b = 0usize;
    for _ in 0..2 {
        let o = row_off_usize(off);
        pixels[o] = av_clip_uint8(block[b] as i32);
        pixels[o + 1] = av_clip_uint8(block[b + 1] as i32);
        off += line_size;
        b += 8;
    }
}

fn put_signed_pixels_clamped_c(block: &[i16], pixels: &mut [u8], line_size: isize) {
    let mut b = 0usize;
    let mut off: isize = 0;
    for _ in 0..8 {
        for j in 0..8 {
            let v = block[b] as i32;
            let o = row_off_usize(off) + j;
            pixels[o] = if v < -128 { 0 } else if v > 127 { 255 } else { (v + 128) as u8 };
            b += 1;
        }
        off += line_size;
    }
}

pub fn ff_add_pixels_clamped_c(block: &[i16], pixels: &mut [u8], line_size: isize) {
    let mut off: isize = 0;
    let mut b = 0usize;
    for _ in 0..8 {
        let o = row_off_usize(off);
        pixels[o] = av_clip_uint8(pixels[o] as i32 + block[b] as i32);
        pixels[o + 1] = av_clip_uint8(pixels[o + 1] as i32 + block[b + 1] as i32);
        pixels[o + 2] = av_clip_uint8(pixels[o + 2] as i32 + block[b + 2] as i32);
        pixels[o + 3] = av_clip_uint8(pixels[o + 3] as i32 + block[b + 3] as i32);
        pixels[o + 4] = av_clip_uint8(pixels[o + 4] as i32 + block[b + 4] as i32);
        pixels[o + 5] = av_clip_uint8(pixels[o + 5] as i32 + block[b + 5] as i32);
        pixels[o + 6] = av_clip_uint8(pixels[o + 6] as i32 + block[b + 6] as i32);
        pixels[o + 7] = av_clip_uint8(pixels[o + 7] as i32 + block[b + 7] as i32);
        off += line_size;
        b += 8;
    }
}

fn add_pixels_clamped4_c(block: &[i16], pixels: &mut [u8], line_size: isize) {
    let mut off: isize = 0;
    let mut b = 0usize;
    for _ in 0..4 {
        let o = row_off_usize(off);
        pixels[o] = av_clip_uint8(pixels[o] as i32 + block[b] as i32);
        pixels[o + 1] = av_clip_uint8(pixels[o + 1] as i32 + block[b + 1] as i32);
        pixels[o + 2] = av_clip_uint8(pixels[o + 2] as i32 + block[b + 2] as i32);
        pixels[o + 3] = av_clip_uint8(pixels[o + 3] as i32 + block[b + 3] as i32);
        off += line_size;
        b += 8;
    }
}
fn add_pixels_clamped2_c(block: &[i16], pixels: &mut [u8], line_size: isize) {
    let mut off: isize = 0;
    let mut b = 0usize;
    for _ in 0..2 {
        let o = row_off_usize(off);
        pixels[o] = av_clip_uint8(pixels[o] as i32 + block[b] as i32);
        pixels[o + 1] = av_clip_uint8(pixels[o + 1] as i32 + block[b + 1] as i32);
        off += line_size;
        b += 8;
    }
}

#[inline]
fn row_off_usize(off: isize) -> usize {
    assert!(off >= 0, "negative row offset not supported by safe Rust slice");
    off as usize
}

fn ff_jref_idct4_put(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    crate::jrevdct::ff_j_rev_dct4(block);
    put_pixels_clamped4_c(block, dest, line_size);
}
fn ff_jref_idct4_add(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    crate::jrevdct::ff_j_rev_dct4(block);
    add_pixels_clamped4_c(block, dest, line_size);
}
fn ff_jref_idct2_put(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    crate::jrevdct::ff_j_rev_dct2(block);
    put_pixels_clamped2_c(block, dest, line_size);
}
fn ff_jref_idct2_add(dest: &mut [u8], line_size: isize, block: &mut [i16; 64]) {
    crate::jrevdct::ff_j_rev_dct2(block);
    add_pixels_clamped2_c(block, dest, line_size);
}
fn ff_jref_idct1_put(dest: &mut [u8], _line_size: isize, block: &mut [i16; 64]) {
    dest[0] = av_clip_uint8((block[0] as i32 + 4) >> 3);
}
fn ff_jref_idct1_add(dest: &mut [u8], _line_size: isize, block: &mut [i16; 64]) {
    dest[0] = av_clip_uint8(dest[0] as i32 + ((block[0] as i32 + 4) >> 3));
}

pub type IdctFunc = fn(&mut [i16; 64]);
pub type IdctPutFn = fn(&mut [u8], isize, &mut [i16; 64]);
pub type IdctAddFn = fn(&mut [u8], isize, &mut [i16; 64]);
pub type PutPixelsClampedFn = fn(&[i16], &mut [u8], isize);
pub type AddPixelsClampedFn = fn(&[i16], &mut [u8], isize);
pub type PutSignedPixelsClampedFn = fn(&[i16], &mut [u8], isize);

#[derive(Clone, Copy)]
pub struct IDCTDSPContext {
    pub put_pixels_clamped: PutPixelsClampedFn,
    pub put_signed_pixels_clamped: PutSignedPixelsClampedFn,
    pub add_pixels_clamped: AddPixelsClampedFn,
    pub idct: IdctFunc,
    pub idct_put: IdctPutFn,
    pub idct_add: IdctAddFn,
    pub idct_permutation: [u8; 64],
    pub perm_type: IdctPermutationType,
    pub mpeg4_studio_profile: bool,
}

impl Default for IDCTDSPContext {
    fn default() -> Self {
        let mut c = Self {
            put_pixels_clamped: ff_put_pixels_clamped_c,
            put_signed_pixels_clamped: put_signed_pixels_clamped_c,
            add_pixels_clamped: ff_add_pixels_clamped_c,
            idct: crate::jrevdct::ff_j_rev_dct,
            idct_put: crate::jrevdct::ff_jref_idct_put,
            idct_add: crate::jrevdct::ff_jref_idct_add,
            idct_permutation: [0; 64],
            perm_type: FfIdctPermNone,
            mpeg4_studio_profile: false,
        };
        ff_init_scantable_permutation(&mut c.idct_permutation, c.perm_type);
        c
    }
}

pub const FF_IDCT_AUTO: i32 = 0;
pub const FF_IDCT_INT: i32 = 1;
pub const FF_IDCT_SIMPLE: i32 = 2;
pub const FF_IDCT_SIMPLEMMX: i32 = 3;
pub const FF_IDCT_ARM: i32 = 7;
pub const FF_IDCT_ALTIVEC: i32 = 8;
pub const FF_IDCT_SIMPLEARM: i32 = 10;
pub const FF_IDCT_XVID: i32 = 14;
pub const FF_IDCT_SIMPLEARMV5TE: i32 = 16;
pub const FF_IDCT_SIMPLEARMV6: i32 = 17;
pub const FF_IDCT_FAAN: i32 = 20;
pub const FF_IDCT_SIMPLENEON: i32 = 22;
pub const FF_IDCT_SIMPLEALPHA: i32 = 23;
pub const FF_IDCT_SIMPLEAUTO: i32 = 128;

pub fn ff_idctdsp_init(c: &mut IDCTDSPContext, avctx: &AVCodecContext) {
    let _high_bit_depth = avctx.option_int("bits_per_raw_sample") > 8;
    let lowres = avctx.option_int("lowres") as i32;
    let bits_per_raw_sample = avctx.option_int("bits_per_raw_sample") as i32;
    let idct_algo = avctx.option_int("idct") as i32;

    if lowres == 1 {
        c.idct_put = ff_jref_idct4_put;
        c.idct_add = ff_jref_idct4_add;
        c.idct = crate::jrevdct::ff_j_rev_dct4;
        c.perm_type = FfIdctPermNone;
    } else if lowres == 2 {
        c.idct_put = ff_jref_idct2_put;
        c.idct_add = ff_jref_idct2_add;
        c.idct = crate::jrevdct::ff_j_rev_dct2;
        c.perm_type = FfIdctPermNone;
    } else if lowres == 3 {
        c.idct_put = ff_jref_idct1_put;
        c.idct_add = ff_jref_idct1_add;
        c.idct = crate::jrevdct::ff_j_rev_dct1;
        c.perm_type = FfIdctPermNone;
    } else if bits_per_raw_sample == 10 || bits_per_raw_sample == 9 {
        if c.mpeg4_studio_profile {
            c.idct_put = crate::simple_idct::ff_simple_idct_put_int32_10bit;
            c.idct_add = crate::simple_idct::ff_simple_idct_add_int32_10bit; // C sets NULL; we provide safe fn
            c.idct = crate::simple_idct::ff_simple_idct_int32_10bit; // C sets NULL
        } else {
            c.idct_put = crate::simple_idct::ff_simple_idct_put_int16_10bit;
            c.idct_add = crate::simple_idct::ff_simple_idct_add_int16_10bit;
            c.idct = crate::simple_idct::ff_simple_idct_int16_10bit;
        }
        c.perm_type = FfIdctPermNone;
    } else if bits_per_raw_sample == 12 {
        c.idct_put = crate::simple_idct::ff_simple_idct_put_int16_12bit;
        c.idct_add = crate::simple_idct::ff_simple_idct_add_int16_12bit;
        c.idct = crate::simple_idct::ff_simple_idct_int16_12bit;
        c.perm_type = FfIdctPermNone;
    } else {
        if idct_algo == FF_IDCT_INT {
            c.idct_put = crate::jrevdct::ff_jref_idct_put;
            c.idct_add = crate::jrevdct::ff_jref_idct_add;
            c.idct = crate::jrevdct::ff_j_rev_dct;
            c.perm_type = FfIdctPermLibmpeg2;
        } else if idct_algo == FF_IDCT_FAAN {
            // ff_faanidct not ported in this module; fall back to simple C reference.
            c.idct_put = crate::simple_idct::ff_simple_idct_put_int16_8bit;
            c.idct_add = crate::simple_idct::ff_simple_idct_add_int16_8bit;
            c.idct = crate::simple_idct::ff_simple_idct_int16_8bit;
            c.perm_type = FfIdctPermNone;
        } else {
            // accurate/default
            c.idct_put = crate::simple_idct::ff_simple_idct_put_int16_8bit;
            c.idct_add = crate::simple_idct::ff_simple_idct_add_int16_8bit;
            c.idct = crate::simple_idct::ff_simple_idct_int16_8bit;
            c.perm_type = FfIdctPermNone;
        }
    }

    c.put_pixels_clamped = ff_put_pixels_clamped_c;
    c.put_signed_pixels_clamped = put_signed_pixels_clamped_c;
    c.add_pixels_clamped = ff_add_pixels_clamped_c;

    ff_init_scantable_permutation(&mut c.idct_permutation, c.perm_type);
}
