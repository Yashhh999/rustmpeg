//! `libavcodec/cfhdencdsp.c` / `cfhdencdsp.h` - literal port.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss)]

#[inline(always)]
fn av_clip_int16(x: i32) -> i16 {
    if x as i16 as i32 != x { ((x >> 31) ^ 0x7FFF) as i16 } else { x as i16 }
}

fn filter(input: &[i16], in_stride: isize, low: &mut [i16], low_stride: isize, high: &mut [i16], high_stride: isize, len: i32) {
    let len = len as usize;
    let idx = |base: isize, i: isize, stride: isize| -> usize {
        let o = base + i * stride;
        assert!(o >= 0);
        o as usize
    };
    let in0 = |i: isize| input[idx(0, i, in_stride)] as i32;
    let lidx = |i: usize| -> usize { idx(0, (i as isize) >> 1, low_stride) };
    let hidx = |i: usize| -> usize { idx(0, (i as isize) >> 1, high_stride) };

    low[lidx(0)] = av_clip_int16(in0(0) + in0(1));
    high[hidx(0)] = av_clip_int16((5 * in0(0) - 11 * in0(1) + 4 * in0(2) + 4 * in0(3) - 1 * in0(4) - 1 * in0(5) + 4) >> 3);

    let mut i = 2usize;
    while i + 2 < len {
        let ii = i as isize;
        low[lidx(i)] = av_clip_int16(in0(ii) + in0(ii + 1));
        high[hidx(i)] = av_clip_int16((((-in0(ii - 2) - in0(ii - 1) + in0(ii + 2) + in0(ii + 3) + 4) >> 3) + in0(ii) - in0(ii + 1)) as i32);
        i += 2;
    }

    let last = len - 2;
    let ll = last as isize;
    low[lidx(last)] = av_clip_int16(in0(ll) + in0(ll + 1));
    high[hidx(last)] = av_clip_int16((11 * in0(ll) - 5 * in0(ll + 1) - 4 * in0(ll - 1) - 4 * in0(ll - 2) + 1 * in0(ll - 3) + 1 * in0(ll - 4) + 4) >> 3);
}

pub fn horiz_filter(input: &[i16], low: &mut [i16], high: &mut [i16], in_stride: isize, low_stride: isize, high_stride: isize, width: i32, height: i32) {
    for i in 0..height as isize {
        let in_off = (i * in_stride) as usize;
        let low_off = (i * low_stride) as usize;
        let high_off = (i * high_stride) as usize;
        let w = width as usize;
        // slice windows
        // need width elements for input, width/2 for low/high
        let input_row = &input[in_off..in_off + w];
        let (low_lo, low_hi) = low.split_at_mut(low_off);
        let low_row = &mut low_hi[..(w / 2)];
        let (high_lo, high_hi) = high.split_at_mut(high_off);
        let high_row = &mut high_hi[..(w / 2)];
        filter(input_row, 1, low_row, 1, high_row, 1, width);
        let _ = (low_lo, high_lo);
    }
}

pub fn vert_filter(input: &[i16], low: &mut [i16], high: &mut [i16], in_stride: isize, low_stride: isize, high_stride: isize, width: i32, height: i32) {
    for i in 0..width as isize {
        let iusize = i as usize;
        // build column-wise via direct indexing: filter reads/writes with strides
        // We'll do a manual column filter.
        let in0 = |r: isize| input[(i + r * in_stride) as usize] as i32;
        let lset = |r: isize, v: i16, low: &mut [i16]| { low[(i + r * low_stride) as usize] = v; };
        let hset = |r: isize, v: i16, high: &mut [i16]| { high[(i + r * high_stride) as usize] = v; };
        let len = height as isize;
        lset(0, av_clip_int16(in0(0) + in0(1)), low);
        hset(0, av_clip_int16((5 * in0(0) - 11 * in0(1) + 4 * in0(2) + 4 * in0(3) - 1 * in0(4) - 1 * in0(5) + 4) >> 3), high);
        let mut r = 2isize;
        while r < len - 2 {
            lset(r >> 1, av_clip_int16(in0(r) + in0(r + 1)), low);
            hset(r >> 1, av_clip_int16(((-in0(r - 2) - in0(r - 1) + in0(r + 2) + in0(r + 3) + 4) >> 3) + in0(r) - in0(r + 1)), high);
            r += 2;
        }
        let last = len - 2;
        lset(last >> 1, av_clip_int16(in0(last) + in0(last + 1)), low);
        hset(last >> 1, av_clip_int16((11 * in0(last) - 5 * in0(last + 1) - 4 * in0(last - 1) - 4 * in0(last - 2) + 1 * in0(last - 3) + 1 * in0(last - 4) + 4) >> 3), high);
        let _ = iusize;
    }
}

#[derive(Clone, Copy)]
pub struct CFHDEncDSPContext {
    pub horiz_filter: fn(&[i16], &mut [i16], &mut [i16], isize, isize, isize, i32, i32),
    pub vert_filter: fn(&[i16], &mut [i16], &mut [i16], isize, isize, isize, i32, i32),
}

impl Default for CFHDEncDSPContext {
    fn default() -> Self { Self { horiz_filter, vert_filter } }
}

pub fn ff_cfhdencdsp_init(c: &mut CFHDEncDSPContext) {
    c.horiz_filter = horiz_filter;
    c.vert_filter = vert_filter;
    // x86 SIMD init not ported
}
