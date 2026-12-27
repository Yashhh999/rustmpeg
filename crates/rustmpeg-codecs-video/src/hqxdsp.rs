//! HQX DSP routines - literal port of `libavcodec/hqxdsp.c` +
//! `libavcodec/hqxdsp.h` (FFmpeg release/9.1).
//!
//! The single kernel is the Canopus HQX 12-bit inverse DCT
//! ([`hqx_idct_put`]), installed into [`HqxDspContext`] by
//! [`ff_hqxdsp_init`].  The only upstream consumer is the HQX decoder
//! (`libavcodec/hqx.c`, `put_blocks()`), which calls it once per 8x8 block
//! per field with the luma / chroma quantiser tables from `hqx.c`.
//!
//! # Mapping onto the local model
//!
//! C passes a raw `uint16_t *dst`, a `ptrdiff_t stride` **in bytes**, a
//! mutable `int16_t block[64]` and a `const uint8_t quant[64]`.  The Rust
//! kernel takes `dst: &mut [u16]` (block at row 0, column 0),
//! `stride: isize` in bytes, `block: &mut [i16; 64]` and
//! `quant: &[u8; 64]`.  Row `r`, column `c` is `dst[r * (stride >> 1) + c]`,
//! exactly the C `dst += stride >> 1` (arithmetic shift, so odd byte strides
//! truncate).
//!
//! All arithmetic is 32-bit two's-complement.  The column pass multiplies in
//! **unsigned** 32-bit (the C constants carry a `U` suffix: `s3 * 19266U`)
//! and shifts arithmetically only after the cast back to `int`; the row pass
//! multiplies in **signed** 32-bit.  Both are reproduced with explicit
//! `wrapping_*` / `as u32` steps so the port is bit-exact for every `i16`
//! input.  The C code relies on wrap-around for signed overflow (UB in C,
//! but every supported compiler wraps); the oracle harness is compiled with
//! `-fwrapv`.
//!
//! # Traps
//!
//! * The column pass uses **unsigned** products (`s3 * 19266U + s5 * 12873U`)
//!   that wrap mod 2^32 *before* the `(int)` cast and the arithmetic
//!   `>> 15`.  A naive signed `i32` multiply/shift is NOT equivalent: the
//!   unsigned wrap changes the bits that survive into the shift.
//! * The row pass uses **signed** products, and `t6 * 11585` / `t7 * 11585`
//!   can overflow `i32` (|t6| reaches ~2.4e5, product ~2.8e9 > i32::MAX).
//!   `wrapping_mul` is required; plain `*` would panic in debug builds.
//! * `>> 15` in the column pass vs `>> 14` in the row pass, and the row pass
//!   alone rounds with `+ 4` before the final `>> 3`.  The column pass has
//!   no final rounding.
//! * Every store back into `block` is a plain C `int16_t` assignment, i.e.
//!   **truncation** (mod 2^16), never saturation.  The column pass truncates
//!   the 32-bit butterfly results; the row pass truncates `(x + 4) >> 3`.
//! * The output expansion is `av_clip_uintp2(block[j] + 0x800, 12)` followed
//!   by `(v << 4) | (v >> 8)`: a 12-bit value is replicated into the low 4
//!   bits of the 16-bit sample (v >> 8 is the top nibble of v).  The `+ 0x800`
//!   is the 12-bit centre (2048), added *before* clipping.
//! * `stride` is in **bytes**, not samples: the row step is `stride >> 1`
//!   `u16`s.  `stride == 0` or `1` gives step 0, so all 8 rows overwrite the
//!   same 8 samples (last row wins) - well-defined in both C and Rust.
//! * The transform is **in place**: `idct_col` rewrites each column, then
//!   `idct_row` rewrites each row of the same buffer.  The caller's block is
//!   destroyed.
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_hqxdsp_init_x86` (SSE2) override is not
//!   ported; SIMD kernels belong to `rustmpeg-simd`.  [`ff_hqxdsp_init`]
//!   installs the scalar C reference, which is the bit-exact oracle.
//! * C supports negative strides when the caller points at the last row of a
//!   larger buffer.  A safe Rust slice cannot address memory before its
//!   start, so only non-negative strides are supported; a negative stride
//!   panics with a clear message.
//! * C does not bounds-check the pixel buffer.  Rust panics if `dst` is
//!   shorter than `7 * (stride >> 1) + 8` `u16`s (the block always touches
//!   exactly that many samples).
//! * `HqxDspContext` is plain data with a single slot.  C zeroes the struct
//!   and requires `ff_hqxdsp_init` before use (a NULL `idct_put` would
//!   crash); Rust cannot soundly represent a null `fn`, so [`Default`]
//!   pre-installs the scalar kernel and [`ff_hqxdsp_init`] is idempotent.
//! * `crates/rustmpeg-codecs-video/src/hqx.rs` (the HQX decoder) currently
//!   carries its own private inline copy of this IDCT; this module is the
//!   standalone literal port and the oracle target.  The two are bit-identical
//!   by construction (same expressions) and the oracle tests pin both.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names
)]

/// `HQXDSPContext.idct_put`: `void (*)(uint16_t *dst, ptrdiff_t stride,
/// int16_t *block, const uint8_t *quant)`.
///
/// `dst` is the top-left sample of the 8x8 block, `stride` is in **bytes**
/// (C `ptrdiff_t`), `block` is the 64-coefficient input (destroyed),
/// `quant` is the 64-byte quantiser table.
pub type HqxIdctPutFunc = fn(&mut [u16], isize, &mut [i16; 64], &[u8; 64]);

/// `HQXDSPContext` from `hqxdsp.h`.
pub struct HqxDspContext {
    /// `idct_put` function pointer.
    pub idct_put: HqxIdctPutFunc,
}

impl Default for HqxDspContext {
    fn default() -> Self {
        Self {
            idct_put: hqx_idct_put,
        }
    }
}

/// `ff_hqxdsp_init` (the x86 SIMD dispatch is a separate entry in PROGRESS
/// and is not built here).  Idempotent: installs the scalar C reference.
pub fn ff_hqxdsp_init(c: &mut HqxDspContext) {
    c.idct_put = hqx_idct_put;
}

/// `av_clip_uintp2_c` (`libavutil/common.h`, release/9.1), verbatim:
/// `if (a & ~((1U<<p) - 1)) return (~a) >> 31 & ((1U<<p) - 1); else return a;`
#[inline]
fn clip_uintp2(a: i32, p: u32) -> u32 {
    let mask = (1u32 << p) - 1;
    if (a as u32) & !mask != 0 {
        ((!a) >> 31) as u32 & mask
    } else {
        a as u32
    }
}

/// `idct_col` for column `i`: reads/writes `blk[k * 8 + i]`,
/// `quant[k * 8 + i]` for `k` in 0..8.
#[inline]
fn idct_col(blk: &mut [i16; 64], quant: &[u8; 64], i: usize) {
    let s0 = i32::from(blk[i]).wrapping_mul(i32::from(quant[i]));
    let s1 = i32::from(blk[8 + i]).wrapping_mul(i32::from(quant[8 + i]));
    let s2 = i32::from(blk[16 + i]).wrapping_mul(i32::from(quant[16 + i]));
    let s3 = i32::from(blk[24 + i]).wrapping_mul(i32::from(quant[24 + i]));
    let s4 = i32::from(blk[32 + i]).wrapping_mul(i32::from(quant[32 + i]));
    let s5 = i32::from(blk[40 + i]).wrapping_mul(i32::from(quant[40 + i]));
    let s6 = i32::from(blk[48 + i]).wrapping_mul(i32::from(quant[48 + i]));
    let s7 = i32::from(blk[56 + i]).wrapping_mul(i32::from(quant[56 + i]));

    // Unsigned 32-bit products (C `U` suffixes), wrapping add/sub, cast to
    // int, then arithmetic shift.
    let t0 = ((s3.wrapping_mul(19266) as u32).wrapping_add(s5.wrapping_mul(12873) as u32) as i32)
        >> 15;
    let t1 = ((s5.wrapping_mul(19266) as u32).wrapping_sub(s3.wrapping_mul(12873) as u32) as i32)
        >> 15;
    let t2 = (((s7.wrapping_mul(4520) as u32).wrapping_add(s1.wrapping_mul(22725) as u32) as i32)
        >> 15)
        .wrapping_sub(t0);
    let t3 = (((s1.wrapping_mul(4520) as u32).wrapping_sub(s7.wrapping_mul(22725) as u32) as i32)
        >> 15)
        .wrapping_sub(t1);
    let t4 = t0.wrapping_mul(2).wrapping_add(t2);
    let t5 = t1.wrapping_mul(2).wrapping_add(t3);
    let t6 = t2.wrapping_sub(t3);
    let t7 = t3.wrapping_mul(2).wrapping_add(t6);
    let t8 = (t6.wrapping_mul(11585) as u32 >> 14) as i32;
    let t9 = (t7.wrapping_mul(11585) as u32 >> 14) as i32;
    let ta = (((s2.wrapping_mul(8867) as u32).wrapping_sub(s6.wrapping_mul(21407) as u32)) as i32)
        >> 14;
    let tb = (((s6.wrapping_mul(8867) as u32).wrapping_add(s2.wrapping_mul(21407) as u32)) as i32)
        >> 14;
    let tc = (s0 >> 1).wrapping_sub(s4 >> 1);
    let td = (s4 >> 1).wrapping_mul(2).wrapping_add(tc);
    let te = tc.wrapping_sub(ta >> 1);
    let tf = td.wrapping_sub(tb >> 1);
    let t10 = tf.wrapping_sub(t5);
    let t11 = te.wrapping_sub(t8);
    let t12 = te.wrapping_add((ta >> 1).wrapping_mul(2)).wrapping_sub(t9);
    let t13 = tf.wrapping_add((tb >> 1).wrapping_mul(2)).wrapping_sub(t4);

    blk[i] = t13.wrapping_add(t4.wrapping_mul(2)) as i16;
    blk[8 + i] = t12.wrapping_add(t9.wrapping_mul(2)) as i16;
    blk[16 + i] = t11.wrapping_add(t8.wrapping_mul(2)) as i16;
    blk[24 + i] = t10.wrapping_add(t5.wrapping_mul(2)) as i16;
    blk[32 + i] = t10 as i16;
    blk[40 + i] = t11 as i16;
    blk[48 + i] = t12 as i16;
    blk[56 + i] = t13 as i16;
}

/// `idct_row` for row `i`: reads/writes `blk[i * 8 + k]` for `k` in 0..8.
#[inline]
fn idct_row(blk: &mut [i16; 64], i: usize) {
    let r = |k: usize| i32::from(blk[i * 8 + k]);
    // Signed 32-bit products; t6/t7 * 11585 can overflow i32 (wrapping).
    let t0 = r(3).wrapping_mul(19266).wrapping_add(r(5).wrapping_mul(12873)) >> 14;
    let t1 = r(5).wrapping_mul(19266).wrapping_sub(r(3).wrapping_mul(12873)) >> 14;
    let t2 = (r(7).wrapping_mul(4520).wrapping_add(r(1).wrapping_mul(22725)) >> 14).wrapping_sub(t0);
    let t3 = (r(1).wrapping_mul(4520).wrapping_sub(r(7).wrapping_mul(22725)) >> 14).wrapping_sub(t1);
    let t4 = t0.wrapping_mul(2).wrapping_add(t2);
    let t5 = t1.wrapping_mul(2).wrapping_add(t3);
    let t6 = t2.wrapping_sub(t3);
    let t7 = t3.wrapping_mul(2).wrapping_add(t6);
    let t8 = t6.wrapping_mul(11585) >> 14;
    let t9 = t7.wrapping_mul(11585) >> 14;
    let ta = (r(2).wrapping_mul(8867).wrapping_sub(r(6).wrapping_mul(21407))) >> 14;
    let tb = (r(6).wrapping_mul(8867).wrapping_add(r(2).wrapping_mul(21407))) >> 14;
    let tc = r(0).wrapping_sub(r(4));
    let td = r(4).wrapping_mul(2).wrapping_add(tc);
    let te = tc.wrapping_sub(ta);
    let tf = td.wrapping_sub(tb);
    let t10 = tf.wrapping_sub(t5);
    let t11 = te.wrapping_sub(t8);
    let t12 = te.wrapping_add(ta.wrapping_mul(2)).wrapping_sub(t9);
    let t13 = tf.wrapping_add(tb.wrapping_mul(2)).wrapping_sub(t4);

    blk[i * 8] = (t13.wrapping_add(t4.wrapping_mul(2)).wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 1] = (t12.wrapping_add(t9.wrapping_mul(2)).wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 2] = (t11.wrapping_add(t8.wrapping_mul(2)).wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 3] = (t10.wrapping_add(t5.wrapping_mul(2)).wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 4] = (t10.wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 5] = (t11.wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 6] = (t12.wrapping_add(4) >> 3) as i16;
    blk[i * 8 + 7] = (t13.wrapping_add(4) >> 3) as i16;
}

/// `hqx_idct_put` - inverse-transforms an 8x8 block of 12-bit samples and
/// writes it to `dst` (row 0 at `dst[0]`, row step `stride >> 1` `u16`s).
///
/// Panics on a negative `stride` (see module docs) or if `dst` is too short.
pub fn hqx_idct_put(dst: &mut [u16], stride: isize, block: &mut [i16; 64], quant: &[u8; 64]) {
    if stride < 0 {
        panic!(
            "hqx_idct_put: negative stride {stride} is not supported (C pointer arithmetic cannot be expressed with a Rust slice)"
        );
    }
    let step = stride >> 1;

    for i in 0..8 {
        idct_col(block, quant, i);
    }
    for i in 0..8 {
        idct_row(block, i);
    }

    for i in 0..8 {
        let row = i as isize * step;
        for j in 0..8 {
            let v = clip_uintp2(
                i32::from(block[j + i * 8]).wrapping_add(0x800),
                12,
            );
            let out = ((v << 4) | (v >> 8)) as u16;
            dst[(row + j as isize) as usize] = out;
        }
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Luma quantiser table, verbatim from `libavcodec/hqx.c`.
    const QUANT_LUMA: [u8; 64] = [
        16, 16, 16, 19, 19, 19, 42, 44, 16, 16, 19, 19, 19, 38, 43, 45, 16, 19, 19, 19, 40, 41, 45,
        48, 19, 19, 19, 40, 41, 42, 46, 49, 19, 19, 40, 41, 42, 43, 48, 101, 19, 38, 41, 42, 43, 44,
        98, 104, 42, 43, 45, 46, 48, 98, 109, 116, 44, 45, 48, 49, 101, 104, 116, 123,
    ];

    /// `av_clip_uintp2` matches the upstream C body on the edge cases.
    #[test]
    fn clip_uintp2_edges() {
        assert_eq!(clip_uintp2(0, 12), 0);
        assert_eq!(clip_uintp2(4095, 12), 4095);
        assert_eq!(clip_uintp2(4096, 12), 4095);
        assert_eq!(clip_uintp2(i32::MAX, 12), 4095);
        assert_eq!(clip_uintp2(-1, 12), 0);
        assert_eq!(clip_uintp2(i32::MIN, 12), 0);
        assert_eq!(clip_uintp2(0x800, 12), 0x800);
    }

    /// All-zero block: every sample is `av_clip_uintp2(0x800, 12) = 0x800`
    /// expanded to `(0x800 << 4) | (0x800 >> 8) = 0x8008`.
    #[test]
    fn zero_block_is_flat_0x8008() {
        let mut block = [0i16; 64];
        let mut dst = [0u16; 64];
        hqx_idct_put(&mut dst, 16, &mut block, &QUANT_LUMA);
        assert_eq!(dst, [0x8008u16; 64]);
    }

    /// Known-answer vector from the C oracle (verbatim `hqxdsp.c` compiled
    /// with `gcc -O2 -fwrapv`): random block (LCG seed 0x9ABCDEF0), luma
    /// quantiser, stride 16.  The 8x8 output block is pinned value by value.
    #[test]
    fn known_answer_random_luma() {
        // fill_i16(block, 64, 0x9ABCDEF0) from the harness.
        let mut block = [0i16; 64];
        let mut s = 0x9ABCDEF0u32;
        for v in block.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = (s & 0xFFFF) as u16 as i16;
        }
        let mut dst = [0u16; 64];
        hqx_idct_put(&mut dst, 16, &mut block, &QUANT_LUMA);
        const WANT: [u16; 64] = [
            0x0000, 0x0000, 0x0920, 0xffff, 0xaaba, 0xffff, 0xffff, 0x0000, 0x1ad1, 0xf44f, 0x32b3,
            0x0000, 0x0000, 0x42f4, 0x0000, 0xffff, 0xffff, 0xffff, 0xb7cb, 0x0000, 0x28a2, 0xad2a,
            0x0000, 0xffff, 0x6af6, 0x0000, 0x0000, 0x1e31, 0x0000, 0x0000, 0xe77e, 0xffff, 0x2372,
            0xecde, 0x0000, 0xa30a, 0xffff, 0x0000, 0x0c30, 0x0000, 0xde2d, 0x0920, 0x0000, 0x0000,
            0x0000, 0xffff, 0xf9df, 0xffff, 0xffff, 0x0000, 0x4b24, 0xffff, 0x0000, 0xffff, 0xffff,
            0xffff, 0xff8f, 0x0000, 0xffff, 0x8368, 0x0000, 0xffff, 0xffff, 0xffff,
        ];
        assert_eq!(dst, WANT);
    }

    /// `stride == 0` gives a zero row step: all 8 rows overwrite the same 8
    /// samples, so the last (8th) row wins and `dst[8..]` is untouched.
    #[test]
    fn stride_zero_last_row_wins() {
        let mut block = [0i16; 64];
        block[0] = 1000;
        let mut dst = [0xA5A5u16; 64];
        hqx_idct_put(&mut dst, 0, &mut block, &QUANT_LUMA);
        // The 8th row of a stride-16 transform of the same block:
        let mut want = [0u16; 64];
        let mut b2 = [0i16; 64];
        b2[0] = 1000;
        hqx_idct_put(&mut want, 16, &mut b2, &QUANT_LUMA);
        assert_eq!(&dst[..8], &want[7 * 8..8 * 8]);
        assert_eq!(&dst[8..], &[0xA5A5u16; 56]);
    }

    /// Odd byte strides truncate the row step (`17 >> 1 == 8`), exactly like
    /// C.  A stride-17 write touches the same samples as stride 16.  The
    /// transform is in place, so each call needs its own copy of the block.
    #[test]
    fn odd_stride_truncates() {
        let mut block_a = [3i16; 64];
        let mut block_b = [3i16; 64];
        let mut a = [0u16; 64];
        let mut b = [0u16; 64];
        hqx_idct_put(&mut a, 16, &mut block_a, &QUANT_LUMA);
        hqx_idct_put(&mut b, 17, &mut block_b, &QUANT_LUMA);
        assert_eq!(a, b);
    }

    /// Negative strides are rejected (C pointer arithmetic is not expressible
    /// with a Rust slice).
    #[test]
    #[should_panic(expected = "negative stride")]
    fn negative_stride_panics() {
        let mut block = [0i16; 64];
        let mut dst = [0u16; 64];
        hqx_idct_put(&mut dst, -16, &mut block, &QUANT_LUMA);
    }

    /// Short destination buffer panics (C would write out of bounds).
    #[test]
    #[should_panic]
    fn short_dst_panics() {
        let mut block = [0i16; 64];
        let mut dst = [0u16; 8];
        hqx_idct_put(&mut dst, 16, &mut block, &QUANT_LUMA);
    }

    /// `ff_hqxdsp_init` installs a working kernel; `Default` already does.
    #[test]
    fn context_init() {
        let mut ctx = HqxDspContext {
            idct_put: |_, _, _, _| {},
        };
        ff_hqxdsp_init(&mut ctx);
        let mut block = [0i16; 64];
        let mut dst = [0u16; 64];
        (ctx.idct_put)(&mut dst, 16, &mut block, &QUANT_LUMA);
        assert_eq!(dst, [0x8008u16; 64]);

        let ctx2 = HqxDspContext::default();
        let mut block = [0i16; 64];
        let mut dst = [0u16; 64];
        (ctx2.idct_put)(&mut dst, 16, &mut block, &QUANT_LUMA);
        assert_eq!(dst, [0x8008u16; 64]);
    }
}
