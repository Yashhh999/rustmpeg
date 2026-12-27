//! H.264 chroma motion compensation (bilinear chroma MC) - literal port of
//! `libavcodec/h264chroma_template.c` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! The C file is a preprocessor template: `libavcodec/h264chroma.c`
//! `#include`s it twice, first with `BIT_DEPTH 8` / `MC2_STATIC` empty, then
//! with `BIT_DEPTH 16` / `MC2_STATIC static`. Each inclusion expands the
//! `H264_CHROMA_MC(OPNAME, OP)` macro for `put_` (`op_put`) and `avg_`
//! (`op_avg`) at widths 2, 4 and 8 - 12 functions, ported here under their
//! exact C symbol names (the `ff_` prefix on the `mc2` symbols comes from
//! the template spelling `FUNCC(ff_ ## OPNAME ## h264_chroma_mc2)`, *not*
//! from `MC2_STATIC`, which only controls linkage):
//!
//! | width | 8-bit put | 8-bit avg | 16-bit put | 16-bit avg |
//! |---|---|---|---|---|
//! | 2 | [`ff_put_h264_chroma_mc2_8_c`] | [`ff_avg_h264_chroma_mc2_8_c`] | [`ff_put_h264_chroma_mc2_16_c`] | [`ff_avg_h264_chroma_mc2_16_c`] |
//! | 4 | [`put_h264_chroma_mc4_8_c`] | [`avg_h264_chroma_mc4_8_c`] | [`put_h264_chroma_mc4_16_c`] | [`avg_h264_chroma_mc4_16_c`] |
//! | 8 | [`put_h264_chroma_mc8_8_c`] | [`avg_h264_chroma_mc8_8_c`] | [`put_h264_chroma_mc8_16_c`] | [`avg_h264_chroma_mc8_16_c`] |
//!
//! These are the C fallbacks installed by `ff_h264chroma_init` into
//! `H264ChromaContext.put/avg_h264_chroma_pixels_tab[0..=2]` (the `x86` /
//! `aarch64` / ... SIMD overrides live in `rustmpeg-simd` and are bit-exact
//! with the C reference for every valid input, so this scalar port is the
//! oracle). `ff_h264chroma_init` itself is `libavcodec/h264chroma.c`, not
//! this template, and is ported in `rustmpeg-codec-core::h264chroma`.
//!
//! # The C template model
//!
//! ```c
//! #if BIT_DEPTH > 8
//! #   define pixel uint16_t
//! #else
//! #   define pixel uint8_t
//! #endif
//! #define FUNCC(a)  a ## _ ## BIT_DEPTH ## _c
//!
//! #define op_avg(a, b) a = (((a)+(((b) + 32)>>6)+1)>>1)
//! #define op_put(a, b) a = (((b) + 32)>>6)
//! ```
//!
//! Each function computes the four bilinear weights
//! `A=(8-x)*(8-y)`, `B=x*(8-y)`, `C=(8-x)*y`, `D=x*y` (which always sum to
//! 64) and then dispatches on the fractional position:
//!
//! * `D != 0` (both x and y fractional): full 2-D bilinear, reading the
//!   2x2 neighbourhood `src[j]`, `src[j+1]`, `src[stride+j]`,
//!   `src[stride+j+1]` per output pixel.
//! * `B + C != 0` (exactly one axis fractional): `E = B + C` and
//!   `step = C ? stride : 1` - a 1-D interpolation along the fractional
//!   axis (`stride` when vertical, `1` when horizontal).
//! * otherwise (`x == y == 0`): `A == 64`, a plain copy through the
//!   `op_put` / `op_avg` rounding.
//!
//! # Mapping onto Rust
//!
//! The crate is `#![forbid(unsafe_code)]`, so the C pointer soup is expressed
//! with slices while keeping the C semantics exactly:
//!
//! * The C signature `(uint8_t *dst, const uint8_t *src, ptrdiff_t stride,
//!   int h, int x, int y)` is kept verbatim for **both** instantiations:
//!   `dst: &mut [u8]`, `src: &[u8]`, `stride: isize` (bytes), `h/x/y: i32`.
//!   The 16-bit C path casts the `uint8_t *` to `uint16_t *`; the port
//!   instead reads/writes **native-endian u16** pixels inside the byte
//!   buffer ([`ChromaPixel::rd`] / [`ChromaPixel::wr`]), which is the same
//!   memory access without `unsafe` (little-endian on every supported
//!   target; see the native-endian note below).
//! * `stride >>= sizeof(pixel)-1` is reproduced literally: shift 0 for the
//!   8-bit path, shift 1 for the 16-bit path (byte stride -> pixel stride,
//!   truncating odd byte strides exactly like the C arithmetic shift).
//! * The C hand-unrolled inner statements (`OP(dst[0], ...); OP(dst[1], ...)`
//!   ...) become a `for j in 0..W` loop over the identical index range; the
//!   reads/writes happen in the identical order, so the results are
//!   bit-identical.
//! * `av_assert2(x<8 && y<8 && x>=0 && y>=0)` is a no-op in default FFmpeg
//!   builds (`ASSERT_LEVEL < 2`); the port uses [`debug_assert!`].
//!
//! All arithmetic is the C `int` (i32) arithmetic. For valid pixel inputs
//! (`0 <= src <= 255` or `65535`) the largest intermediate is
//! `64 * 65535 = 4194240` (8-bit: `64 * 255 = 16320`), far inside i32, so
//! **no overflow and no clipping is possible**: `op_put`'s
//! `(v + 32) >> 6` is always in `0..=pixel_max` and `op_avg`'s
//! `(a + ((v + 32) >> 6) + 1) >> 1` likewise. The C stores therefore never
//! truncate, and the Rust `as u8` / `as u16` conversions are exact (they
//! reproduce the C int -> pixel assignment conversion bit-for-bit).
//!
//! # Documented limits
//!
//! * `x` / `y` outside `0..=7` is undefined in C (the `av_assert2` is
//!   compiled out); the port only checks it in debug builds. In release,
//!   out-of-range weights can overflow the i32 intermediate (Rust panics in
//!   debug, wraps in release; C has signed-overflow UB). Callers must pass
//!   `0 <= x, y <= 7`.
//! * `h <= 0` is a no-op (the C loop does not execute); the port returns
//!   before touching `dst`. `h` is `int` in C; huge values are UB there and
//!   panic on slice bounds here.
//! * `stride` must be non-negative and the buffers must be large enough for
//!   `h` rows of pixel stride `stride >> (pixel_size - 1)` plus the
//!   `W + 1`-pixel read-ahead: the C reads/writes out of bounds otherwise,
//!   the Rust slices panic instead. Negative strides (legal `ptrdiff_t` but
//!   never used by FFmpeg's H.264 decoder) cannot be expressed with slices.
//! * `dst` and `src` must be disjoint buffers. The C would produce
//!   sequential read/write results if they aliased; the Rust borrow checker
//!   forbids overlapping `&mut`/`&` slices at the call site.
//! * The 16-bit path is **native-endian** (matching the C `uint16_t` store
//!   on the same machine). On a big-endian target the byte layout of the
//!   C and this port would both be big-endian, so they would still agree;
//!   the oracle fixtures are little-endian (x86).
//! * Architecture SIMD overrides (`x86` / `arm` / ...) are not ported; the
//!   C reference kernels are bit-exact with them for all valid inputs.
//!
//! # Traps
//!
//! * **The `ff_` prefix is on `mc2` for BOTH bit depths.** The template
//!   spells `FUNCC(ff_ ## OPNAME ## h264_chroma_mc2)`; `MC2_STATIC` only
//!   controls linkage (external for `BIT_DEPTH 8`, `static` for
//!   `BIT_DEPTH 16`). `h264chroma.c`'s `SET_CHROMA` therefore references
//!   `ff_put_h264_chroma_mc2_16_c` too. The `mc4` / `mc8` symbols have no
//!   `ff_` prefix and are `static` in both instantiations.
//! * **`stride >>= sizeof(pixel)-1` truncates odd byte strides.** A 16-bit
//!   byte stride of 17 becomes a pixel stride of 8 (not 8.5, not 9). The
//!   port shifts the `isize` exactly like the C `ptrdiff_t` arithmetic
//!   shift.
//! * **`op_avg` reads the destination.** `a` is the *current* `dst[j]`
//!   value, read fresh per pixel; the rounding is
//!   `(a + ((v + 32) >> 6) + 1) >> 1` (round-half-up average of the old
//!   destination and the interpolated source), not a clip.
//! * **`op_put` / `op_avg` do NOT clip.** The C relies on the value fitting
//!   the pixel type (proven above); there is no `av_clip_pixel` call.
//! * **The `B + C` branch's `step` is a pixel stride, not bytes.** `step =
//!   C ? stride : 1` uses the *already shifted* stride; for the 16-bit path
//!   that is the pixel stride.
//! * **`x == y == 0` is not a special case in the C** - it falls into the
//!   `else` branch with `A == 64`, and `op_put` computes `(64*s + 32) >> 6
//!   == s` (copy) while `op_avg` computes `(a + s + 1) >> 1`.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_arguments
)]

/// Pixel access for the two template instantiations.
///
/// The C signature is `(uint8_t *dst, const uint8_t *src, ...)` for both
/// bit depths; the 16-bit one casts the pointers to `uint16_t *`. This port
/// keeps the byte-buffer signature and reads/writes native-endian u16
/// pixels for the 16-bit path (no `unsafe`, no reinterpret cast).
trait ChromaPixel {
    /// `sizeof(pixel) - 1`: the C `stride >>= sizeof(pixel)-1` shift count
    /// (0 for the 8-bit path, 1 for the 16-bit path).
    const STRIDE_SHIFT: u32;
    /// C `src[i]`, integer-promoted to `int`.
    fn rd(buf: &[u8], i: usize) -> i32;
    /// C `dst[i] = v` (int -> pixel assignment conversion; the value always
    /// fits, see the module docs, so this is exact, not a clip).
    fn wr(buf: &mut [u8], i: usize, v: i32);
}

impl ChromaPixel for u8 {
    const STRIDE_SHIFT: u32 = 0;

    #[inline]
    fn rd(buf: &[u8], i: usize) -> i32 {
        buf[i] as i32
    }

    #[inline]
    fn wr(buf: &mut [u8], i: usize, v: i32) {
        buf[i] = v as u8;
    }
}

impl ChromaPixel for u16 {
    const STRIDE_SHIFT: u32 = 1;

    #[inline]
    fn rd(buf: &[u8], i: usize) -> i32 {
        u16::from_ne_bytes([buf[2 * i], buf[2 * i + 1]]) as i32
    }

    #[inline]
    fn wr(buf: &mut [u8], i: usize, v: i32) {
        let b = (v as u16).to_ne_bytes();
        buf[2 * i] = b[0];
        buf[2 * i + 1] = b[1];
    }
}

/// The C `OP` macro argument: `op_put` / `op_avg`.
#[derive(Clone, Copy)]
enum ChromaOp {
    /// `#define op_put(a, b) a = (((b) + 32)>>6)`
    Put,
    /// `#define op_avg(a, b) a = (((a)+(((b) + 32)>>6)+1)>>1)`
    Avg,
}

/// The C `OP(dst[j], v)` store, dispatched on [`ChromaOp`].
#[inline]
fn chroma_op<P: ChromaPixel>(op: ChromaOp, dst: &mut [u8], i: usize, v: i32) {
    match op {
        ChromaOp::Put => P::wr(dst, i, (v + 32) >> 6),
        ChromaOp::Avg => {
            let a = P::rd(dst, i);
            P::wr(dst, i, (a + ((v + 32) >> 6) + 1) >> 1);
        }
    }
}

/// The C `H264_CHROMA_MC(OPNAME, OP)` macro: one full instantiation
/// (`OPNAME` = `put_`/`avg_`, `OP` = `op_put`/`op_avg`, width `$w`, pixel
/// type `$p`). The body is the literal three-branch port; the C hand-unrolled
/// inner statements become a `for j in 0..$w` loop over the identical index
/// range (identical reads/writes in identical order).
macro_rules! h264_chroma_mc {
    ($name:ident, $op:expr, $w:expr, $p:ty, $doc:literal) => {
        #[doc = $doc]
        pub fn $name(dst: &mut [u8], src: &[u8], stride: isize, h: i32, x: i32, y: i32) {
            let a = (8 - x) * (8 - y);
            let b = x * (8 - y);
            let c = (8 - x) * y;
            let d = x * y;
            // C: stride >>= sizeof(pixel)-1;
            let stride = (stride >> <$p as ChromaPixel>::STRIDE_SHIFT) as usize;
            // C: av_assert2(x<8 && y<8 && x>=0 && y>=0);
            debug_assert!(x < 8 && y < 8 && x >= 0 && y >= 0);
            if h <= 0 {
                return;
            }
            let h = h as usize;
            let mut doff = 0usize;
            let mut soff = 0usize;
            if d != 0 {
                // C: if(D){ ... OP(dst[k], A*src[k] + B*src[k+1] + C*src[stride+k] + D*src[stride+k+1]); ... }
                for _ in 0..h {
                    for j in 0..$w {
                        let v = a * <$p as ChromaPixel>::rd(src, soff + j)
                            + b * <$p as ChromaPixel>::rd(src, soff + j + 1)
                            + c * <$p as ChromaPixel>::rd(src, soff + stride + j)
                            + d * <$p as ChromaPixel>::rd(src, soff + stride + j + 1);
                        chroma_op::<$p>($op, dst, doff + j, v);
                    }
                    // C: dst += stride; src += stride;
                    doff += stride;
                    soff += stride;
                }
            } else if b + c != 0 {
                // C: } else if (B + C) { const int E= B+C; const ptrdiff_t step = C ? stride : 1; ... }
                let e = b + c;
                let step = if c != 0 { stride } else { 1 };
                for _ in 0..h {
                    for j in 0..$w {
                        let v = a * <$p as ChromaPixel>::rd(src, soff + j)
                            + e * <$p as ChromaPixel>::rd(src, soff + step + j);
                        chroma_op::<$p>($op, dst, doff + j, v);
                    }
                    doff += stride;
                    soff += stride;
                }
            } else {
                // C: } else { ... OP(dst[k], A * src[k]); ... }  (x == y == 0, A == 64)
                for _ in 0..h {
                    for j in 0..$w {
                        let v = a * <$p as ChromaPixel>::rd(src, soff + j);
                        chroma_op::<$p>($op, dst, doff + j, v);
                    }
                    doff += stride;
                    soff += stride;
                }
            }
        }
    };
}

// ---------------------------------------------------------------------------
// BIT_DEPTH 8 instantiation (h264chroma.c: #define BIT_DEPTH 8, MC2_STATIC
// empty -> the mc2 symbols have external linkage).
// ---------------------------------------------------------------------------

h264_chroma_mc!(
    ff_put_h264_chroma_mc2_8_c,
    ChromaOp::Put,
    2,
    u8,
    "`void ff_put_h264_chroma_mc2_8_c(uint8_t *dst, const uint8_t *src, ptrdiff_t stride, int h, int x, int y)` - 8-bit `op_put`, width 2 (C: `H264_CHROMA_MC(put_, op_put)` mc2)."
);
h264_chroma_mc!(
    put_h264_chroma_mc4_8_c,
    ChromaOp::Put,
    4,
    u8,
    "`void put_h264_chroma_mc4_8_c(...)` - 8-bit `op_put`, width 4 (static in C)."
);
h264_chroma_mc!(
    put_h264_chroma_mc8_8_c,
    ChromaOp::Put,
    8,
    u8,
    "`void put_h264_chroma_mc8_8_c(...)` - 8-bit `op_put`, width 8 (static in C)."
);
h264_chroma_mc!(
    ff_avg_h264_chroma_mc2_8_c,
    ChromaOp::Avg,
    2,
    u8,
    "`void ff_avg_h264_chroma_mc2_8_c(uint8_t *dst, const uint8_t *src, ptrdiff_t stride, int h, int x, int y)` - 8-bit `op_avg`, width 2."
);
h264_chroma_mc!(
    avg_h264_chroma_mc4_8_c,
    ChromaOp::Avg,
    4,
    u8,
    "`void avg_h264_chroma_mc4_8_c(...)` - 8-bit `op_avg`, width 4 (static in C)."
);
h264_chroma_mc!(
    avg_h264_chroma_mc8_8_c,
    ChromaOp::Avg,
    8,
    u8,
    "`void avg_h264_chroma_mc8_8_c(...)` - 8-bit `op_avg`, width 8 (static in C)."
);

// ---------------------------------------------------------------------------
// BIT_DEPTH 16 instantiation (h264chroma.c: #define BIT_DEPTH 16,
// MC2_STATIC static -> the mc2 symbols are static; pixel = uint16_t,
// native-endian in the byte buffer, stride >>= 1).
// ---------------------------------------------------------------------------

h264_chroma_mc!(
    ff_put_h264_chroma_mc2_16_c,
    ChromaOp::Put,
    2,
    u16,
    "`void ff_put_h264_chroma_mc2_16_c(...)` - 16-bit `op_put`, width 2 (static in C; the ff_ prefix comes from FUNCC(ff_ ## ...))."
);
h264_chroma_mc!(
    put_h264_chroma_mc4_16_c,
    ChromaOp::Put,
    4,
    u16,
    "`void put_h264_chroma_mc4_16_c(...)` - 16-bit `op_put`, width 4 (static in C)."
);
h264_chroma_mc!(
    put_h264_chroma_mc8_16_c,
    ChromaOp::Put,
    8,
    u16,
    "`void put_h264_chroma_mc8_16_c(...)` - 16-bit `op_put`, width 8 (static in C)."
);
h264_chroma_mc!(
    ff_avg_h264_chroma_mc2_16_c,
    ChromaOp::Avg,
    2,
    u16,
    "`void ff_avg_h264_chroma_mc2_16_c(...)` - 16-bit `op_avg`, width 2 (static in C)."
);
h264_chroma_mc!(
    avg_h264_chroma_mc4_16_c,
    ChromaOp::Avg,
    4,
    u16,
    "`void avg_h264_chroma_mc4_16_c(...)` - 16-bit `op_avg`, width 4 (static in C)."
);
h264_chroma_mc!(
    avg_h264_chroma_mc8_16_c,
    ChromaOp::Avg,
    8,
    u16,
    "`void avg_h264_chroma_mc8_16_c(...)` - 16-bit `op_avg`, width 8 (static in C)."
);

#[cfg(test)]
mod tests {
    // The differential / edge-case tests below mirror the C oracle harness's
    // cast and buffer idioms; the lints are inherent to a bit-exact port.
    #![allow(
        clippy::cast_lossless,
        clippy::needless_range_loop,
        clippy::too_many_lines,
        clippy::useless_vec
    )]

    use super::*;

    /// All 12 entry points, in the C harness's `fns[]` order:
    /// 8-bit put mc2/mc4/mc8, 8-bit avg mc2/mc4/mc8, then the 16-bit ones.
    type ChromaFn = fn(&mut [u8], &[u8], isize, i32, i32, i32);
    const FNS: [ChromaFn; 12] = [
        ff_put_h264_chroma_mc2_8_c,
        put_h264_chroma_mc4_8_c,
        put_h264_chroma_mc8_8_c,
        ff_avg_h264_chroma_mc2_8_c,
        avg_h264_chroma_mc4_8_c,
        avg_h264_chroma_mc8_8_c,
        ff_put_h264_chroma_mc2_16_c,
        put_h264_chroma_mc4_16_c,
        put_h264_chroma_mc8_16_c,
        ff_avg_h264_chroma_mc2_16_c,
        avg_h264_chroma_mc4_16_c,
        avg_h264_chroma_mc8_16_c,
    ];

    /// LCG shared with the C oracle harness (`harness.c`).
    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    fn fill_src(seed: u32, buf: &mut [u8]) {
        let mut st = seed;
        for b in buf.iter_mut() {
            *b = (lcg(&mut st) >> 24) as u8;
        }
    }

    /// Independent scalar reference: i64 accumulation, explicit per-pixel
    /// branch formulas, u16 **LE** access (equal to the native-endian access
    /// on the supported little-endian targets). Writes into `dst`, which the
    /// caller pre-fills (sentinel or previous content for `avg`).
    fn ref_run(
        avg: bool,
        w: usize,
        pb: usize,
        dst: &mut [u8],
        src: &[u8],
        stride: isize,
        h: i32,
        x: i32,
        y: i32,
    ) {
        let sp = (stride >> (pb as isize - 1)) as usize;
        let a = (8 - x) as i64 * (8 - y) as i64;
        let b = x as i64 * (8 - y) as i64;
        let c = (8 - x) as i64 * y as i64;
        let d = x as i64 * y as i64;
        let rd = |buf: &[u8], i: usize| -> i64 {
            if pb == 1 {
                buf[i] as i64
            } else {
                u16::from_le_bytes([buf[2 * i], buf[2 * i + 1]]) as i64
            }
        };
        let wr = |buf: &mut [u8], i: usize, v: i64| {
            if pb == 1 {
                buf[i] = v as u8;
            } else {
                let v = v as u16;
                let b = v.to_le_bytes();
                buf[2 * i] = b[0];
                buf[2 * i + 1] = b[1];
            }
        };
        let mut doff = 0usize;
        let mut soff = 0usize;
        for _ in 0..h {
            for j in 0..w {
                let v = if d != 0 {
                    a * rd(src, soff + j)
                        + b * rd(src, soff + j + 1)
                        + c * rd(src, soff + sp + j)
                        + d * rd(src, soff + sp + j + 1)
                } else if b + c != 0 {
                    let e = b + c;
                    let step = if c != 0 { sp } else { 1 };
                    a * rd(src, soff + j) + e * rd(src, soff + step + j)
                } else {
                    a * rd(src, soff + j)
                };                let v = if avg {
                    (rd(dst, doff + j) + ((v + 32) >> 6) + 1) >> 1
                } else {
                    (v + 32) >> 6
                };
                wr(dst, doff + j, v);
            }
            doff += sp;
            soff += sp;
        }
    }

    /// Hand-computed known-answer vectors (cross-checked against the gcc C
    /// oracle harness; see `tests/oracle_video_h264chroma_template.rs`).
    #[test]
    fn known_answer_vectors() {
        // 8-bit put mc2, h=1, stride=3, x=1, y=1:
        //   A=49 B=7 C=7 D=1; src rows [10,20,30] / [40,50,60].
        //   dst[0] = (49*10 + 7*20 + 7*40 + 1*50 + 32) >> 6 = 992 >> 6 = 15
        //   dst[1] = (49*20 + 7*30 + 7*50 + 1*60 + 32) >> 6 = 1632 >> 6 = 25
        let src = [10u8, 20, 30, 40, 50, 60];
        let mut dst = [0xA5u8; 8];
        ff_put_h264_chroma_mc2_8_c(&mut dst, &src, 3, 1, 1, 1);
        assert_eq!(&dst[..2], &[15, 25]);
        assert_eq!(&dst[2..], &[0xA5; 6][..]);

        // x == y == 0 is a copy through op_put: (64*s + 32) >> 6 == s.
        let mut dst = [0xA5u8; 8];
        ff_put_h264_chroma_mc2_8_c(&mut dst, &src, 3, 2, 0, 0);
        assert_eq!(&dst[..2], &[10, 20]);
        assert_eq!(&dst[3..5], &[40, 50]);
        assert_eq!(dst[2], 0xA5);
        assert_eq!(dst[5], 0xA5);

        // 8-bit avg mc2, h=1, stride=3, x=0, y=1: A=56 B=0 C=8 D=0,
        // E=8, step=stride=3 (vertical only).
        //   v0 = 56*10 + 8*40 = 880; (880+32)>>6 = 14; (0xA5 + 14 + 1)>>1 = 90
        //   v1 = 56*20 + 8*50 = 1520; (1520+32)>>6 = 24; (0xA5 + 24 + 1)>>1 = 95
        let mut dst = [0xA5u8; 8];
        ff_avg_h264_chroma_mc2_8_c(&mut dst, &src, 3, 1, 0, 1);
        assert_eq!(&dst[..2], &[90, 95]);

        // 16-bit put mc2, h=1, stride=6 bytes (3 pixels), x=1, y=1.
        //   pixels (LE): [0x0100, 0x0200, 0x0300] / [0x0400, 0x0500, 0x0600]
        //   dst[0] = (49*256 + 7*512 + 7*1024 + 1*1280 + 32) >> 6
        //          = (12544 + 3584 + 7168 + 1280 + 32) >> 6 = 24608 >> 6 = 384
        //   dst[1] = (49*512 + 7*768 + 7*1280 + 1*1536 + 32) >> 6
        //          = (25088 + 5376 + 8960 + 1536 + 32) >> 6 = 40992 >> 6 = 640
        let src16 = [
            0x00, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04, 0x00, 0x05, 0x00, 0x06, 0x00, 0x07,
            0x00, 0x08,
        ];
        let mut dst = [0xA5u8; 16];
        ff_put_h264_chroma_mc2_16_c(&mut dst, &src16, 6, 1, 1, 1);
        assert_eq!(&dst[..4], &[0x80, 0x01, 0x80, 0x02]); // 384 = 0x0180, 640 = 0x0280
        assert_eq!(&dst[4..], &[0xA5; 12][..]);

        // 16-bit stride truncation: byte stride 17 -> pixel stride 8.
        // h=1 so only row 0 is written; the odd byte is never addressed.
        let mut dst = [0xA5u8; 64];
        put_h264_chroma_mc8_16_c(&mut dst, &src16, 17, 1, 0, 0);
        assert_eq!(&dst[..16], &src16[..16]); // x=y=0 copy, 8 pixels = 16 bytes
        assert_eq!(&dst[16..], &[0xA5; 48][..]);
    }

    /// All 12 functions against the independent i64 reference over a
    /// parameter sweep (both pixel sizes, all widths, both ops, odd heights,
    /// degenerate strides, the full x/y grid).
    #[test]
    fn all_functions_match_independent_reference() {
        let mut seed = 0x0BAD_F00Du32;
        for fn_idx in 0..12 {
            let pb = if fn_idx < 6 { 1 } else { 2 };
            let w = [2usize, 4, 8][fn_idx % 3];
            let avg = (3..6).contains(&fn_idx) || fn_idx >= 9;
            for h in [1i32, 2, 3, 8, 17] {
                for x in [0i32, 1, 3, 5, 7] {
                    for y in [0i32, 2, 4, 6, 7] {
                        for stride in [0isize, 1, 2, 3, 5, 6, 9, 17, 18, 33, 129, 258] {
                            let mut src = [0u8; 8192];
                            let mut dst = [0xA5u8; 8192];
                            let mut ref_dst = [0xA5u8; 8192];
                            fill_src(seed, &mut src);
                            seed = seed.wrapping_add(0x9E37_79B9);
                            FNS[fn_idx](&mut dst, &src, stride, h, x, y);
                            ref_run(avg, w, pb, &mut ref_dst, &src, stride, h, x, y);
                            assert_eq!(
                                dst, ref_dst,
                                "fn={fn_idx} h={h} x={x} y={y} stride={stride}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Edge cases: `h <= 0` no-op, stride 0, sentinel tails, and the panic
    /// behaviour that replaces C's out-of-bounds UB.
    #[test]
    fn edge_cases_no_panic() {
        // 32 bytes: the mc8 D-branch with stride 9 reads up to src[17]
        // (row 1, j=7: src[9+7+1]).
        let src = [
            1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31, 32,
        ];
        // h = 0 / negative: no-op (C loop does not execute).
        for h in [0i32, -1, -100] {
            let mut dst = [0xA5u8; 16];
            put_h264_chroma_mc8_8_c(&mut dst, &src, 9, h, 3, 5);
            assert_eq!(dst, [0xA5u8; 16], "h={h} must be a no-op");
        }
        // stride 0: every row reads/writes row 0.
        let mut dst = [0xA5u8; 16];
        ff_put_h264_chroma_mc2_8_c(&mut dst, &src, 0, 3, 1, 1);
        // v = 49*1 + 7*2 + 7*1 + 1*2 = 72; (72+32)>>6 = 1.
        assert_eq!(dst[0], 1, "stride 0 row 0");
        assert_eq!(&dst[2..], &[0xA5; 14][..], "stride 0 only row 0");
        // Only the written region is touched; the sentinel tail stays.
        let mut dst = [0xA5u8; 64];
        put_h264_chroma_mc8_8_c(&mut dst, &src, 9, 2, 1, 1);
        for &v in &dst[18..] {
            assert_eq!(v, 0xA5, "sentinel tail written");
        }
    }

    /// C reads/writes out of bounds on a short buffer; Rust panics.
    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn oob_source_panics() {
        let src = [1u8, 2, 3]; // mc8 D-branch needs src[stride + 8]
        let mut dst = [0u8; 16];
        put_h264_chroma_mc8_8_c(&mut dst, &src, 3, 1, 1, 1);
    }

    /// C writes out of bounds on a short destination; Rust panics.
    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn oob_destination_panics() {
        let src = [1u8; 64];
        let mut dst = [0u8; 2]; // mc8 needs 8 pixels per row
        put_h264_chroma_mc8_8_c(&mut dst, &src, 9, 1, 1, 1);
    }

    /// 16-bit path is native-endian: a round-trip through the byte buffer
    /// must preserve the u16 values (and the fixtures are LE on x86).
    #[test]
    fn native_endian_u16_roundtrip() {
        let src16: Vec<u8> = (0..64u16)
            .flat_map(u16::to_ne_bytes)
            .collect();
        let mut dst = [0xA5u8; 128];
        put_h264_chroma_mc8_16_c(&mut dst, &src16, 16, 1, 0, 0);
        for i in 0..8u16 {
            let got = u16::from_ne_bytes([dst[2 * i as usize], dst[2 * i as usize + 1]]);
            assert_eq!(got, i, "pixel {i}");
        }
    }
}
