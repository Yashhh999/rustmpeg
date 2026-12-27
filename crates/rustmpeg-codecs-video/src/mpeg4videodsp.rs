//! MPEG-4 global motion compensation (GMC) DSP - literal port of
//! `libavcodec/mpeg4videodsp.c` + `libavcodec/mpeg4videodsp.h`
//! (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * [`gmc1_c`] - translational global motion compensation, the C fallback
//!   installed in [`Mpeg4VideoDSPContext::gmc1`].
//! * [`ff_gmc_c`] - full (affine) global motion compensation, the C fallback
//!   installed in [`Mpeg4VideoDSPContext::gmc`].
//! * [`Mpeg4VideoDSPContext`] with the two C function pointers and
//!   [`ff_mpeg4videodsp_init`].
//!
//! # Mapping onto the local model
//!
//! C passes raw `uint8_t *dst` / `const uint8_t *src` pointers and a
//! `ptrdiff_t stride` in bytes. The Rust kernels take `dst: &mut [u8]`
//! (block at row 0, column 0), `src: &[u8]` (source picture at row 0,
//! column 0) and `stride: isize`. Row `r`, column `c` is byte
//! `r * stride + c`. Both kernels write 8 columns per row for `h` rows and
//! read one row/column beyond the written block, exactly like the C pointer
//! arithmetic. The header's alignment contract (`dst /* align 8 */`,
//! `src /* align 1 */`) is a SIMD-only concern: the scalar C kernels (and
//! therefore this port) only perform byte accesses, so no alignment is
//! required.
//!
//! The only upstream call sites are `gmc1_motion` / `gmc_motion` in
//! `libavcodec/mpeg4videodec.c` (reached through `ff_mpeg4_mcsel_motion`
//! from `libavcodec/mpegvideo_motion.c` when `s->mcsel` is set). They pass
//! `x16 = motion_x & 15`, `y16 = motion_y & 15`, `rounder = 128 -
//! s->no_rounding`, `h` 16 (luma, twice for the two 8-wide halves) or 8
//! (chroma), and `shift = sprite_warping_accuracy + 1`, `r = (1 << (2*a +
//! 1)) - s->no_rounding`, `width = s->h_edge_pos`, `height =
//! s->v_edge_pos`.
//!
//! All pixel arithmetic is 32-bit two's-complement wrapping (`wrapping_*`),
//! matching the C `int` expressions (the oracle harness is compiled with
//! `-fwrapv`). Variable shifts use `wrapping_shr` / `wrapping_shl`: x86
//! masks the shift count to 5 bits, which is what a C compiler emits for a
//! variable shift.
//!
//! # Documented limits
//!
//! * The architecture-specific `ff_mpeg4videodsp_init_{ppc,x86}` overrides
//!   are not ported (SIMD kernels belong to `rustmpeg-simd`).
//!   [`ff_mpeg4videodsp_init`] installs the C reference functions, which are
//!   bit-exact with the asm kernels for all valid inputs.
//! * C takes `ptrdiff_t stride` and supports negative strides when the caller
//!   points at the last row of a larger buffer. A safe Rust slice cannot
//!   address memory before its start, so only non-negative strides are
//!   supported; a negative stride panics with a clear message.
//! * C does not bounds-check the pixel buffers; Rust panics if `dst` / `src`
//!   is too short for the written block plus the extra source row/column.
//! * `width` / `height` are the *original* picture dimensions (they are
//!   decremented internally); they must be >= 1, as at the only call site
//!   (`s->h_edge_pos` / `s->v_edge_pos`). `width == 1` or `height == 1` is
//!   well-defined (every source coordinate clips to 0); smaller values make
//!   the C code read out of bounds.
//! * `shift` must satisfy `0 <= shift <= 15` (the call site uses
//!   `sprite_warping_accuracy + 1` with `sprite_warping_accuracy` in 0..=3,
//!   i.e. 1..=4). `shift * 2 >= 32` is undefined in C; the Rust port masks
//!   the shift count like x86 does.
//!
//! # Traps
//!
//! * [`gmc1_c`]: the four bilinear weights always sum to 256
//!   (`(16-x16)*(16-y16) + x16*(16-y16) + (16-x16)*y16 + x16*y16 == 256`)
//!   for *any* `x16` / `y16`, but individual weights can be negative or
//!   larger than 256 when `x16` / `y16` leave 0..=16. The call site passes
//!   `motion_x & 15` / `motion_y & 15` (0..=15) and `rounder` 127 or 128
//!   (`128 - s->no_rounding`).
//! * [`gmc1_c`] writes 8 pixels per row but reads 9 columns and 2 rows
//!   (`src[stride + 8]`), so the source needs one extra row and column.
//! * [`ff_gmc_c`] decrements `width` / `height` **before** the loop; the
//!   `(unsigned) src_x < width` tests therefore accept `src_x` in
//!   `0..=width-1` and the `av_clip(src_x, 0, width)` clamps land on the
//!   last valid column/row (so the `+1` tap stays in bounds).
//! * [`ff_gmc_c`] computes `frac_x = src_x & (s - 1)` **before** the
//!   `src_x >>= shift`, where `src_x = vx >> 16` is still the full 16.16
//!   fixed-point value. `s = 1 << shift`.
//! * [`ff_gmc_c`]'s `int index = src_x + src_y * stride` truncates the
//!   64-bit `ptrdiff_t` product to `int` (two's-complement wrap) before
//!   addressing; [`c_index`] reproduces that.
//! * The four [`ff_gmc_c`] branches are not interchangeable: the top-left
//!   branch is the full bilinear interpolation, the other three use the
//!   reduced `* s` weight (vertical-only, horizontal-only, or a plain copy
//!   when both coordinates clip).
//! * [`ff_gmc_c`]'s `>> (shift * 2)` is an arithmetic shift on a signed
//!   `int`, so negative results (possible with negative `r`) wrap through
//!   `as u8`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments
)]

/// `gmc1`: `void (*)(uint8_t *dst, const uint8_t *src, ptrdiff_t srcStride,
/// int h, int x16, int y16, int rounder)`.
pub type Gmc1Func = fn(&mut [u8], &[u8], isize, i32, i32, i32, i32);

/// `gmc`: `void (*)(uint8_t *dst, const uint8_t *src, ptrdiff_t stride,
/// int h, int ox, int oy, int dxx, int dxy, int dyx, int dyy, int shift,
/// int r, int width, int height)`.
pub type GmcFunc = fn(
    &mut [u8],
    &[u8],
    isize,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
);

/// `Mpeg4VideoDSPContext` (`mpeg4videodsp.h`).
#[derive(Clone, Copy)]
pub struct Mpeg4VideoDSPContext {
    /// translational global motion compensation.
    pub gmc1: Gmc1Func,
    /// global motion compensation.
    pub gmc: GmcFunc,
}

impl Default for Mpeg4VideoDSPContext {
    fn default() -> Self {
        let mut c = Self {
            gmc1: gmc1_c,
            gmc: ff_gmc_c,
        };
        ff_mpeg4videodsp_init(&mut c);
        c
    }
}

/// `ff_mpeg4videodsp_init` (C paths only).
pub fn ff_mpeg4videodsp_init(c: &mut Mpeg4VideoDSPContext) {
    c.gmc1 = gmc1_c;
    c.gmc = ff_gmc_c;
}

/// `av_clip` (`libavutil/common.h`).
#[inline]
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    rustmpeg_util::char::av_clip(a, amin, amax)
}

/// Assert a non-negative stride and widen it. Private so the public kernels
/// do not trip `clippy::missing_panics_doc`.
#[inline]
fn nonneg_stride(stride: isize) -> usize {
    assert!(
        stride >= 0,
        "negative stride {stride} cannot be addressed by a Rust slice"
    );
    stride as usize
}

/// `src[i]` with C pointer semantics: out-of-bounds / negative indices are
/// undefined behaviour in C, so Rust panics instead of reading garbage.
#[inline]
fn ld(buf: &[u8], i: isize) -> u8 {
    buf[i as usize]
}

/// C's `int index = src_x + src_y * stride;`: the 64-bit `ptrdiff_t`
/// product is truncated to `int` (two's-complement wrap) and then
/// sign-extended for addressing.
#[inline]
fn c_index(src_x: i32, src_y: i32, stride: usize) -> isize {
    (src_y as isize)
        .wrapping_mul(stride as isize)
        .wrapping_add(src_x as isize) as i32 as isize
}

/// `gmc1_c` - translational global motion compensation.
pub fn gmc1_c(
    dst: &mut [u8],
    src: &[u8],
    stride: isize,
    h: i32,
    x16: i32,
    y16: i32,
    rounder: i32,
) {
    let a = 16i32
        .wrapping_sub(x16)
        .wrapping_mul(16i32.wrapping_sub(y16));
    let b = x16.wrapping_mul(16i32.wrapping_sub(y16));
    let c = 16i32.wrapping_sub(x16).wrapping_mul(y16);
    let d = x16.wrapping_mul(y16);
    let su = nonneg_stride(stride);

    for i in 0..h {
        let row = i as usize * su;
        let below = row + su;
        for j in 0..8usize {
            let v = a.wrapping_mul(i32::from(src[row + j]))
                .wrapping_add(b.wrapping_mul(i32::from(src[row + j + 1])))
                .wrapping_add(c.wrapping_mul(i32::from(src[below + j])))
                .wrapping_add(d.wrapping_mul(i32::from(src[below + j + 1])))
                .wrapping_add(rounder);
            dst[row + j] = (v >> 8) as u8;
        }
    }
}

/// `ff_gmc_c` - full global motion compensation.
pub fn ff_gmc_c(
    dst: &mut [u8],
    src: &[u8],
    stride: isize,
    h: i32,
    ox: i32,
    oy: i32,
    dxx: i32,
    dxy: i32,
    dyx: i32,
    dyy: i32,
    shift: i32,
    r: i32,
    width: i32,
    height: i32,
) {
    let s = 1i32.wrapping_shl(shift as u32);
    let width = width.wrapping_sub(1);
    let height = height.wrapping_sub(1);
    let su = nonneg_stride(stride);
    let mut ox = ox;
    let mut oy = oy;

    for y in 0..h {
        let mut vx = ox;
        let mut vy = oy;
        for x in 0..8usize {
            let mut src_x = vx.wrapping_shr(16);
            let mut src_y = vy.wrapping_shr(16);
            let frac_x = src_x & (s - 1);
            let frac_y = src_y & (s - 1);

            src_x = src_x.wrapping_shr(shift as u32);
            src_y = src_y.wrapping_shr(shift as u32);

            let d = y as usize * su + x;
            if (src_x as u32) < width as u32 {
                if (src_y as u32) < height as u32 {
                    let index = c_index(src_x, src_y, su);
                    let t0 = i32::from(ld(src, index))
                        .wrapping_mul(s - frac_x)
                        .wrapping_add(i32::from(ld(src, index + 1)).wrapping_mul(frac_x));
                    let t1 = i32::from(ld(src, index + stride))
                        .wrapping_mul(s - frac_x)
                        .wrapping_add(
                            i32::from(ld(src, index + stride + 1)).wrapping_mul(frac_x),
                        );
                    let v = t0
                        .wrapping_mul(s - frac_y)
                        .wrapping_add(t1.wrapping_mul(frac_y))
                        .wrapping_add(r);
                    dst[d] = v.wrapping_shr(shift.wrapping_mul(2) as u32) as u8;
                } else {
                    let index = c_index(src_x, av_clip(src_y, 0, height), su);
                    let t0 = i32::from(ld(src, index))
                        .wrapping_mul(s - frac_x)
                        .wrapping_add(i32::from(ld(src, index + 1)).wrapping_mul(frac_x));
                    let v = t0.wrapping_mul(s).wrapping_add(r);
                    dst[d] = v.wrapping_shr(shift.wrapping_mul(2) as u32) as u8;
                }
            } else if (src_y as u32) < height as u32 {
                let index = c_index(av_clip(src_x, 0, width), src_y, su);
                let t0 = i32::from(ld(src, index))
                    .wrapping_mul(s - frac_y)
                    .wrapping_add(i32::from(ld(src, index + stride)).wrapping_mul(frac_y));
                let v = t0.wrapping_mul(s).wrapping_add(r);
                dst[d] = v.wrapping_shr(shift.wrapping_mul(2) as u32) as u8;
            } else {
                let index = c_index(
                    av_clip(src_x, 0, width),
                    av_clip(src_y, 0, height),
                    su,
                );
                dst[d] = ld(src, index);
            }

            vx = vx.wrapping_add(dxx);
            vy = vy.wrapping_add(dyx);
        }
        ox = ox.wrapping_add(dxy);
        oy = oy.wrapping_add(dyy);
    }
}

/// Unit tests: known-answer vectors from the gcc-compiled verbatim-C oracle
/// (`harness raw`, see `tests/oracle_video_mpeg4videodsp.rs` for the full
/// 483-case digest transcript).
#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// The C oracle's 32-bit LCG buffer fill (`fill` in harness.c).
    fn fill(p: &mut [u8], seed: u32) {
        let mut s = seed;
        for b in p.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (s >> 24) as u8;
        }
    }

    /// `gmc1_c`, stride 9, h 4, x16 0, y16 0, rounder 128 (oracle case 0).
    #[test]
    fn gmc1_known_answer() {
        const SRC: &str = concat!(
        "75cd254b84e2eaf2a68120674334b26e4be2995473767ff1cc75998d1eabcedb",
        "9739656eca98c3710b6efa89a43b2f146e3b1a47c51424caf617e8dc823a1a1c",
        "e60a1687c941a33eafbba02896f3b08a2d4f181f71d3644df1158581ff767bdb",
        "9408cb99a2a83c03251dadbc2b63ffc09f5e576a9998424b71dd79c0e9c14c70",
        "186ff63df949623dc63c1ed377c68af81c1f7d49e0fbe66ef1d236ee95b08e89",
        "2dedf09df4580d40adb5530c928b63ca41bb137272489831af4a8e775e0be327",
        "d2a5f67940ba5b30bb17131c99553f21efcf892efc7ecae6ae90b8d9a3d0949f",
        "4a3128260c098c0993e886cdacfa783c4b6c305cae510cafb2e24fa7c5308d99",
        );
        const DST: &str = concat!(
        "75cd254b84e2eaf21a8120674334b26e4b80995473767ff1cc75068d1eabcedb",
        "973965e85c675f4a66db2044973f168c5fd885dd346ce63179e441ed58dbc7ad",
        "bbe468bcbba17b5431ffa5214c258ec94fef3753de10d1b8711b810bec1c73e0",
        "5e891ffb68a3a56ce19b9b8d9c0bcd9f769ea3f418f84dd1fd2ad993b657d6b3",
        "844d2dabaa314bef238ccc629f523a11e0b19b11ebc2dbc3a86a45ead108a851",
        "5db6d5e7ca43828ee526e311f01162f55ce855106541a12945a9a30ad85fcbbc",
        "d940bdde1808024f5a31719eaf11f7f47ef86867947b69f2e827b681ef3f3fc7",
        "af58f3d2e6e0268af9e9eaa07fd0cc8d9f89d3a58eada162ea9b2370bb422c1b",
        );
        let src = unhex(SRC);
        let want = unhex(DST);
        let mut got = [0u8; 256];
        fill(&mut got, 0x9ABC_DEF0);
        gmc1_c(&mut got, &src, 9, 4, 0, 0, 128);
        assert_eq!(got, want[..]);
    }

    /// `ff_gmc_c`, stride 9, h 4, ox/oy 0, zero deltas, shift 2, r 8,
    /// width/height 8 (oracle case 4).
    #[test]
    fn gmc_known_answer() {
        const SRC: &str = concat!(
        "752ae3712fe0a39cafbcf1242b029b4ce8f2cbe036b72d3a443aff9f5b24277a",
        "72a6fc1f37e25b08f9fd37c30e3ac50c9fa6dfb8f934506fd359217018761abb",
        "32acff72e1f0564e1765b06c735fb8da39a099a301976f3f5ec9d0ae4aa4b2a4",
        "18612e7e24b9e0f29c93f8b710ec288e9c9d0f61e5c7c8753a04b9db8aa5d896",
        "0a9cf12abae0a98a1e5e4f93e1d2ae932e107a8303a2fdf2c0b92eceb4e15686",
        "6fe9d23420fac3c138cf98402473c6e9db1f35717af712ab4dcc25b2e935d8ff",
        "3788802b9893a65688215b545ea7d12312a4c2632e8a71a94152380790f4f31d",
        "d36dce7429282d1cb0c7c5b754ba116ac82bc668c715e8080098a4a050e11c93",
        );
        const DST: &str = concat!(
        "75757575757575752375757575757575758f75757575757575756b7575757575",
        "75757599c9b1f7e0546a5d7e013eac8390424a4d688c12d755267a82ee17c64c",
        "088650a7d3502e639aa9b465289097195c40b8d76dd4dcabdecfcc38374aaba9",
        "e3e183dfeab5495b5911e6888194f66e74dd5beb6427d3fbc65119ae573b62d8",
        "767a28996ac7933c7caefd23095e5eacf2a2984c0e68f24778523dcaf039704e",
        "9fb3b67ff6e538107040284682f9c614f64d760e6cf01ba2e32b3b456489c094",
        "3e23479070e14d75273cb9d5746388f7a1cda19bc68811b57bea36afdd639e46",
        "3895982004fec79c16c7288a279066bc1b4869b0a7727dbb3751786946f3bb14",
        );
        let src = unhex(SRC);
        let want = unhex(DST);
        let mut got = [0u8; 256];
        fill(&mut got, 0x9ABC_DEF0 ^ 4);
        ff_gmc_c(&mut got, &src, 9, 4, 0, 0, 0, 0, 0, 0, 2, 8, 8, 8);
        assert_eq!(got, want[..]);
    }

    #[test]
    fn h_zero_writes_nothing() {
        let mut src = [0u8; 64];
        let mut dst = [0u8; 64];
        fill(&mut src, 1);
        fill(&mut dst, 2);
        let before = dst;
        gmc1_c(&mut dst, &src, 16, 0, 1, 1, 128);
        assert_eq!(dst, before);
        ff_gmc_c(&mut dst, &src, 16, 0, 0, 0, 0, 0, 0, 0, 2, 8, 16, 16);
        assert_eq!(dst, before);
    }

    #[test]
    fn context_default_installs_c_paths() {
        let ctx = Mpeg4VideoDSPContext::default();
        let mut src = [0u8; 64];
        fill(&mut src, 3);
        let mut a = [0u8; 64];
        let mut b = [0u8; 64];
        fill(&mut a, 4);
        b.copy_from_slice(&a);
        (ctx.gmc1)(&mut a, &src, 16, 2, 3, 5, 128);
        gmc1_c(&mut b, &src, 16, 2, 3, 5, 128);
        assert_eq!(a, b);
    }
}
