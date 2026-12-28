//! `libavfilter/psnr.c` + `libavfilter/psnr.h` (FFmpeg release/9.1) — literal
//! port of the PSNR DSP context: the per-line sum-of-squared-errors (SSE)
//! kernels and the bit-depth dispatch.
//!
//! # Coverage
//!
//! * [`PSNRDSPContext`] (`psnr.h`) with its single `sse_line` callback.
//! * [`ff_psnr_init`]: `bpp > 8` installs the 16-bit kernel, else the 8-bit
//!   one. The `ff_psnr_init_x86` SIMD override is not ported (see limits).
//! * The two file-static kernels [`sse_line_8bit`] and [`sse_line_16bit`]
//!   (exported here so they can be driven directly, as the C oracle does).
//!
//! # Calling model (`vf_psnr.c`)
//!
//! `vf_psnr.c` calls `ff_psnr_init(&s->dsp, desc->comp[0].depth)` once per
//! format negotiation, then per plane row (slice-threaded):
//!
//! ```text
//! m += td->dsp->sse_line(main_line, ref_line, outw);   // outw = planewidth[c]
//! ```
//!
//! with `main_line` / `ref_line` pointing at the first sample of the row.
//! The Rust model passes each row as a `&[u8]` byte slice (raw native-endian
//! samples: one byte per sample for 8-bit, two for >8-bit) plus `outw`, the
//! number of *samples* to consume. The slices must hold at least `outw`
//! bytes (8-bit) or `2 * outw` bytes (16-bit); out-of-range access panics
//! (C has no bounds check).
//!
//! # Traps
//!
//! * **The 8-bit kernel accumulates in C `unsigned` (u32), not u64.**
//!   `sse_line_8bit` returns `uint64_t`, but its local `m2` is `unsigned`,
//!   so the sum of squares wraps modulo 2^32 for very wide lines. The first
//!   wrap with all-max error 255 is at `outw == 66052`:
//!   `66051 * 65025 = 4294966275 < 2^32 <= 66052 * 65025 = 4295031300`
//!   (which wraps to 64004). The 16-bit kernel accumulates in `uint64_t`
//!   and cannot overflow for any C `int outw` (`outw <= INT_MAX`, each
//!   square `<= 65535^2 < 2^32`, product `< 2^63`). Both C unsigned
//!   wrappings are replicated exactly (`wrapping_add` / `wrapping_mul`).
//! * `unsigned error = main_line[j] - ref_line[j];` computes the difference
//!   in `int` and *then* converts to `unsigned`: negative differences become
//!   huge u32 values. `error * error` is a 32-bit wrapping multiply, but
//!   because `|diff| <= 65535` the true square is `< 2^32`, so the wrapped
//!   product equals the exact square — `wrapping_mul` is bit-exact.
//! * The 16-bit kernel reinterprets the byte pointers as `uint16_t *` and
//!   reads **native-endian** samples (little-endian on x86-64). The oracle
//!   fixture bytes are raw native-endian; the port uses
//!   `u16::from_ne_bytes`.
//! * Dispatch is strictly `bpp > 8` (not `>=`, not depth-based): `bpp` of 0,
//!   negative, or 8 all select the 8-bit kernel; 9 and above select the
//!   16-bit one. `vf_psnr.c` passes the pixel-format component depth.
//!
//! # Limits
//!
//! * The architecture SIMD overrides (`ff_psnr_init_x86`, guarded by
//!   `ARCH_X86 && HAVE_X86ASM`) are not ported; they belong to
//!   `rustmpeg-simd`. The scalar C reference is the oracle and is exactly
//!   what `--disable-asm` FFmpeg builds execute (including the live
//!   `/usr/local/bin/ffmpeg` 9.1 at `08fe207`, whose `config.h` has
//!   `ARCH_X86 0` / `HAVE_X86ASM 0`).
//! * `outw` is `usize`; C's `int outw` is always `planewidth[c] >= 0` in
//!   every caller. C's negative-`outw` path (loop skipped, returns 0) is not
//!   representable.
//! * `bpp` is `i32` (C `int`); any value is accepted, only the `> 8` test
//!   matters.
//!
//! # Cross-reference
//!
//! `filters42` (the `vf_psnr` filter port) keeps private `sse_line_*`
//! copies whose 8-bit accumulator is u64. They agree with this module for
//! all realistic widths but diverge from C in the u32-wrap regime
//! (`outw >= 66052` with near-max errors). This module is the bit-exact
//! reference; the oracle fixture lives at
//! `tests/fixtures/psnr_oracle.txt` (see `tests/oracle_filter_psnr.rs`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::missing_panics_doc,
    clippy::doc_markdown
)]

/// `sse_line` callback (`psnr.h`):
/// `uint64_t (*sse_line)(const uint8_t *main_line, const uint8_t *ref_line,
/// int outw)`.
///
/// `main_line` / `ref_line` are raw native-endian sample bytes (one byte per
/// sample for 8-bit, two for >8-bit); `outw` is the number of samples.
pub type PsnrSseLineFunc = fn(main_line: &[u8], ref_line: &[u8], outw: usize) -> u64;

/// `PSNRDSPContext` (`psnr.h`): the kernel table.
///
/// Construct with [`PSNRDSPContext::new`] or [`ff_psnr_init`].
///
/// (No `PartialEq`/`Eq`: comparing function pointers is not meaningful in
/// Rust, and the C struct has no equality semantics.)
#[derive(Clone, Copy, Debug)]
pub struct PSNRDSPContext {
    /// `sse_line`.
    pub sse_line: PsnrSseLineFunc,
}

impl PSNRDSPContext {
    /// Convenience constructor: zero the context and run [`ff_psnr_init`]
    /// for `bpp`.
    pub fn new(bpp: i32) -> Self {
        let mut s = Self {
            sse_line: sse_line_8bit,
        };
        ff_psnr_init(&mut s, bpp);
        s
    }
}

/// `av_cold void ff_psnr_init(PSNRDSPContext *dsp, int bpp)`.
///
/// `bpp > 8` installs the 16-bit kernel, else the 8-bit one. The x86 SIMD
/// override (`ff_psnr_init_x86`) is not ported.
pub fn ff_psnr_init(dsp: &mut PSNRDSPContext, bpp: i32) {
    dsp.sse_line = if bpp > 8 {
        sse_line_16bit
    } else {
        sse_line_8bit
    };
}

/// `static uint64_t sse_line_8bit(const uint8_t *main_line,
/// const uint8_t *ref_line, int outw)`.
///
/// Sum of squared differences over `outw` 8-bit samples. The C accumulator
/// is `unsigned` (u32): the sum **wraps modulo 2^32** (see module docs).
pub fn sse_line_8bit(main_line: &[u8], ref_line: &[u8], outw: usize) -> u64 {
    // C: `unsigned m2 = 0;` — every add and multiply wraps mod 2^32.
    let mut m2 = 0u32;
    for j in 0..outw {
        let error = i32::from(main_line[j]) - i32::from(ref_line[j]);
        let error = error as u32;
        m2 = m2.wrapping_add(error.wrapping_mul(error));
    }
    u64::from(m2)
}

/// `static uint64_t sse_line_16bit(const uint8_t *_main_line,
/// const uint8_t *_ref_line, int outw)`.
///
/// Sum of squared differences over `outw` native-endian 16-bit samples
/// (C casts the byte pointers to `uint16_t *`). The accumulator is
/// `uint64_t`; C unsigned arithmetic wraps, replicated with
/// `wrapping_add` (no wrap is reachable for any C `int outw`).
pub fn sse_line_16bit(main_line: &[u8], ref_line: &[u8], outw: usize) -> u64 {
    let mut m2 = 0u64;
    for j in 0..outw {
        let m = u16::from_ne_bytes([main_line[2 * j], main_line[2 * j + 1]]);
        let r = u16::from_ne_bytes([ref_line[2 * j], ref_line[2 * j + 1]]);
        let error = i32::from(m) - i32::from(r);
        let error = error as u32;
        m2 = m2.wrapping_add(u64::from(error.wrapping_mul(error)));
    }
    m2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_matches_bit_depth() {
        // The same 4 bytes: 8-bit [1,2,3,4] vs 16-bit LE [0x0201, 0x0403].
        let main_line = [1u8, 2, 3, 4];
        let ref_line = [0u8, 0, 0, 0];
        let s8 = sse_line_8bit(&main_line, &ref_line, 4);
        assert_eq!(s8, 1 + 4 + 9 + 16);
        let s16 = sse_line_16bit(&main_line, &ref_line, 2);
        assert_eq!(s16, 513 * 513 + 1027 * 1027);
        assert_ne!(s8, s16, "test buffers must discriminate the kernels");
        for bpp in [-100, -1, 0, 1, 7, 8] {
            let ctx = PSNRDSPContext::new(bpp);
            assert_eq!((ctx.sse_line)(&main_line, &ref_line, 4), s8, "bpp {bpp}");
        }
        for bpp in [9, 10, 12, 14, 16, 17, 255] {
            let ctx = PSNRDSPContext::new(bpp);
            assert_eq!((ctx.sse_line)(&main_line, &ref_line, 2), s16, "bpp {bpp}");
        }
    }

    #[test]
    fn ff_psnr_init_redispatches() {
        let mut ctx = PSNRDSPContext::new(8);
        let main_line = [0u8, 1, 0, 1];
        let ref_line = [0u8, 0, 0, 0];
        assert_eq!((ctx.sse_line)(&main_line, &ref_line, 4), 2);
        ff_psnr_init(&mut ctx, 16);
        // 16-bit LE: main = [0x0100, 0x0100], ref = [0, 0] -> 256^2 * 2.
        assert_eq!((ctx.sse_line)(&main_line, &ref_line, 2), 2 * 256 * 256);
        ff_psnr_init(&mut ctx, 8);
        assert_eq!((ctx.sse_line)(&main_line, &ref_line, 4), 2);
    }

    #[test]
    fn zero_width_returns_zero() {
        let ctx8 = PSNRDSPContext::new(8);
        assert_eq!((ctx8.sse_line)(&[], &[], 0), 0);
        let ctx16 = PSNRDSPContext::new(16);
        assert_eq!((ctx16.sse_line)(&[], &[], 0), 0);
    }

    #[test]
    fn eight_bit_accumulator_wraps_at_32_bits() {
        // 66051 * 65025 = 4294966275 < 2^32 (no wrap);
        // 66052 * 65025 = 4295031300 -> 64004 (mod 2^32).
        let main_line = vec![0xffu8; 66052];
        let ref_line = vec![0u8; 66052];
        assert_eq!(sse_line_8bit(&main_line, &ref_line, 66051), 4_294_966_275);
        assert_eq!(sse_line_8bit(&main_line, &ref_line, 66052), 64_004);
    }

    #[test]
    fn negative_errors_square_exactly() {
        // 16-bit: main 0, ref 0xffff -> error -65535 -> u32 0xffff0001,
        // whose wrapped square is the exact 65535^2.
        assert_eq!(sse_line_16bit(&[0u8, 0], &[0xffu8, 0xff], 1), 65535 * 65535);
        // 8-bit: main 0, ref 255 -> error -255 -> 255^2.
        assert_eq!(sse_line_8bit(&[0u8], &[0xffu8], 1), 255 * 255);
    }

    #[test]
    fn identical_lines_are_zero() {
        let line8: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
        assert_eq!(sse_line_8bit(&line8, &line8, 1000), 0);
        let line16: Vec<u8> = (0..=65535u16)
            .flat_map(u16::to_ne_bytes)
            .take(2000)
            .collect();
        assert_eq!(sse_line_16bit(&line16, &line16, 1000), 0);
    }
}
