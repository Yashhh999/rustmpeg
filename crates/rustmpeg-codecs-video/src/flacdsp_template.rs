//! FLAC channel-decorrelation DSP - literal port of
//! `libavcodec/flacdsp_template.c` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! The C file is a preprocessor template: `libavcodec/flacdsp.c` `#include`s
//! it four times (`SAMPLE_SIZE` 16/32 x `PLANAR` 0/1), instantiating the four
//! decorrelation kernels once per geometry - 16 functions, named exactly like
//! the C symbols (`FUNC(n) = AV_JOIN(n ## _, FSUF)`, `FSUF` = `16`/`16p`/
//! `32`/`32p`):
//!
//! | mode (C `ch_mode`) | packed 16 | planar 16 | packed 32 | planar 32 |
//! |---|---|---|---|---|
//! | 0 independent | [`flac_decorrelate_indep_c_16`] | [`flac_decorrelate_indep_c_16p`] | [`flac_decorrelate_indep_c_32`] | [`flac_decorrelate_indep_c_32p`] |
//! | 1 left/side | [`flac_decorrelate_ls_c_16`] | [`flac_decorrelate_ls_c_16p`] | [`flac_decorrelate_ls_c_32`] | [`flac_decorrelate_ls_c_32p`] |
//! | 2 right/side | [`flac_decorrelate_rs_c_16`] | [`flac_decorrelate_rs_c_16p`] | [`flac_decorrelate_rs_c_32`] | [`flac_decorrelate_rs_c_32p`] |
//! | 3 mid/side | [`flac_decorrelate_ms_c_16`] | [`flac_decorrelate_ms_c_16p`] | [`flac_decorrelate_ms_c_32`] | [`flac_decorrelate_ms_c_32p`] |
//!
//! These are the C fallbacks installed by `ff_flacdsp_init` into
//! `FLACDSPContext.decorrelate[ch_mode]`; the x86/ARM/RISC-V SIMD overrides
//! (`libavcodec/x86/flacdsp_init.c`, ...) are out of scope for this file and
//! live in `rustmpeg-simd`. The SIMD kernels are bit-exact with the C ones
//! for every valid input, so this scalar port is the oracle.
//!
//! # The C template model
//!
//! ```c
//! #if SAMPLE_SIZE == 32
//! #   define sample_type  int32_t
//! #else
//! #   define sample_type  int16_t
//! #endif
//! #if PLANAR
//! #   define FSUF   AV_JOIN(SAMPLE_SIZE, p)
//! #   define sample sample_type *
//! #   define OUT(n) n
//! #   define S(s, c, i) (s[c][i])
//! #else
//! #   define FSUF   SAMPLE_SIZE
//! #   define sample sample_type
//! #   define OUT(n) n[0]
//! #   define S(s, c, i) (*s++)
//! #endif
//! #define FUNC(n) AV_JOIN(n ## _, FSUF)
//! ```
//!
//! # Mapping onto Rust
//!
//! The crate is `#![forbid(unsafe_code)]`, so the C pointer soup is expressed
//! with slices while keeping the C semantics exactly:
//!
//! * `uint8_t **out` becomes `out: &mut [&mut [T]]` uniformly for all 16
//!   functions (`T` = `i16` for the 16-bit forms, `i32` for the 32-bit
//!   forms). For the planar (`*p`) variants `out[c]` is channel `c`'s sample
//!   plane (`S(s,c,i) = s[c][i]`). For the packed variants only `out[0]` is
//!   used: it is the single interleaved plane (`OUT(n) = n[0]`), and
//!   `S(s,c,i) = *s++` advances through it sequentially.
//! * `int32_t **in` becomes `input: &[&[i32]]`: the decoded i32 planes.
//! * The C `int channels`, `int len`, `int shift` become `i32`.
//!
//! All arithmetic is the C unsigned two's-complement arithmetic: every
//! operation the C code performs on an `unsigned` value uses `wrapping_*`.
//! The 16-bit stores truncate (`as i16`); the 32-bit stores are the full
//! wrapped u32 reinterpreted as i32. The byte order is the native machine
//! order (little-endian on every supported target), identical to the C
//! `int16_t*`/`int32_t*` stores through the `uint8_t*` planes.
//!
//! # Documented limits
//!
//! * `len <= 0` or `channels <= 0` is a no-op (the C loops do not execute).
//!   The port returns before touching `out`, so it is even a little more
//!   lenient than C: the packed C forms evaluate `out[0]` (the `OUT(n)`
//!   cast) even when `len == 0`, which is UB for an empty `out` array.
//! * `shift` outside `0..=31` is undefined in C. The port uses
//!   [`u32::wrapping_shl`], which masks the count to 5 bits - the x86 scalar
//!   `shl` / ARM `lsl` behaviour for a variable count. The C oracle only
//!   exercises the defined range `0..=31`: gcc exploits the UB for
//!   out-of-range counts (auto-vectorisation to SSE `pslld`, which *zeroes*
//!   for counts > 31, and constant-propagation of the count), so its output
//!   there is a compiler artifact, not an oracle. The masking convention is
//!   pinned by the Rust unit tests (`edge_cases_no_panic`).
//! * Out-of-bounds accesses are undefined in C; the Rust slices panic instead
//!   of reading garbage. Valid inputs (plane lengths >= the written region)
//!   behave identically.
//! * The left/right/mid-side kernels (`ls`/`rs`/`ms`) read `in[0]` and
//!   `in[1]` unconditionally and write exactly two samples per iteration;
//!   the C code ignores the `channels` argument for them. They are only
//!   meaningful for stereo (`channels == 2`), which is the sole call site
//!   (`FLAC_CHMODE_LEFT_SIDE`/`RIGHT_SIDE`/`MID_SIDE` are 2-channel modes).
//!   The port keeps `channels` in the signature for C ABI compatibility and
//!   ignores it, replicating the sequential `*s++` store order (position
//!   `2*i + c`, not `i*channels + c`) for the packed forms.
//! * `flacdsp.c`'s 33-bps path (`decorrelate_33bps` + `decorrelate[0]` for
//!   32-bps streams with decorrelation) is part of the decoder, not this
//!   template; only the plain `decorrelate[0]` indep kernel is exercised
//!   there.
//!
//! # Traps
//!
//! * **The mid-side `>> 1` is arithmetic.** `int b = in[1][i]; a -= b >> 1;`
//!   shifts the *signed* i32 right (floor division by 2, rounding toward
//!   -infinity), then converts to `unsigned` for the subtraction. Rust
//!   `i32 >> 1` is arithmetic, matching. Using a logical shift would break
//!   negative side channels.
//! * **`a -= b >> 1` wraps as u32.** `a` is `unsigned`; the signed `b >> 1`
//!   is converted to `unsigned` (mod 2^32) before the wrapping subtract.
//! * **`(a + b) << shift` in `ms`/`rs` is u32 addition.** `b` (signed i32 in
//!   `ms`, unsigned in `rs`) is converted to u32 and the sum wraps before the
//!   shift. The shift itself is a *32-bit* shift even for the 16-bit output
//!   forms: `(int)((unsigned)in[i][j] << shift)` is computed in u32 and only
//!   then truncated to `int16_t` on store.
//! * **Packed `indep` vs packed `ls`/`rs`/`ms` store order differs.** `indep`
//!   writes `channels` samples per outer iteration (`j*channels + i`);
//!   `ls`/`rs`/`ms` write exactly 2 per iteration (`2*i + c`) because the C
//!   macro is a post-increment `(*s++)`.
//! * **`ls`/`rs`/`ms` planar write only planes 0 and 1**, regardless of
//!   `channels`.
//! * The C harness and this port agree on the *memory layout* of the
//!   interleaved packed plane: sample `(j, c)` is at word `j*channels + c`
//!   for `indep`, word `2*j + c` for the stereo modes.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::similar_names
)]

/// `void flac_decorrelate_indep_c_16(uint8_t **out, int32_t **in,
/// int channels, int len, int shift)` - packed 16-bit independent.
///
/// C: `for (j) for (i) S(samples,i,j) = (int)((unsigned)in[i][j] << shift);`
/// with `OUT(n) = n[0]` and `S(s,c,i) = *s++`: `out[0]` is the interleaved
/// i16 plane, sample `(j, i)` at word `j*channels + i`.
pub fn flac_decorrelate_indep_c_16(
    out: &mut [&mut [i16]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    if len <= 0 || channels <= 0 {
        return;
    }
    let len = len as usize;
    let channels = channels as usize;
    let shift = shift as u32;
    for j in 0..len {
        for i in 0..channels {
            out[0][j * channels + i] = (input[i][j] as u32).wrapping_shl(shift) as i16;
        }
    }
}

/// `void flac_decorrelate_indep_c_16p(...)` - planar 16-bit independent.
///
/// C: `OUT(n) = n`, `S(s,c,i) = s[c][i]`: `out[c]` is channel `c`'s i16
/// plane, sample `j` at word `j`.
pub fn flac_decorrelate_indep_c_16p(
    out: &mut [&mut [i16]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    if len <= 0 || channels <= 0 {
        return;
    }
    let len = len as usize;
    let channels = channels as usize;
    let shift = shift as u32;
    for j in 0..len {
        for i in 0..channels {
            out[i][j] = (input[i][j] as u32).wrapping_shl(shift) as i16;
        }
    }
}

/// `void flac_decorrelate_indep_c_32(...)` - packed 32-bit independent.
pub fn flac_decorrelate_indep_c_32(
    out: &mut [&mut [i32]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    if len <= 0 || channels <= 0 {
        return;
    }
    let len = len as usize;
    let channels = channels as usize;
    let shift = shift as u32;
    for j in 0..len {
        for i in 0..channels {
            out[0][j * channels + i] = (input[i][j] as u32).wrapping_shl(shift) as i32;
        }
    }
}

/// `void flac_decorrelate_indep_c_32p(...)` - planar 32-bit independent.
pub fn flac_decorrelate_indep_c_32p(
    out: &mut [&mut [i32]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    if len <= 0 || channels <= 0 {
        return;
    }
    let len = len as usize;
    let channels = channels as usize;
    let shift = shift as u32;
    for j in 0..len {
        for i in 0..channels {
            out[i][j] = (input[i][j] as u32).wrapping_shl(shift) as i32;
        }
    }
}

/// `void flac_decorrelate_ls_c_16(...)` - packed 16-bit left/side.
///
/// C: `a = in[0][i]; b = in[1][i];` then `*s++ = a << shift;
/// *s++ = (a - b) << shift;` (u32 arithmetic, sequential stores at
/// `2*i + 0` / `2*i + 1`).
pub fn flac_decorrelate_ls_c_16(
    out: &mut [&mut [i16]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i] as u32;
        out[0][2 * i] = a.wrapping_shl(shift) as i16;
        out[0][2 * i + 1] = a.wrapping_sub(b).wrapping_shl(shift) as i16;
    }
}

/// `void flac_decorrelate_ls_c_16p(...)` - planar 16-bit left/side.
///
/// C: `s[0][i] = a << shift; s[1][i] = (a - b) << shift;`.
pub fn flac_decorrelate_ls_c_16p(
    out: &mut [&mut [i16]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i] as u32;
        out[0][i] = a.wrapping_shl(shift) as i16;
        out[1][i] = a.wrapping_sub(b).wrapping_shl(shift) as i16;
    }
}

/// `void flac_decorrelate_ls_c_32(...)` - packed 32-bit left/side.
pub fn flac_decorrelate_ls_c_32(
    out: &mut [&mut [i32]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i] as u32;
        out[0][2 * i] = a.wrapping_shl(shift) as i32;
        out[0][2 * i + 1] = a.wrapping_sub(b).wrapping_shl(shift) as i32;
    }
}

/// `void flac_decorrelate_ls_c_32p(...)` - planar 32-bit left/side.
pub fn flac_decorrelate_ls_c_32p(
    out: &mut [&mut [i32]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i] as u32;
        out[0][i] = a.wrapping_shl(shift) as i32;
        out[1][i] = a.wrapping_sub(b).wrapping_shl(shift) as i32;
    }
}

/// `void flac_decorrelate_rs_c_16(...)` - packed 16-bit right/side.
///
/// C: `a = in[0][i]; b = in[1][i];` then `*s++ = (a + b) << shift;
/// *s++ = b << shift;` (u32 arithmetic, sequential stores).
pub fn flac_decorrelate_rs_c_16(
    out: &mut [&mut [i16]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i] as u32;
        out[0][2 * i] = a.wrapping_add(b).wrapping_shl(shift) as i16;
        out[0][2 * i + 1] = b.wrapping_shl(shift) as i16;
    }
}

/// `void flac_decorrelate_rs_c_16p(...)` - planar 16-bit right/side.
///
/// C: `s[0][i] = (a + b) << shift; s[1][i] = b << shift;`.
pub fn flac_decorrelate_rs_c_16p(
    out: &mut [&mut [i16]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i] as u32;
        out[0][i] = a.wrapping_add(b).wrapping_shl(shift) as i16;
        out[1][i] = b.wrapping_shl(shift) as i16;
    }
}

/// `void flac_decorrelate_rs_c_32(...)` - packed 32-bit right/side.
pub fn flac_decorrelate_rs_c_32(
    out: &mut [&mut [i32]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i] as u32;
        out[0][2 * i] = a.wrapping_add(b).wrapping_shl(shift) as i32;
        out[0][2 * i + 1] = b.wrapping_shl(shift) as i32;
    }
}

/// `void flac_decorrelate_rs_c_32p(...)` - planar 32-bit right/side.
pub fn flac_decorrelate_rs_c_32p(
    out: &mut [&mut [i32]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i] as u32;
        out[0][i] = a.wrapping_add(b).wrapping_shl(shift) as i32;
        out[1][i] = b.wrapping_shl(shift) as i32;
    }
}

/// `void flac_decorrelate_ms_c_16(...)` - packed 16-bit mid/side.
///
/// C: `unsigned a = in[0][i]; int b = in[1][i]; a -= b >> 1;` then
/// `*s++ = (a + b) << shift; *s++ = a << shift;`. The `b >> 1` is an
/// *arithmetic* shift on the signed i32; `a -= ...` and `a + b` wrap as u32.
pub fn flac_decorrelate_ms_c_16(
    out: &mut [&mut [i16]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i];
        let a = a.wrapping_sub((b >> 1) as u32);
        out[0][2 * i] = a.wrapping_add(b as u32).wrapping_shl(shift) as i16;
        out[0][2 * i + 1] = a.wrapping_shl(shift) as i16;
    }
}

/// `void flac_decorrelate_ms_c_16p(...)` - planar 16-bit mid/side.
///
/// C: `s[0][i] = (a + b) << shift; s[1][i] = a << shift;`.
pub fn flac_decorrelate_ms_c_16p(
    out: &mut [&mut [i16]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i];
        let a = a.wrapping_sub((b >> 1) as u32);
        out[0][i] = a.wrapping_add(b as u32).wrapping_shl(shift) as i16;
        out[1][i] = a.wrapping_shl(shift) as i16;
    }
}

/// `void flac_decorrelate_ms_c_32(...)` - packed 32-bit mid/side.
pub fn flac_decorrelate_ms_c_32(
    out: &mut [&mut [i32]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i];
        let a = a.wrapping_sub((b >> 1) as u32);
        out[0][2 * i] = a.wrapping_add(b as u32).wrapping_shl(shift) as i32;
        out[0][2 * i + 1] = a.wrapping_shl(shift) as i32;
    }
}

/// `void flac_decorrelate_ms_c_32p(...)` - planar 32-bit mid/side.
pub fn flac_decorrelate_ms_c_32p(
    out: &mut [&mut [i32]],
    input: &[&[i32]],
    channels: i32,
    len: i32,
    shift: i32,
) {
    let _ = channels;
    if len <= 0 {
        return;
    }
    let len = len as usize;
    let shift = shift as u32;
    for i in 0..len {
        let a = input[0][i] as u32;
        let b = input[1][i];
        let a = a.wrapping_sub((b >> 1) as u32);
        out[0][i] = a.wrapping_add(b as u32).wrapping_shl(shift) as i32;
        out[1][i] = a.wrapping_shl(shift) as i32;
    }
}

#[cfg(test)]
mod tests {
    // The differential / edge-case tests below mirror the C harness's cast
    // and buffer idioms; the lints are inherent to a bit-exact port.
    #![allow(
        clippy::cast_lossless,
        clippy::needless_range_loop,
        clippy::too_many_lines,
        clippy::useless_vec
    )]

    use super::*;

    /// LCG shared with the C oracle harness (`harness.c`).
    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    /// Independent scalar reference for `indep`: compute the u32 shift in
    /// u64 (multiply by 2^s) and mask, instead of `wrapping_shl`.
    fn ref_indep(v: i32, shift: i32) -> u32 {
        let s = (shift as u32) & 31;
        ((v as u64).wrapping_mul(1u64 << s)) as u32
    }

    /// Independent scalar reference for `ls`/`rs`/`ms` in u64.
    fn ref_ls(a: i32, b: i32, shift: i32) -> (u32, u32) {
        let s = (shift as u32) & 31;
        let a = a as u64;
        let b = b as u64;
        (
            (a.wrapping_mul(1u64 << s)) as u32,
            (a.wrapping_sub(b).wrapping_mul(1u64 << s)) as u32,
        )
    }

    fn ref_rs(a: i32, b: i32, shift: i32) -> (u32, u32) {
        let s = (shift as u32) & 31;
        let a = a as u64;
        let b = b as u64;
        (
            (a.wrapping_add(b).wrapping_mul(1u64 << s)) as u32,
            (b.wrapping_mul(1u64 << s)) as u32,
        )
    }

    fn ref_ms(a: i32, b: i32, shift: i32) -> (u32, u32) {
        let s = (shift as u32) & 31;
        let a = a as u64;
        let b = b as i64;
        let a = a.wrapping_sub((b >> 1) as u64);
        (
            (a.wrapping_add(b as u64).wrapping_mul(1u64 << s)) as u32,
            (a.wrapping_mul(1u64 << s)) as u32,
        )
    }

    /// Build `channels` i32 planes of `len` samples from the shared LCG.
    fn make_input(channels: usize, len: usize, seed: u32) -> Vec<Vec<i32>> {
        let mut st = seed;
        (0..channels)
            .map(|_| {
                (0..len)
                    .map(|_| lcg(&mut st) as i32)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn input_refs(input: &[Vec<i32>]) -> Vec<&[i32]> {
        input.iter().map(Vec::as_slice).collect()
    }

    #[test]
    fn known_answer_vectors() {
        // Hand-verified against the gcc C harness (harness.c, RAW lines).
        //
        // indep_16: in = [0x75432777], shift 0 -> i16 0x2777 -> LE 77 27.
        let mut out = vec![vec![0i16; 1]];
        let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let input = vec![vec![0x7543_2777u32 as i32]];
        let iref = input_refs(&input);
        flac_decorrelate_indep_c_16(&mut refs, &iref, 1, 1, 0);
        assert_eq!(out[0][0].to_le_bytes(), [0x77, 0x27]);

        // ls_16: a = 0x05e7134b, b = 0x7d2dd02e, shift 0.
        //   out0 = a            -> i16 0x134b -> 4b 13
        //   out1 = (a - b) wrap -> i16 0x431d -> 1d 43
        let mut out = vec![vec![0i16; 2]];
        let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let input = vec![vec![0x05e7_134bu32 as i32], vec![0x7d2d_d02eu32 as i32]];
        let iref = input_refs(&input);
        flac_decorrelate_ls_c_16(&mut refs, &iref, 2, 1, 0);
        assert_eq!(out[0][0].to_le_bytes(), [0x4b, 0x13]);
        assert_eq!(out[0][1].to_le_bytes(), [0x1d, 0x43]);

        // rs_16: a = 0x36f1fb4f, b = 0xfb913062, shift 0.
        //   out0 = (a + b) wrap -> i16 0x2bb1 -> b1 2b
        //   out1 = b            -> i16 0x3062 -> 62 30
        let mut out = vec![vec![0i16; 2]];
        let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let input = vec![vec![0x36f1_fb4fu32 as i32], vec![0xfb91_3062u32 as i32]];
        let iref = input_refs(&input);
        flac_decorrelate_rs_c_16(&mut refs, &iref, 2, 1, 0);
        assert_eq!(out[0][0].to_le_bytes(), [0xb1, 0x2b]);
        assert_eq!(out[0][1].to_le_bytes(), [0x62, 0x30]);

        // ms_16: a = 0xcc57f023, b = 0x19ff1726, shift 0.
        //   b >> 1 = 0x0cff8b93; a -= -> 0xbf586490
        //   out0 = (a + b) wrap -> i16 0x7bb6 -> b6 7b
        //   out1 = a            -> i16 0x6490 -> 90 64
        let mut out = vec![vec![0i16; 2]];
        let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let input = vec![vec![0xcc57_f023u32 as i32], vec![0x19ff_1726u32 as i32]];
        let iref = input_refs(&input);
        flac_decorrelate_ms_c_16(&mut refs, &iref, 2, 1, 0);
        assert_eq!(out[0][0].to_le_bytes(), [0xb6, 0x7b]);
        assert_eq!(out[0][1].to_le_bytes(), [0x90, 0x64]);

        // ms with a NEGATIVE side channel: the >> 1 must be arithmetic.
        // a = 0, b = -3: b >> 1 = -2; a -= -2 -> a = 2; out0 = 2 + -3 = -1,
        // out1 = 2.  (A logical shift would give b>>1 = 0x7FFFFFFF and a
        // completely different result.)
        let mut out = vec![vec![0i16; 1]; 2];
        let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let input = vec![vec![0], vec![-3]];
        let iref = input_refs(&input);
        flac_decorrelate_ms_c_16p(&mut refs, &iref, 2, 1, 0);
        assert_eq!(out[0][0], -1);
        assert_eq!(out[1][0], 2);

        // 32-bit indep with shift 31: 0x80000000 << 31 wraps to 0.
        let mut out = vec![vec![0i32; 1]];
        let mut refs: Vec<&mut [i32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let input = vec![vec![i32::MIN]];
        let iref = input_refs(&input);
        flac_decorrelate_indep_c_32(&mut refs, &iref, 1, 1, 31);
        assert_eq!(out[0][0], 0);
    }

    #[test]
    fn decorrelate_matches_scalar_reference_all_modes() {
        let mut seed = 0x0BAD_F00Du32;
        for channels in [1usize, 2, 3, 4, 5, 6, 7, 8] {
            // ls/rs/ms read in[1] unconditionally: stereo-only in practice,
            // but the degenerate channels > 2 packed case is exercised too
            // (the C `*s++` stores 2 samples per iteration, not `channels`).
            let max_mode = if channels >= 2 { 4 } else { 1 };
            for mode in 0..max_mode {
                for len in [0usize, 1, 2, 3, 7, 16, 17, 33, 64] {
                    for shift in [0i32, 1, 2, 3, 7, 8, 15, 16, 24, 30, 31, 32, -1] {
                        let input = make_input(channels, len, seed);
                        seed = seed.wrapping_add(0x9E37_79B9);
                        let iref = input_refs(&input);
                        for planar in [false, true] {
                            for wide in [false, true] {
                                macro_rules! check {
                                    ($ty:ty, $indep:path, $ls:path, $rs:path, $ms:path) => {{
                                        // Expected buffer, filled from the
                                        // independent u64 scalar reference.
                                        let mut exp: Vec<Vec<$ty>> = if planar {
                                            vec![vec![0; len]; channels]
                                        } else {
                                            vec![vec![0; len * channels]]
                                        };
                                        match mode {
                                            0 => {
                                                for j in 0..len {
                                                    for c in 0..channels {
                                                        let v = ref_indep(input[c][j], shift) as $ty;
                                                        if planar {
                                                            exp[c][j] = v;
                                                        } else {
                                                            exp[0][j * channels + c] = v;
                                                        }
                                                    }
                                                }
                                            }
                                            1 => {
                                                for j in 0..len {
                                                    let (w0, w1) = ref_ls(input[0][j], input[1][j], shift);
                                                    if planar {
                                                        exp[0][j] = w0 as $ty;
                                                        exp[1][j] = w1 as $ty;
                                                    } else {
                                                        exp[0][2 * j] = w0 as $ty;
                                                        exp[0][2 * j + 1] = w1 as $ty;
                                                    }
                                                }
                                            }
                                            2 => {
                                                for j in 0..len {
                                                    let (w0, w1) = ref_rs(input[0][j], input[1][j], shift);
                                                    if planar {
                                                        exp[0][j] = w0 as $ty;
                                                        exp[1][j] = w1 as $ty;
                                                    } else {
                                                        exp[0][2 * j] = w0 as $ty;
                                                        exp[0][2 * j + 1] = w1 as $ty;
                                                    }
                                                }
                                            }
                                            _ => {
                                                for j in 0..len {
                                                    let (w0, w1) = ref_ms(input[0][j], input[1][j], shift);
                                                    if planar {
                                                        exp[0][j] = w0 as $ty;
                                                        exp[1][j] = w1 as $ty;
                                                    } else {
                                                        exp[0][2 * j] = w0 as $ty;
                                                        exp[0][2 * j + 1] = w1 as $ty;
                                                    }
                                                }
                                            }
                                        }
                                        let mut out: Vec<Vec<$ty>> = if planar {
                                            vec![vec![0; len]; channels]
                                        } else {
                                            vec![vec![0; len * channels]]
                                        };
                                        let mut refs: Vec<&mut [$ty]> =
                                            out.iter_mut().map(Vec::as_mut_slice).collect();
                                        match mode {
                                            0 => $indep(&mut refs, &iref, channels as i32, len as i32, shift),
                                            1 => $ls(&mut refs, &iref, channels as i32, len as i32, shift),
                                            2 => $rs(&mut refs, &iref, channels as i32, len as i32, shift),
                                            _ => $ms(&mut refs, &iref, channels as i32, len as i32, shift),
                                        }
                                        assert_eq!(
                                            out, exp,
                                            "planar={planar} wide={wide} ch={channels} mode={mode} len={len} shift={shift}"
                                        );
                                    }};
                                }
                                if wide {
                                    if planar {
                                        check!(i32, flac_decorrelate_indep_c_32p, flac_decorrelate_ls_c_32p, flac_decorrelate_rs_c_32p, flac_decorrelate_ms_c_32p);
                                    } else {
                                        check!(i32, flac_decorrelate_indep_c_32, flac_decorrelate_ls_c_32, flac_decorrelate_rs_c_32, flac_decorrelate_ms_c_32);
                                    }
                                } else if planar {
                                    check!(i16, flac_decorrelate_indep_c_16p, flac_decorrelate_ls_c_16p, flac_decorrelate_rs_c_16p, flac_decorrelate_ms_c_16p);
                                } else {
                                    check!(i16, flac_decorrelate_indep_c_16, flac_decorrelate_ls_c_16, flac_decorrelate_rs_c_16, flac_decorrelate_ms_c_16);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn edge_cases_no_panic() {
        let input = vec![vec![1i32, 2, 3], vec![4, 5, 6]];
        let iref = input_refs(&input);
        // len = 0 / channels = 0 are no-ops.
        let mut out = vec![vec![0i16; 3]];
        let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        flac_decorrelate_indep_c_16(&mut refs, &iref, 2, 0, 0);
        flac_decorrelate_indep_c_16(&mut refs, &iref, 0, 3, 0);
        flac_decorrelate_ls_c_16(&mut refs, &iref, 2, 0, 0);
        flac_decorrelate_ms_c_16p(&mut refs, &iref, 2, 0, 0);
        assert_eq!(out[0], [0, 0, 0]);
        // shift masking: 32 -> 0, 33 -> 1, -1 -> 31 (x86 shl count & 31).
        let mut out = vec![vec![0i16; 1]];
        let one = vec![vec![1i32]];
        let one_ref = input_refs(&one);
        {
            let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            flac_decorrelate_indep_c_16(&mut refs, &one_ref, 1, 1, 32);
        }
        assert_eq!(out[0][0], 1);
        {
            let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            flac_decorrelate_indep_c_16(&mut refs, &one_ref, 1, 1, 33);
        }
        assert_eq!(out[0][0], 2);
        {
            let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            flac_decorrelate_indep_c_16(&mut refs, &one_ref, 1, 1, -1);
        }
        // -1 masks to 31: 1u32 << 31 = 0x8000_0000, truncated to i16 = 0.
        assert_eq!(out[0][0], 0);
        {
            let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            flac_decorrelate_indep_c_16(&mut refs, &one_ref, 1, 1, 15);
        }
        // 1 << 15 = 0x8000 -> i16::MIN.
        assert_eq!(out[0][0], i16::MIN);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn oob_input_plane_panics() {
        // C reads in[1] unconditionally for ls; a single-plane input is UB
        // in C and a panic in Rust.
        let input = vec![vec![1i32, 2]];
        let iref = input_refs(&input);
        let mut out = vec![vec![0i16; 2]];
        let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        flac_decorrelate_ls_c_16(&mut refs, &iref, 2, 2, 0);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn oob_output_plane_panics() {
        let input = vec![vec![1i32, 2], vec![3, 4]];
        let iref = input_refs(&input);
        let mut out = vec![vec![0i16; 1]]; // too short for 2 samples
        let mut refs: Vec<&mut [i16]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        flac_decorrelate_indep_c_16p(&mut refs, &iref, 1, 2, 0);
    }
}
