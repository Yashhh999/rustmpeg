//! ProRes DSP kernels — clean-room port of FFmpeg `libavcodec/proresdsp.c`
//! (C reference) and `libavcodec/x86/proresdsp.asm` (SSE2 / AVX / AVX2),
//! release/9.1.
//!
//! # Kernels
//!
//! | C reference (`proresdsp.c`) | x86 asm (`proresdsp.asm`) | Rust port |
//! |---|---|---|
//! | `prores_idct_put_10_c` | `ff_prores_idct_put_10_sse2`, `ff_prores_idct_put_10_avx` | [`prores_idct_put_10_sse2`], [`prores_idct_put_10_avx2`] |
//! | `prores_idct_put_12_c` | `ff_prores_idct_put_12_avx2` | [`prores_idct_put_12_avx2`] |
//! | `prores_idct_put_bayer_12_c` | — (no x86 SIMD upstream) | scalar only |
//! | `ff_proresdsp_init` | `ff_proresdsp_init_x86` | [`ff_proresdsp_init`] |
//!
//! The C reference is the differential oracle; every SIMD kernel is tested
//! bit-exactly against it (see `tests/oracle_simd_prores.rs`).
//!
//! # Bit-exactness contract (the traps of these kernels)
//!
//! * **Dequantization** is a wrapping `int16_t` multiply (`block[i] *=
//!   qmat[i]`, `pmullw`).  The 16-bit ProRes RAW path instead computes
//!   `av_clip_int16(block[i] * (unsigned)qmat[i])`: a wrapping **32-bit**
//!   product clamped to `[-32768, 32767]`.
//! * **All IDCT intermediates are wrapping `u32`** (`SUINT` in the C macro).
//!   The scalar reference uses `wrapping_mul` / `wrapping_add` /
//!   `wrapping_sub` and reinterprets each sum as `i32` before the arithmetic
//!   shift, exactly like `(int)(a + b) >> SHIFT`.
//! * **Truncating stores.**  The C stores `(int)sum >> SHIFT` into
//!   `int16_t` (mod 2^16).  The upstream asm uses `packssdw` (saturating).
//!   This port uses a truncating pack (bias trick) so out-of-range
//!   coefficients match the C bit-for-bit; for in-range coefficients both
//!   agree.
//! * **Rounding placement.**  The C adds the row-pass rounding
//!   `1 << (ROW_SHIFT + extra_shift - 1)` to the 32-bit `a` terms; the asm
//!   folds it into a 16-bit `+1` on `row[0]` (`pw_1`) and the column-pass
//!   rounding into a 16-bit `+8200` (`pw_88`).  Those word biases wrap for
//!   `row[0] == 32767` (row pass) and `row[0] ∈ [24568, 24575]` (column
//!   pass) where the C does not.  This port adds the rounding as a 32-bit
//!   bias on the `a` terms (`16384` / `131072` for 10-bit, `32768` /
//!   `2 * 32767` for 12-bit) plus the C-faithful wrapping `+8192` on
//!   `block[i]` before the column pass — bit-exact with C for every input.
//! * **DC-only shortcut.**  `idctRowCondDC` splats `((row[0] + 1) >> 1) &
//!   0xffff` when `row[1..7]` are all zero.  For 10-bit this equals the full
//!   butterfly (`W4 == 16384`), so the SIMD kernels may skip it; for 12-bit
//!   (`W4 == 32767`) it differs and the AVX2 kernel implements it with a
//!   per-lane mask.  The scalar reference always implements it.
//! * **Transpose.**  The upstream asm consumes a *transposed* coefficient
//!   block: `ff_proresdsp_init_x86` sets `FF_IDCT_PERM_TRANSPOSE` and the
//!   decoder permutes the scan/qmat.  This port takes a normal-order block
//!   (like the C reference) and transposes up front, so [`ff_proresdsp_init`]
//!   always reports `FF_IDCT_PERM_NONE`.
//! * **16-bit ProRes RAW (bayer).**  `prores_idct_bayer_16` has no DC
//!   shortcut (`IN_IDCT_DEPTH == 32`), no `+8192` column bias, 32-bit
//!   intermediates and 32-bit stores; the linearization curve is applied by
//!   [`put_pixel_bayer_lin_curve_12`] (8 control points, even output columns
//!   only, row stride `2 * linesize` elements — see the caller convention in
//!   `libavcodec/prores_raw.c`).
//! * **Alignment.**  All loads/stores are unaligned (`movu` semantics); the
//!   asm's `mova` alignment assumptions are not required.
//! * **`block` after the call.**  The scalar path leaves the C-transformed
//!   block in `block` (it is modified in place, like the C).  The SIMD paths
//!   only *read* `block`; like the upstream asm (which leaves intermediates)
//!   the post-call contents are unspecified.  Callers must not rely on them
//!   (the ProRes decoder clears every block before use).
//!
//! # References
//!
//! * `libavcodec/proresdsp.c`, `libavcodec/simple_idct_template.c`,
//!   `libavcodec/bit_depth_template.c`
//! * `libavcodec/x86/proresdsp.asm`,
//!   `libavcodec/x86/simple_idct10_template.asm`,
//!   `libavcodec/x86/simple_idct10.asm`, `libavcodec/x86/proresdsp_init.c`
//! * `libavcodec/prores_raw.c` (bayer caller convention)

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Bit-depth-independent IDCT constants (`W1..W7` of
/// `simple_idct_template.c`).
#[derive(Clone, Copy)]
struct IdctConsts {
    w1: i32,
    w2: i32,
    w3: i32,
    w4: i32,
    w5: i32,
    w6: i32,
    w7: i32,
}

/// `BIT_DEPTH 10` / `BIT_DEPTH 16` constants (note `W3 = 19265`).
const C10: IdctConsts = IdctConsts {
    w1: 22725,
    w2: 21407,
    w3: 19265,
    w4: 16384,
    w5: 12873,
    w6: 8867,
    w7: 4520,
};

/// `BIT_DEPTH 12` constants.
const C12: IdctConsts = IdctConsts {
    w1: 45451,
    w2: 42813,
    w3: 38531,
    w4: 32767,
    w5: 25746,
    w6: 17734,
    w7: 9041,
};

/// C `MUL(a, b)` / `MAC(a, b, c)`: the wrapping 32-bit product of the
/// sign-extended operands, `(SUINT)(a) * (b)`.  The `(int)` cast in `MUL`
/// is a bitwise no-op.
#[inline]
fn suint_mul(a: i32, b: i32) -> u32 {
    (a as u32).wrapping_mul(b as u32)
}

// ---------------------------------------------------------------------------
// Scalar C reference — 1D passes
// ---------------------------------------------------------------------------

/// `idctRowCondDC_extrashift` / `idctRowCondDC` (16-bit input/output).
///
/// `row_shift` is `ROW_SHIFT`, `dc_shift` is `DC_SHIFT`, `extra_shift` is
/// the extra row shift (2 for 10-bit ProRes, 0 for 12-bit).  `dc_shortcut`
/// enables the `HAVE_FAST_64BIT` DC-only splat (always on for ProRes).
#[inline]
fn idct_row_i16(
    row: &mut [i16],
    c: IdctConsts,
    row_shift: u32,
    dc_shift: i32,
    extra_shift: i32,
    dc_shortcut: bool,
) {
    debug_assert!(row.len() >= 8);
    if dc_shortcut && row[1..8].iter().all(|&v| v == 0) {
        // DC-only shortcut (HAVE_FAST_64BIT branch of the C macro).
        let temp = if dc_shift - extra_shift >= 0 {
            (row[0] as i32).wrapping_mul(1 << (dc_shift - extra_shift)) & 0xffff
        } else {
            let shift = extra_shift - dc_shift;
            ((row[0] as i32 + (1 << (shift - 1))) >> shift) & 0xffff
        };
        let t = temp as u16 as i16;
        row[..8].fill(t);
        return;
    }

    let r = [
        row[0] as i32,
        row[1] as i32,
        row[2] as i32,
        row[3] as i32,
        row[4] as i32,
        row[5] as i32,
        row[6] as i32,
        row[7] as i32,
    ];
    let total_shift = (row_shift as i32 + extra_shift) as u32;
    let round = 1u32 << (total_shift - 1);
    let mut a0 = suint_mul(c.w4, r[0]).wrapping_add(round);
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    let w2r2 = suint_mul(c.w2, r[2]);
    let w6r2 = suint_mul(c.w6, r[2]);
    a0 = a0.wrapping_add(w2r2);
    a1 = a1.wrapping_add(w6r2);
    a2 = a2.wrapping_sub(w6r2);
    a3 = a3.wrapping_sub(w2r2);
    // The C guards the even/odd tail terms behind `if (row[4..7] != 0)`;
    // adding zero terms is the identity in wrapping arithmetic, so compute
    // them unconditionally.
    let w4r4 = suint_mul(c.w4, r[4]);
    let w6r6 = suint_mul(c.w6, r[6]);
    let w2r6 = suint_mul(c.w2, r[6]);
    a0 = a0.wrapping_add(w4r4).wrapping_add(w6r6);
    a1 = a1.wrapping_sub(w4r4).wrapping_sub(w2r6);
    a2 = a2.wrapping_sub(w4r4).wrapping_add(w2r6);
    a3 = a3.wrapping_add(w4r4).wrapping_sub(w6r6);
    let mut b0 = suint_mul(c.w1, r[1]);
    let mut b1 = suint_mul(c.w3, r[1]);
    let mut b2 = suint_mul(c.w5, r[1]);
    let mut b3 = suint_mul(c.w7, r[1]);
    b0 = b0.wrapping_add(suint_mul(c.w3, r[3]));
    b1 = b1.wrapping_sub(suint_mul(c.w7, r[3]));
    b2 = b2.wrapping_sub(suint_mul(c.w1, r[3]));
    b3 = b3.wrapping_sub(suint_mul(c.w5, r[3]));
    b0 = b0
        .wrapping_add(suint_mul(c.w5, r[5]))
        .wrapping_add(suint_mul(c.w7, r[7]));
    b1 = b1
        .wrapping_sub(suint_mul(c.w1, r[5]))
        .wrapping_sub(suint_mul(c.w5, r[7]));
    b2 = b2
        .wrapping_add(suint_mul(c.w7, r[5]))
        .wrapping_add(suint_mul(c.w3, r[7]));
    b3 = b3
        .wrapping_add(suint_mul(c.w3, r[5]))
        .wrapping_sub(suint_mul(c.w1, r[7]));

    let sh = total_shift;
    row[0] = (a0.wrapping_add(b0) as i32 >> sh) as i16;
    row[7] = (a0.wrapping_sub(b0) as i32 >> sh) as i16;
    row[1] = (a1.wrapping_add(b1) as i32 >> sh) as i16;
    row[6] = (a1.wrapping_sub(b1) as i32 >> sh) as i16;
    row[2] = (a2.wrapping_add(b2) as i32 >> sh) as i16;
    row[5] = (a2.wrapping_sub(b2) as i32 >> sh) as i16;
    row[3] = (a3.wrapping_add(b3) as i32 >> sh) as i16;
    row[4] = (a3.wrapping_sub(b3) as i32 >> sh) as i16;
}

/// `idctSparseCol_extrashift` / `idctSparseCol` (16-bit input/output).
///
/// `col[k]` is `col[8*k]`; `col_shift` is `COL_SHIFT` and `col_bias` is
/// `(1 << (COL_SHIFT - 1)) / W4` (8 for 10-bit, 2 for 12-bit), added inside
/// the W4 multiply exactly like the C.
#[inline]
fn idct_col_i16(col: &mut [i16], c: IdctConsts, col_shift: u32, col_bias: i32) {
    debug_assert!(col.len() >= 57);
    let v = [
        col[0] as i32,
        col[8] as i32,
        col[16] as i32,
        col[24] as i32,
        col[32] as i32,
        col[40] as i32,
        col[48] as i32,
        col[56] as i32,
    ];
    let mut a0 = suint_mul(c.w4, v[0].wrapping_add(col_bias));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    let w2v2 = suint_mul(c.w2, v[2]);
    let w6v2 = suint_mul(c.w6, v[2]);
    a0 = a0.wrapping_add(w2v2);
    a1 = a1.wrapping_add(w6v2);
    a2 = a2.wrapping_sub(w6v2);
    a3 = a3.wrapping_sub(w2v2);
    // `if (col[8*k])` guards in the C are identities in wrapping arithmetic.
    let w4v4 = suint_mul(c.w4, v[4]);
    let w6v6 = suint_mul(c.w6, v[6]);
    let w2v6 = suint_mul(c.w2, v[6]);
    a0 = a0.wrapping_add(w4v4).wrapping_add(w6v6);
    a1 = a1.wrapping_sub(w4v4).wrapping_sub(w2v6);
    a2 = a2.wrapping_sub(w4v4).wrapping_add(w2v6);
    a3 = a3.wrapping_add(w4v4).wrapping_sub(w6v6);
    let mut b0 = suint_mul(c.w1, v[1]);
    let mut b1 = suint_mul(c.w3, v[1]);
    let mut b2 = suint_mul(c.w5, v[1]);
    let mut b3 = suint_mul(c.w7, v[1]);
    b0 = b0.wrapping_add(suint_mul(c.w3, v[3]));
    b1 = b1.wrapping_sub(suint_mul(c.w7, v[3]));
    b2 = b2.wrapping_sub(suint_mul(c.w1, v[3]));
    b3 = b3.wrapping_sub(suint_mul(c.w5, v[3]));
    b0 = b0
        .wrapping_add(suint_mul(c.w5, v[5]))
        .wrapping_add(suint_mul(c.w7, v[7]));
    b1 = b1
        .wrapping_sub(suint_mul(c.w1, v[5]))
        .wrapping_sub(suint_mul(c.w5, v[7]));
    b2 = b2
        .wrapping_add(suint_mul(c.w7, v[5]))
        .wrapping_add(suint_mul(c.w3, v[7]));
    b3 = b3
        .wrapping_add(suint_mul(c.w3, v[5]))
        .wrapping_sub(suint_mul(c.w1, v[7]));

    col[0] = (a0.wrapping_add(b0) as i32 >> col_shift) as i16;
    col[8] = (a1.wrapping_add(b1) as i32 >> col_shift) as i16;
    col[16] = (a2.wrapping_add(b2) as i32 >> col_shift) as i16;
    col[24] = (a3.wrapping_add(b3) as i32 >> col_shift) as i16;
    col[32] = (a3.wrapping_sub(b3) as i32 >> col_shift) as i16;
    col[40] = (a2.wrapping_sub(b2) as i32 >> col_shift) as i16;
    col[48] = (a1.wrapping_sub(b1) as i32 >> col_shift) as i16;
    col[56] = (a0.wrapping_sub(b0) as i32 >> col_shift) as i16;
}

/// `idctRowCondDC_int32_16bit` — 32-bit ProRes RAW row pass.  No DC
/// shortcut (`IN_IDCT_DEPTH == 32`), 32-bit stores.
#[inline]
fn idct_row_i32(row: &mut [i32], c: IdctConsts, row_shift: u32) {
    debug_assert!(row.len() >= 8);
    let r = [
        row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7],
    ];
    let round = 1u32 << (row_shift - 1);
    let mut a0 = suint_mul(c.w4, r[0]).wrapping_add(round);
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    let w2r2 = suint_mul(c.w2, r[2]);
    let w6r2 = suint_mul(c.w6, r[2]);
    a0 = a0.wrapping_add(w2r2);
    a1 = a1.wrapping_add(w6r2);
    a2 = a2.wrapping_sub(w6r2);
    a3 = a3.wrapping_sub(w2r2);
    let w4r4 = suint_mul(c.w4, r[4]);
    let w6r6 = suint_mul(c.w6, r[6]);
    let w2r6 = suint_mul(c.w2, r[6]);
    a0 = a0.wrapping_add(w4r4).wrapping_add(w6r6);
    a1 = a1.wrapping_sub(w4r4).wrapping_sub(w2r6);
    a2 = a2.wrapping_sub(w4r4).wrapping_add(w2r6);
    a3 = a3.wrapping_add(w4r4).wrapping_sub(w6r6);
    let mut b0 = suint_mul(c.w1, r[1]);
    let mut b1 = suint_mul(c.w3, r[1]);
    let mut b2 = suint_mul(c.w5, r[1]);
    let mut b3 = suint_mul(c.w7, r[1]);
    b0 = b0.wrapping_add(suint_mul(c.w3, r[3]));
    b1 = b1.wrapping_sub(suint_mul(c.w7, r[3]));
    b2 = b2.wrapping_sub(suint_mul(c.w1, r[3]));
    b3 = b3.wrapping_sub(suint_mul(c.w5, r[3]));
    b0 = b0
        .wrapping_add(suint_mul(c.w5, r[5]))
        .wrapping_add(suint_mul(c.w7, r[7]));
    b1 = b1
        .wrapping_sub(suint_mul(c.w1, r[5]))
        .wrapping_sub(suint_mul(c.w5, r[7]));
    b2 = b2
        .wrapping_add(suint_mul(c.w7, r[5]))
        .wrapping_add(suint_mul(c.w3, r[7]));
    b3 = b3
        .wrapping_add(suint_mul(c.w3, r[5]))
        .wrapping_sub(suint_mul(c.w1, r[7]));

    row[0] = a0.wrapping_add(b0) as i32 >> row_shift;
    row[7] = a0.wrapping_sub(b0) as i32 >> row_shift;
    row[1] = a1.wrapping_add(b1) as i32 >> row_shift;
    row[6] = a1.wrapping_sub(b1) as i32 >> row_shift;
    row[2] = a2.wrapping_add(b2) as i32 >> row_shift;
    row[5] = a2.wrapping_sub(b2) as i32 >> row_shift;
    row[3] = a3.wrapping_add(b3) as i32 >> row_shift;
    row[4] = a3.wrapping_sub(b3) as i32 >> row_shift;
}

/// `idctSparseCol_int32_16bit` — 32-bit ProRes RAW column pass.  No
/// `+8192` bias; `col_bias` is `(1 << (COL_SHIFT - 1)) / W4` (1).
#[inline]
fn idct_col_i32(col: &mut [i32], c: IdctConsts, col_shift: u32, col_bias: i32) {
    debug_assert!(col.len() >= 57);
    let v = [
        col[0], col[8], col[16], col[24], col[32], col[40], col[48], col[56],
    ];
    let mut a0 = suint_mul(c.w4, v[0].wrapping_add(col_bias));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    let w2v2 = suint_mul(c.w2, v[2]);
    let w6v2 = suint_mul(c.w6, v[2]);
    a0 = a0.wrapping_add(w2v2);
    a1 = a1.wrapping_add(w6v2);
    a2 = a2.wrapping_sub(w6v2);
    a3 = a3.wrapping_sub(w2v2);
    let w4v4 = suint_mul(c.w4, v[4]);
    let w6v6 = suint_mul(c.w6, v[6]);
    let w2v6 = suint_mul(c.w2, v[6]);
    a0 = a0.wrapping_add(w4v4).wrapping_add(w6v6);
    a1 = a1.wrapping_sub(w4v4).wrapping_sub(w2v6);
    a2 = a2.wrapping_sub(w4v4).wrapping_add(w2v6);
    a3 = a3.wrapping_add(w4v4).wrapping_sub(w6v6);
    let mut b0 = suint_mul(c.w1, v[1]);
    let mut b1 = suint_mul(c.w3, v[1]);
    let mut b2 = suint_mul(c.w5, v[1]);
    let mut b3 = suint_mul(c.w7, v[1]);
    b0 = b0.wrapping_add(suint_mul(c.w3, v[3]));
    b1 = b1.wrapping_sub(suint_mul(c.w7, v[3]));
    b2 = b2.wrapping_sub(suint_mul(c.w1, v[3]));
    b3 = b3.wrapping_sub(suint_mul(c.w5, v[3]));
    b0 = b0
        .wrapping_add(suint_mul(c.w5, v[5]))
        .wrapping_add(suint_mul(c.w7, v[7]));
    b1 = b1
        .wrapping_sub(suint_mul(c.w1, v[5]))
        .wrapping_sub(suint_mul(c.w5, v[7]));
    b2 = b2
        .wrapping_add(suint_mul(c.w7, v[5]))
        .wrapping_add(suint_mul(c.w3, v[7]));
    b3 = b3
        .wrapping_add(suint_mul(c.w3, v[5]))
        .wrapping_sub(suint_mul(c.w1, v[7]));

    col[0] = a0.wrapping_add(b0) as i32 >> col_shift;
    col[8] = a1.wrapping_add(b1) as i32 >> col_shift;
    col[16] = a2.wrapping_add(b2) as i32 >> col_shift;
    col[24] = a3.wrapping_add(b3) as i32 >> col_shift;
    col[32] = a3.wrapping_sub(b3) as i32 >> col_shift;
    col[40] = a2.wrapping_sub(b2) as i32 >> col_shift;
    col[48] = a1.wrapping_sub(b1) as i32 >> col_shift;
    col[56] = a0.wrapping_sub(b0) as i32 >> col_shift;
}

// ---------------------------------------------------------------------------
// Scalar C reference — public kernels
// ---------------------------------------------------------------------------

/// `prores_idct_10` — 10-bit ProRes iDCT (dequant + row/column passes),
/// in place on `block`.
pub fn prores_idct_10(block: &mut [i16], qmat: &[i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(qmat.len() >= 64);
    for i in 0..64 {
        block[i] = block[i].wrapping_mul(qmat[i]);
    }
    for i in 0..8 {
        idct_row_i16(&mut block[i * 8..], C10, 13, 1, 2, true);
    }
    for i in 0..8 {
        block[i] = block[i].wrapping_add(8192);
        idct_col_i16(&mut block[i..], C10, 18, 8);
    }
}

/// `prores_idct_12` — 12-bit ProRes iDCT, in place on `block`.
pub fn prores_idct_12(block: &mut [i16], qmat: &[i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(qmat.len() >= 64);
    for i in 0..64 {
        block[i] = block[i].wrapping_mul(qmat[i]);
    }
    for i in 0..8 {
        idct_row_i16(&mut block[i * 8..], C12, 16, -1, 0, true);
    }
    for i in 0..8 {
        block[i] = block[i].wrapping_add(8192);
        idct_col_i16(&mut block[i..], C12, 17, 2);
    }
}

/// `prores_idct_bayer_16` — 16-bit ProRes RAW iDCT (32-bit coefficients),
/// in place on `block`.
pub fn prores_idct_bayer_16(block: &mut [i32], qmat: &[i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(qmat.len() >= 64);
    for i in 0..64 {
        // av_clip_int16(block[i] * (unsigned)qmat[i])
        let p = (block[i] as u32).wrapping_mul(qmat[i] as u32) as i32;
        block[i] = p.clamp(-32768, 32767);
    }
    for i in 0..8 {
        idct_row_i32(&mut block[i * 8..], C10, 13);
    }
    for i in 0..8 {
        idct_col_i32(&mut block[i..], C10, 15, 1);
    }
}

/// `put_pixels_10` — clip the 64 transformed coefficients to `[4, 1019]`
/// and store 8 rows of 8 `u16` (element stride `linesize`).
pub fn put_pixels_10(dst: &mut [u16], linesize: usize, block: &[i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * linesize + 8);
    for y in 0..8 {
        for x in 0..8 {
            dst[y * linesize + x] = (block[(y << 3) + x] as i32).clamp(4, 1019) as u16;
        }
    }
}

/// `put_pixels_12` — clip to `[4, 4091]` and store.
pub fn put_pixels_12(dst: &mut [u16], linesize: usize, block: &[i16]) {
    debug_assert!(block.len() >= 64);
    debug_assert!(dst.len() >= 7 * linesize + 8);
    for y in 0..8 {
        for x in 0..8 {
            dst[y * linesize + x] = (block[(y << 3) + x] as i32).clamp(4, 4091) as u16;
        }
    }
}

/// `put_pixel_bayer_lin_curve_12` — apply the 8-point combined
/// linearization curve (inverse transfer function + encoder shaping).
///
/// Writes `dst[x * 2]` for `x` in `0..8` (even output columns only) on each
/// of 8 rows with element stride `linesize`; odd columns are untouched.
pub fn put_pixel_bayer_lin_curve_12(
    dst: &mut [u16],
    linesize: usize,
    block: &[i32],
    lin_curve: &[u16],
) {
    debug_assert!(block.len() >= 64);
    debug_assert!(lin_curve.len() >= 8);
    debug_assert!(dst.len() >= 7 * linesize + 15);
    for y in 0..8 {
        for x in 0..8 {
            let u = block[(y << 3) + x].wrapping_add(32768).clamp(0, 65535) as u32;
            let seg = (u >> 13) as usize;
            let frac = u & 0x1FFF;
            let cp0 = lin_curve[seg] as u32;
            let cp1 = if seg < 7 {
                lin_curve[seg + 1] as u32
            } else {
                0
            };
            let d = cp1.wrapping_sub(cp0) & 0xFFFF;
            let o = cp0
                .wrapping_mul(8192)
                .wrapping_add(d.wrapping_mul(frac))
                .wrapping_add(4096)
                >> 13;
            dst[y * linesize + x * 2] = o.min(0xFFFF) as u16;
        }
    }
}

// ---------------------------------------------------------------------------
// Scalar C reference — idct_put entry points (C signatures)
// ---------------------------------------------------------------------------

/// `prores_idct_put_10_c`.  `linesize` is in **bytes** (the C `ptrdiff_t`
/// contract); the element stride is `linesize >> 1`.
pub fn prores_idct_put_10_scalar(
    out: &mut [u16],
    linesize: isize,
    block: &mut [i16],
    qmat: &[i16],
) {
    debug_assert!(linesize >= 0);
    let stride = (linesize >> 1) as usize;
    prores_idct_10(block, qmat);
    put_pixels_10(out, stride, block);
}

/// `prores_idct_put_12_c`.  `linesize` is in **bytes**; element stride is
/// `linesize >> 1`.
pub fn prores_idct_put_12_scalar(
    out: &mut [u16],
    linesize: isize,
    block: &mut [i16],
    qmat: &[i16],
) {
    debug_assert!(linesize >= 0);
    let stride = (linesize >> 1) as usize;
    prores_idct_12(block, qmat);
    put_pixels_12(out, stride, block);
}

/// `prores_idct_put_bayer_12_c`.  `linesize` is the destination **u16
/// element** stride (the ProRes RAW decoder passes `frame->linesize[0] >>
/// 1`); rows advance by `2 * linesize` elements and only even column
/// indices are written, mirroring the C `linesize << 1`.
pub fn prores_idct_put_bayer_12_scalar(
    out: &mut [u16],
    linesize: isize,
    block: &mut [i32],
    qmat: &[i16],
    lin_curve: &[u16],
) {
    debug_assert!(linesize >= 0);
    let stride = linesize.wrapping_shl(1) as usize;
    prores_idct_bayer_16(block, qmat);
    put_pixel_bayer_lin_curve_12(out, stride, block, lin_curve);
}

// ---------------------------------------------------------------------------
// Runtime dispatch
// ---------------------------------------------------------------------------

/// `prores_idct_put_10` — AVX2 → SSE2 → scalar C reference.
#[inline]
pub fn prores_idct_put_10(out: &mut [u16], linesize: isize, block: &mut [i16], qmat: &[i16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() {
            // SAFETY: AVX2 verified by the runtime check.
            unsafe {
                return prores_idct_put_10_avx2(out, linesize, block, qmat);
            }
        }
        if crate::dispatch::has_sse2() {
            // SAFETY: SSE2 verified by the runtime check.
            unsafe {
                return prores_idct_put_10_sse2(out, linesize, block, qmat);
            }
        }
    }
    prores_idct_put_10_scalar(out, linesize, block, qmat)
}

/// `prores_idct_put_12` — AVX2 → scalar C reference.
#[inline]
pub fn prores_idct_put_12(out: &mut [u16], linesize: isize, block: &mut [i16], qmat: &[i16]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_avx2() {
            // SAFETY: AVX2 verified by the runtime check.
            unsafe {
                return prores_idct_put_12_avx2(out, linesize, block, qmat);
            }
        }
    }
    prores_idct_put_12_scalar(out, linesize, block, qmat)
}

/// `prores_idct_put_bayer_12` — scalar only (no x86 SIMD upstream).
#[inline]
pub fn prores_idct_put_bayer_12(
    out: &mut [u16],
    linesize: isize,
    block: &mut [i32],
    qmat: &[i16],
    lin_curve: &[u16],
) {
    prores_idct_put_bayer_12_scalar(out, linesize, block, qmat, lin_curve)
}

// ---------------------------------------------------------------------------
// x86-64 SIMD kernels
// ---------------------------------------------------------------------------

/// Truncating `i32 -> i16` pack of two 4-lane vectors (C cast semantics,
/// NOT the asm's saturating `packssdw`).
///
/// `(x & 0xFFFF) - 0x8000` always fits in `i16`, so `packssdw` cannot
/// saturate; the final sign-bit xor restores the low 16 bits.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn pack_trunc_sse2(
    lo: core::arch::x86_64::__m128i,
    hi: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 register ops only.
    unsafe {
        let mask = _mm_set1_epi32(0xFFFF);
        let bias = _mm_set1_epi32(-32768);
        let a = _mm_add_epi32(_mm_and_si128(lo, mask), bias);
        let b = _mm_add_epi32(_mm_and_si128(hi, mask), bias);
        let p = _mm_packs_epi32(a, b);
        _mm_xor_si128(p, _mm_set1_epi16(-32768))
    }
}

/// 8x8 transpose of `i16` rows (`m[r]` = row r → return[c]` = column c).
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn transpose8x8_sse2(
    m: [core::arch::x86_64::__m128i; 8],
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 register ops only (unpacklo/hi epi16/epi32/epi64).
    unsafe {
        let t0 = _mm_unpacklo_epi16(m[0], m[1]);
        let t1 = _mm_unpackhi_epi16(m[0], m[1]);
        let t2 = _mm_unpacklo_epi16(m[2], m[3]);
        let t3 = _mm_unpackhi_epi16(m[2], m[3]);
        let t4 = _mm_unpacklo_epi16(m[4], m[5]);
        let t5 = _mm_unpackhi_epi16(m[4], m[5]);
        let t6 = _mm_unpacklo_epi16(m[6], m[7]);
        let t7 = _mm_unpackhi_epi16(m[6], m[7]);
        let u0 = _mm_unpacklo_epi32(t0, t2);
        let u1 = _mm_unpackhi_epi32(t0, t2);
        let u2 = _mm_unpacklo_epi32(t1, t3);
        let u3 = _mm_unpackhi_epi32(t1, t3);
        let u4 = _mm_unpacklo_epi32(t4, t6);
        let u5 = _mm_unpackhi_epi32(t4, t6);
        let u6 = _mm_unpacklo_epi32(t5, t7);
        let u7 = _mm_unpackhi_epi32(t5, t7);
        [
            _mm_unpacklo_epi64(u0, u4),
            _mm_unpackhi_epi64(u0, u4),
            _mm_unpacklo_epi64(u1, u5),
            _mm_unpackhi_epi64(u1, u5),
            _mm_unpacklo_epi64(u2, u6),
            _mm_unpackhi_epi64(u2, u6),
            _mm_unpacklo_epi64(u3, u7),
            _mm_unpackhi_epi64(u3, u7),
        ]
    }
}

/// Load 8 rows of 8 coefficients and dequantize with a wrapping `i16`
/// multiply (`pmullw`), matching C `block[i] *= qmat[i]`.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn load_dequant_sse2(block: &[i16], qmat: &[i16]) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: unaligned loads; caller guarantees 64 elements each.
    unsafe {
        let mut rows = [_mm_setzero_si128(); 8];
        for (r, row) in rows.iter_mut().enumerate() {
            let b = _mm_loadu_si128(block.as_ptr().add(r * 8) as *const __m128i);
            let q = _mm_loadu_si128(qmat.as_ptr().add(r * 8) as *const __m128i);
            *row = _mm_mullo_epi16(b, q);
        }
        rows
    }
}

/// Sign-extend 8 `i16` rows to 8 `i32` rows (AVX2 `vpmovsxwd`).
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn sign_extend_rows_avx2(
    rows: [core::arch::x86_64::__m128i; 8],
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 register op; inlined into AVX2 callers only.
    unsafe {
        let mut out = [_mm256_setzero_si256(); 8];
        for r in 0..8 {
            out[r] = _mm256_cvtepi16_epi32(rows[r]);
        }
        out
    }
}

/// Truncating pack of one 8-lane `i32` vector to 8 `i16`.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn pack_trunc_avx2(v: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 register ops; inlined into AVX2 callers only.
    unsafe {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        pack_trunc_sse2(lo, hi)
    }
}

/// SSE2 1D IDCT butterfly (port of `IDCT_1D` from
/// `simple_idct10_template.asm`), 10-bit constants.
///
/// `rows[r]` holds coefficient `r` of each of the 8 columns; the transform
/// is applied column-wise (the asm's interleaved `pmaddwd` layout).
/// `a_round` is added to the four even (`a`) terms — this is the C row/column
/// rounding, placed in 32 bits so it never wraps at 16 bits (see module
/// docs).  `SHIFT` is the final arithmetic shift.  Returns the 8 output
/// rows as `i16`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn butterfly_sse2<const SHIFT: i32>(
    rows: [core::arch::x86_64::__m128i; 8],
    a_round: core::arch::x86_64::__m128i,
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 register ops only; inlined into SSE2/AVX2 callers.
    unsafe {
        // pmaddwd constant pairs (W_lo, W_hi), the `_hi` set of
        // simple_idct10.asm: W1..W7 = 22725 21407 19265 16384 12873 8867 4520.
        let w4_plus_w2 = _mm_setr_epi16(16384, 21407, 16384, 21407, 16384, 21407, 16384, 21407);
        let w4_min_w2 = _mm_setr_epi16(16384, -21407, 16384, -21407, 16384, -21407, 16384, -21407);
        let w4_plus_w6 = _mm_setr_epi16(16384, 8867, 16384, 8867, 16384, 8867, 16384, 8867);
        let w4_min_w6 = _mm_setr_epi16(16384, -8867, 16384, -8867, 16384, -8867, 16384, -8867);
        let w1_plus_w3 = _mm_setr_epi16(22725, 19265, 22725, 19265, 22725, 19265, 22725, 19265);
        let w3_min_w1 = _mm_setr_epi16(19265, -22725, 19265, -22725, 19265, -22725, 19265, -22725);
        let w7_plus_w3 = _mm_setr_epi16(4520, 19265, 4520, 19265, 4520, 19265, 4520, 19265);
        let w3_min_w7 = _mm_setr_epi16(19265, -4520, 19265, -4520, 19265, -4520, 19265, -4520);
        let w1_plus_w5 = _mm_setr_epi16(22725, 12873, 22725, 12873, 22725, 12873, 22725, 12873);
        let w5_min_w1 = _mm_setr_epi16(12873, -22725, 12873, -22725, 12873, -22725, 12873, -22725);
        let w5_plus_w7 = _mm_setr_epi16(12873, 4520, 12873, 4520, 12873, 4520, 12873, 4520);
        let w7_min_w5 = _mm_setr_epi16(4520, -12873, 4520, -12873, 4520, -12873, 4520, -12873);

        let r0 = rows[0];
        let r1 = rows[1];
        let r2 = rows[2];
        let r3 = rows[3];
        let r4 = rows[4];
        let r5 = rows[5];
        let r6 = rows[6];
        let r7 = rows[7];

        // even part: a0 = W4*r0 + W2*r2 + W4*r4 + W6*r6, etc.
        let lo02 = _mm_unpacklo_epi16(r0, r2);
        let hi02 = _mm_unpackhi_epi16(r0, r2);
        let lo46 = _mm_unpacklo_epi16(r4, r6);
        let hi46 = _mm_unpackhi_epi16(r4, r6);
        let mut a0_lo = _mm_add_epi32(
            _mm_madd_epi16(lo02, w4_plus_w2),
            _mm_madd_epi16(lo46, w4_plus_w6),
        );
        let mut a0_hi = _mm_add_epi32(
            _mm_madd_epi16(hi02, w4_plus_w2),
            _mm_madd_epi16(hi46, w4_plus_w6),
        );
        let mut a1_lo = _mm_sub_epi32(
            _mm_madd_epi16(lo02, w4_plus_w6),
            _mm_madd_epi16(lo46, w4_plus_w2),
        );
        let mut a1_hi = _mm_sub_epi32(
            _mm_madd_epi16(hi02, w4_plus_w6),
            _mm_madd_epi16(hi46, w4_plus_w2),
        );
        let mut a2_lo = _mm_sub_epi32(
            _mm_madd_epi16(lo02, w4_min_w6),
            _mm_madd_epi16(lo46, w4_min_w2),
        );
        let mut a2_hi = _mm_sub_epi32(
            _mm_madd_epi16(hi02, w4_min_w6),
            _mm_madd_epi16(hi46, w4_min_w2),
        );
        let mut a3_lo = _mm_add_epi32(
            _mm_madd_epi16(lo02, w4_min_w2),
            _mm_madd_epi16(lo46, w4_min_w6),
        );
        let mut a3_hi = _mm_add_epi32(
            _mm_madd_epi16(hi02, w4_min_w2),
            _mm_madd_epi16(hi46, w4_min_w6),
        );
        a0_lo = _mm_add_epi32(a0_lo, a_round);
        a0_hi = _mm_add_epi32(a0_hi, a_round);
        a1_lo = _mm_add_epi32(a1_lo, a_round);
        a1_hi = _mm_add_epi32(a1_hi, a_round);
        a2_lo = _mm_add_epi32(a2_lo, a_round);
        a2_hi = _mm_add_epi32(a2_hi, a_round);
        a3_lo = _mm_add_epi32(a3_lo, a_round);
        a3_hi = _mm_add_epi32(a3_hi, a_round);

        // odd part: b0 = W1*r1 + W3*r3 + W5*r5 + W7*r7, etc.
        let lo13 = _mm_unpacklo_epi16(r1, r3);
        let hi13 = _mm_unpackhi_epi16(r1, r3);
        let lo57 = _mm_unpacklo_epi16(r5, r7);
        let hi57 = _mm_unpackhi_epi16(r5, r7);
        let b0_lo = _mm_add_epi32(
            _mm_madd_epi16(lo13, w1_plus_w3),
            _mm_madd_epi16(lo57, w5_plus_w7),
        );
        let b0_hi = _mm_add_epi32(
            _mm_madd_epi16(hi13, w1_plus_w3),
            _mm_madd_epi16(hi57, w5_plus_w7),
        );
        let b1_lo = _mm_sub_epi32(
            _mm_madd_epi16(lo13, w3_min_w7),
            _mm_madd_epi16(lo57, w1_plus_w5),
        );
        let b1_hi = _mm_sub_epi32(
            _mm_madd_epi16(hi13, w3_min_w7),
            _mm_madd_epi16(hi57, w1_plus_w5),
        );
        let b2_lo = _mm_add_epi32(
            _mm_madd_epi16(lo13, w5_min_w1),
            _mm_madd_epi16(lo57, w7_plus_w3),
        );
        let b2_hi = _mm_add_epi32(
            _mm_madd_epi16(hi13, w5_min_w1),
            _mm_madd_epi16(hi57, w7_plus_w3),
        );
        // b3 = (W7*r1 - W5*r3) + (W3*r5 - W1*r7)
        let b3_lo = _mm_add_epi32(
            _mm_madd_epi16(lo13, w7_min_w5),
            _mm_madd_epi16(lo57, w3_min_w1),
        );
        let b3_hi = _mm_add_epi32(
            _mm_madd_epi16(hi13, w7_min_w5),
            _mm_madd_epi16(hi57, w3_min_w1),
        );

        // combine: y0 = (a0+b0)>>SHIFT, y7 = (a0-b0)>>SHIFT, ...
        [
            pack_trunc_sse2(
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(a0_lo, b0_lo)),
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(a0_hi, b0_hi)),
            ),
            pack_trunc_sse2(
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(a1_lo, b1_lo)),
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(a1_hi, b1_hi)),
            ),
            pack_trunc_sse2(
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(a2_lo, b2_lo)),
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(a2_hi, b2_hi)),
            ),
            pack_trunc_sse2(
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(a3_lo, b3_lo)),
                _mm_srai_epi32::<SHIFT>(_mm_add_epi32(a3_hi, b3_hi)),
            ),
            pack_trunc_sse2(
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(a3_lo, b3_lo)),
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(a3_hi, b3_hi)),
            ),
            pack_trunc_sse2(
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(a2_lo, b2_lo)),
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(a2_hi, b2_hi)),
            ),
            pack_trunc_sse2(
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(a1_lo, b1_lo)),
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(a1_hi, b1_hi)),
            ),
            pack_trunc_sse2(
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(a0_lo, b0_lo)),
                _mm_srai_epi32::<SHIFT>(_mm_sub_epi32(a0_hi, b0_hi)),
            ),
        ]
    }
}

/// AVX2 1D IDCT butterfly (32-bit lanes, `pmulld`), generic over the
/// bit-depth constants.  Same contract as [`butterfly_sse2`].
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn butterfly_avx2<const SHIFT: i32>(
    rows: [core::arch::x86_64::__m256i; 8],
    c: IdctConsts,
    a_round: i32,
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    // SAFETY: AVX2 register ops; inlined into AVX2 callers only.
    unsafe {
        let w1 = _mm256_set1_epi32(c.w1);
        let w2 = _mm256_set1_epi32(c.w2);
        let w3 = _mm256_set1_epi32(c.w3);
        let w4 = _mm256_set1_epi32(c.w4);
        let w5 = _mm256_set1_epi32(c.w5);
        let w6 = _mm256_set1_epi32(c.w6);
        let w7 = _mm256_set1_epi32(c.w7);
        let rnd = _mm256_set1_epi32(a_round);
        let r0 = rows[0];
        let r1 = rows[1];
        let r2 = rows[2];
        let r3 = rows[3];
        let r4 = rows[4];
        let r5 = rows[5];
        let r6 = rows[6];
        let r7 = rows[7];

        // even part
        let p0 = _mm256_mullo_epi32(r0, w4); // W4*r0
        let p2 = _mm256_mullo_epi32(r2, w2); // W2*r2
        let q2 = _mm256_mullo_epi32(r2, w6); // W6*r2
        let p4 = _mm256_mullo_epi32(r4, w4); // W4*r4
        let q6 = _mm256_mullo_epi32(r6, w6); // W6*r6
        let s6 = _mm256_mullo_epi32(r6, w2); // W2*r6
        let a0 = _mm256_add_epi32(
            _mm256_add_epi32(p0, p2),
            _mm256_add_epi32(_mm256_add_epi32(p4, q6), rnd),
        );
        let a1 = _mm256_add_epi32(
            _mm256_sub_epi32(_mm256_add_epi32(p0, q2), p4),
            _mm256_sub_epi32(rnd, s6),
        );
        let a2 = _mm256_add_epi32(
            _mm256_sub_epi32(_mm256_sub_epi32(p0, q2), p4),
            _mm256_add_epi32(rnd, s6),
        );
        let a3 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_sub_epi32(p0, p2), p4),
            _mm256_sub_epi32(rnd, q6),
        );

        // odd part
        let h1 = _mm256_mullo_epi32(r1, w1);
        let h3 = _mm256_mullo_epi32(r1, w3);
        let h5 = _mm256_mullo_epi32(r1, w5);
        let h7 = _mm256_mullo_epi32(r1, w7);
        let k1 = _mm256_mullo_epi32(r3, w1);
        let k3 = _mm256_mullo_epi32(r3, w3);
        let k5 = _mm256_mullo_epi32(r3, w5);
        let k7 = _mm256_mullo_epi32(r3, w7);
        let l1 = _mm256_mullo_epi32(r5, w1);
        let l3 = _mm256_mullo_epi32(r5, w3);
        let l5 = _mm256_mullo_epi32(r5, w5);
        let l7 = _mm256_mullo_epi32(r5, w7);
        let m1 = _mm256_mullo_epi32(r7, w1);
        let m3 = _mm256_mullo_epi32(r7, w3);
        let m5 = _mm256_mullo_epi32(r7, w5);
        let m7 = _mm256_mullo_epi32(r7, w7);
        let b0 = _mm256_add_epi32(_mm256_add_epi32(h1, k3), _mm256_add_epi32(l5, m7));
        let b1 = _mm256_sub_epi32(_mm256_sub_epi32(h3, k7), _mm256_add_epi32(l1, m5));
        let b2 = _mm256_add_epi32(_mm256_sub_epi32(h5, k1), _mm256_add_epi32(l7, m3));
        let b3 = _mm256_sub_epi32(_mm256_sub_epi32(h7, k5), _mm256_sub_epi32(m1, l3));

        [
            pack_trunc_avx2(_mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(a0, b0))),
            pack_trunc_avx2(_mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(a1, b1))),
            pack_trunc_avx2(_mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(a2, b2))),
            pack_trunc_avx2(_mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(a3, b3))),
            pack_trunc_avx2(_mm256_srai_epi32::<SHIFT>(_mm256_sub_epi32(a3, b3))),
            pack_trunc_avx2(_mm256_srai_epi32::<SHIFT>(_mm256_sub_epi32(a2, b2))),
            pack_trunc_avx2(_mm256_srai_epi32::<SHIFT>(_mm256_sub_epi32(a1, b1))),
            pack_trunc_avx2(_mm256_srai_epi32::<SHIFT>(_mm256_sub_epi32(a0, b0))),
        ]
    }
}

/// Clip an `i16` row to `[lo, hi]` and store it unaligned.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn clip_store_u16(
    out: &mut [u16],
    row: usize,
    stride: usize,
    v: core::arch::x86_64::__m128i,
    lo: i16,
    hi: i16,
) {
    use core::arch::x86_64::*;
    // SAFETY: unaligned store; caller guarantees the row is in bounds.
    unsafe {
        let v = _mm_min_epi16(_mm_max_epi16(v, _mm_set1_epi16(lo)), _mm_set1_epi16(hi));
        _mm_storeu_si128(out.as_mut_ptr().add(row * stride) as *mut __m128i, v);
    }
}

/// `ff_prores_idct_put_10_sse2` — SSE2 10-bit ProRes iDCT + clip + store.
///
/// Bit-exact with [`prores_idct_put_10_scalar`] for every `i16` input
/// (see module docs for the deliberate deviations from the upstream asm).
///
/// # Safety
///
/// Requires SSE2 (verified by the caller's runtime dispatch). All
/// loads/stores are unaligned. `out` must cover `7 * (linesize >> 1) + 8`
/// `u16` elements, `block` and `qmat` at least 64 `i16` each, and
/// `linesize >= 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn prores_idct_put_10_sse2(
    out: &mut [u16],
    linesize: isize,
    block: &mut [i16],
    qmat: &[i16],
) {
    // SAFETY: SSE2 verified by the caller; all loads/stores are unaligned.
    unsafe {
        use core::arch::x86_64::*;
        debug_assert!(linesize >= 0);
        let stride = (linesize >> 1) as usize;
        debug_assert!(out.len() >= 7 * stride + 8);
        debug_assert!(block.len() >= 64);
        debug_assert!(qmat.len() >= 64);

        // 1. dequantize (wrapping i16) and transpose: the upstream asm
        //    consumes a transposed block (FF_IDCT_PERM_TRANSPOSE); this port
        //    takes a normal-order block like the C reference.
        let rows = load_dequant_sse2(block, qmat);
        let rows = transpose8x8_sse2(rows);

        // 2. row pass (IDCT_1D pw_1, 15): rounding 1 << (13 + 2 - 1) = 16384
        //    on the a terms, shift 15.
        let p = butterfly_sse2::<15>(rows, _mm_set1_epi32(16384));

        // 3. transpose back to normal order.
        let q = transpose8x8_sse2(p);

        // 4. column pass (IDCT_1D pw_88, 18): C `block[i] += 8192` (wrapping
        //    i16) then rounding 8 * W4 = 131072 on the a terms, shift 18.
        let mut q2 = q;
        q2[0] = _mm_add_epi16(q2[0], _mm_set1_epi16(8192));
        let z = butterfly_sse2::<18>(q2, _mm_set1_epi32(131_072));

        // 5. clip [4, 1019] and store.
        for (r, row) in z.iter().enumerate() {
            clip_store_u16(out, r, stride, *row, 4, 1019);
        }
    }
}

/// `ff_prores_idct_put_10_avx` / AVX2 10-bit ProRes iDCT + clip + store.
///
/// Upstream instantiates the 10-bit kernel for AVX (lane-packed `pmaddwd`);
/// this port uses the 32-bit-lane AVX2 formulation (uniform with the 12-bit
/// kernel).  Bit-exact with the scalar C reference for every input.
///
/// # Safety
///
/// Requires AVX2 (verified by the caller's runtime dispatch). All
/// loads/stores are unaligned. `out` must cover `7 * (linesize >> 1) + 8`
/// `u16` elements, `block` and `qmat` at least 64 `i16` each, and
/// `linesize >= 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn prores_idct_put_10_avx2(
    out: &mut [u16],
    linesize: isize,
    block: &mut [i16],
    qmat: &[i16],
) {
    // SAFETY: AVX2 verified by the caller; all loads/stores are unaligned.
    unsafe {
        use core::arch::x86_64::*;
        debug_assert!(linesize >= 0);
        let stride = (linesize >> 1) as usize;
        debug_assert!(out.len() >= 7 * stride + 8);
        debug_assert!(block.len() >= 64);
        debug_assert!(qmat.len() >= 64);

        let rows16 = load_dequant_sse2(block, qmat);
        let rows16 = transpose8x8_sse2(rows16);

        // row pass: rounding 16384, shift 15.
        let rows32 = sign_extend_rows_avx2(rows16);
        let p = butterfly_avx2::<15>(rows32, C10, 16384);

        let q = transpose8x8_sse2(p);

        // column pass: +8192 (wrapping i16), rounding 131072, shift 18.
        let mut q2 = q;
        q2[0] = _mm_add_epi16(q2[0], _mm_set1_epi16(8192));
        let q32 = sign_extend_rows_avx2(q2);
        let z = butterfly_avx2::<18>(q32, C10, 131_072);

        for (r, row) in z.iter().enumerate() {
            clip_store_u16(out, r, stride, *row, 4, 1019);
        }
    }
}

/// `ff_prores_idct_put_12_avx2` — AVX2 12-bit ProRes iDCT + clip + store.
///
/// Port of the inline AVX2 code in `proresdsp.asm` (`AB_TERMS_12_AVX2`,
/// `COMBINE_PACK_ROW_REG_12`, `COMBINE_PACK_CLIP_PUT_12`), including the
/// 12-bit DC-only shortcut mask.  Bit-exact with the scalar C reference for
/// every `i16` input.
///
/// # Safety
///
/// Requires AVX2 (verified by the caller's runtime dispatch). All
/// loads/stores are unaligned. `out` must cover `7 * (linesize >> 1) + 8`
/// `u16` elements, `block` and `qmat` at least 64 `i16` each, and
/// `linesize >= 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn prores_idct_put_12_avx2(
    out: &mut [u16],
    linesize: isize,
    block: &mut [i16],
    qmat: &[i16],
) {
    // SAFETY: AVX2 verified by the caller; all loads/stores are unaligned.
    unsafe {
        use core::arch::x86_64::*;
        debug_assert!(linesize >= 0);
        let stride = (linesize >> 1) as usize;
        debug_assert!(out.len() >= 7 * stride + 8);
        debug_assert!(block.len() >= 64);
        debug_assert!(qmat.len() >= 64);

        let rows16 = load_dequant_sse2(block, qmat);
        let rows16 = transpose8x8_sse2(rows16);

        // 12-bit DC-only shortcut: per-lane mask of "all AC rows zero" and
        // the splat value ((row[0] + 1) >> 1) & 0xffff (32-bit arithmetic,
        // no i16 wrap — W4 == 32767 so this differs from the full path).
        let mut ac = rows16[1];
        for &row in &rows16[2..] {
            ac = _mm_or_si128(ac, row);
        }
        let mask = _mm_cmpeq_epi16(ac, _mm_setzero_si128());
        let r0_32 = _mm256_cvtepi16_epi32(rows16[0]);
        let dc32 = _mm256_srai_epi32::<1>(_mm256_add_epi32(r0_32, _mm256_set1_epi32(1)));
        let dc32 = _mm256_and_si256(dc32, _mm256_set1_epi32(0xffff));
        let dc16 = pack_trunc_avx2(dc32);

        // row pass: rounding 1 << (16 - 1) = 32768, shift 16.
        let rows32 = sign_extend_rows_avx2(rows16);
        let mut p = butterfly_avx2::<16>(rows32, C12, 32768);
        for row in p.iter_mut() {
            *row = _mm_or_si128(_mm_andnot_si128(mask, *row), _mm_and_si128(dc16, mask));
        }

        let q = transpose8x8_sse2(p);

        // column pass: +8192 (wrapping i16), rounding 2 * W4 = 65534, shift 17.
        let mut q2 = q;
        q2[0] = _mm_add_epi16(q2[0], _mm_set1_epi16(8192));
        let q32 = sign_extend_rows_avx2(q2);
        let z = butterfly_avx2::<17>(q32, C12, 65534);

        for (r, row) in z.iter().enumerate() {
            clip_store_u16(out, r, stride, *row, 4, 4091);
        }
    }
}

// ---------------------------------------------------------------------------
// Init / permutation tables (libavcodec/proresdsp.c + idctdsp.c)
// ---------------------------------------------------------------------------

/// `FF_IDCT_PERM_NONE` (identity permutation).
pub const FF_IDCT_PERM_NONE: u8 = 0;
/// `FF_IDCT_PERM_LIBMPEG2`.
pub const FF_IDCT_PERM_LIBMPEG2: u8 = 1;
/// `FF_IDCT_PERM_SIMPLE`.
pub const FF_IDCT_PERM_SIMPLE: u8 = 2;
/// `FF_IDCT_PERM_TRANSPOSE`.
pub const FF_IDCT_PERM_TRANSPOSE: u8 = 3;
/// `FF_IDCT_PERM_PARTTRANS`.
pub const FF_IDCT_PERM_PARTTRANS: u8 = 4;

/// `ProresDSPContext` — the permutation half of the upstream struct.
///
/// The upstream struct also carries `idct_put` / `idct_put_bayer` function
/// pointers; in Rust those are the free functions in this module.
#[derive(Debug, Clone, Copy)]
pub struct ProresDspContext {
    /// `idct_permutation_type`.  Always [`FF_IDCT_PERM_NONE`] here: this
    /// port's kernels consume normal-order blocks (the upstream x86 asm
    /// consumes transposed blocks and reports `FF_IDCT_PERM_TRANSPOSE`).
    pub idct_permutation_type: u8,
    /// `idct_permutation[64]`.
    pub idct_permutation: [u8; 64],
}

/// `ff_init_scantable_permutation` — fill `idct_permutation` for
/// `perm_type` (generic C switch; the x86-specific SSE2 permutation is not
/// needed by ProRes).  Unknown types leave the table unchanged (the C
/// logs an error and returns).
pub fn ff_init_scantable_permutation(idct_permutation: &mut [u8; 64], perm_type: u8) {
    match perm_type {
        FF_IDCT_PERM_NONE => {
            for (i, v) in idct_permutation.iter_mut().enumerate() {
                *v = i as u8;
            }
        }
        FF_IDCT_PERM_LIBMPEG2 => {
            for (i, v) in idct_permutation.iter_mut().enumerate() {
                *v = ((i & 0x38) | ((i & 6) >> 1) | ((i & 1) << 2)) as u8;
            }
        }
        FF_IDCT_PERM_TRANSPOSE => {
            for (i, v) in idct_permutation.iter_mut().enumerate() {
                *v = (((i & 7) << 3) | (i >> 3)) as u8;
            }
        }
        FF_IDCT_PERM_PARTTRANS => {
            for (i, v) in idct_permutation.iter_mut().enumerate() {
                *v = ((i & 0x24) | ((i & 3) << 3) | ((i >> 3) & 3)) as u8;
            }
        }
        _ => {}
    }
}

/// `ff_permute_scantable` — `dst[i] = permutation[src[i]]`.
pub fn ff_permute_scantable(dst: &mut [u8; 64], src: &[u8; 64], permutation: &[u8; 64]) {
    for (i, v) in dst.iter_mut().enumerate() {
        *v = permutation[src[i] as usize];
    }
}

/// `ff_proresdsp_init` — build the context for `bits_per_raw_sample`
/// (10 or 12; the C `av_assert1`s on anything else).
pub fn ff_proresdsp_init(bits_per_raw_sample: i32) -> ProresDspContext {
    assert!(
        bits_per_raw_sample == 10 || bits_per_raw_sample == 12,
        "bits_per_raw_sample must be 10 or 12"
    );
    // The C reference always uses FF_IDCT_PERM_NONE; the x86 SIMD init
    // would upgrade to FF_IDCT_PERM_TRANSPOSE, but this port's kernels take
    // normal-order blocks, so the permutation stays NONE (see module docs).
    let mut ctx = ProresDspContext {
        idct_permutation_type: FF_IDCT_PERM_NONE,
        idct_permutation: [0; 64],
    };
    ff_init_scantable_permutation(&mut ctx.idct_permutation, ctx.idct_permutation_type);
    ctx
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // Byte-exact DSP tests inherently use long literals (LCG constants, hex
    // seeds) and short binding names; pedantic lints add noise here.
    #![allow(clippy::unreadable_literal, clippy::many_single_char_names)]

    use super::*;
    use crate::dispatch::{has_avx2, has_sse2};

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state
    }

    /// Full-range random `i16` (every bit pattern).
    fn fill_i16(buf: &mut [i16], state: &mut u32) {
        for v in buf.iter_mut() {
            *v = (lcg_next(state) >> 16) as i16;
        }
    }

    /// Random `i16` in `[0, 2^bits)` (unsigned bit-depth range).
    fn fill_i16_bits(buf: &mut [i16], state: &mut u32, bits: u32) {
        let mask = (1u32 << bits) - 1;
        for v in buf.iter_mut() {
            *v = ((lcg_next(state) >> 16) & mask) as i16;
        }
    }

    fn fill_i32(buf: &mut [i32], state: &mut u32) {
        for v in buf.iter_mut() {
            *v = lcg_next(state) as i32;
        }
    }

    const CANARY: u16 = 0xA5A5;

    fn check_canary(buf: &[u16], start: usize, end: usize, ctx: &str) {
        for (i, &v) in buf[..start].iter().enumerate() {
            assert_eq!(v, CANARY, "{ctx}: canary before idx {i}");
        }
        for (i, &v) in buf[end..].iter().enumerate() {
            assert_eq!(v, CANARY, "{ctx}: canary after idx {}", end + i);
        }
    }

    /// Compare the 8 written elements of each of the 8 rows.
    fn assert_rows_eq(a: &[u16], b: &[u16], stride: usize, off: usize, ctx: &str) {
        for r in 0..8 {
            let base = off + r * stride;
            assert_eq!(&a[base..base + 8], &b[base..base + 8], "{ctx}: row {r}");
        }
    }

    // ---------------------------------------------------------- known answers

    /// Hand-computed DC-only closed forms (see the module docs for the
    /// derivation): with `qmat = 1` and only `block[0] = c` non-zero, the
    /// row pass splats `t = ((c + 1) >> 1) & 0xffff` (as `i16`) across all
    /// of row 0, so after the `+8192` column bias *every* column is the
    /// DC-only column `(t + 8192, 0, ..)`: the whole 8x8 output is
    /// `clip((t + 8200) >> 4)` for 10-bit and `clip(32767*(t + 8194) >> 17)`
    /// for 12-bit.
    #[test]
    fn known_answers_dc_only() {
        let qmat = [1i16; 64];
        let stride = 8usize;
        let off = 1usize;
        let len = off + 64 + off;
        for &c in &[
            0i16,
            1,
            -1,
            2,
            -2,
            1023,
            1024,
            -1024,
            16383,
            16384,
            -16384,
            24575,
            24576,
            24577,
            32766,
            32767,
            i16::MIN,
            i16::MIN + 1,
            -32767,
            12345,
            -12345,
        ] {
            let t = (((c as i32 + 1) >> 1) & 0xffff) as u16 as i16;
            // 10-bit: every pixel is the same DC-only column value.
            let mut block = [0i16; 64];
            block[0] = c;
            let mut out = vec![CANARY; len];
            prores_idct_put_10_scalar(&mut out[off..], (stride * 2) as isize, &mut block, &qmat);
            let want = ((t as i32 + 8200) >> 4).clamp(4, 1019) as u16;
            for i in 0..64 {
                assert_eq!(out[off + i], want, "10b c={c} i={i}");
            }
            // 12-bit
            let mut block = [0i16; 64];
            block[0] = c;
            let mut out = vec![CANARY; len];
            prores_idct_put_12_scalar(&mut out[off..], (stride * 2) as isize, &mut block, &qmat);
            let a0 = (32767u32).wrapping_mul((t as i32 + 8194) as u32);
            let want = ((a0 as i32) >> 17).clamp(4, 4091) as u16;
            for i in 0..64 {
                assert_eq!(out[off + i], want, "12b c={c} i={i}");
            }
        }
    }

    /// Hand-computed ProRes RAW (bayer) answers: zero block → 4096 on the
    /// even columns with the default ptwos curve; `block[0] = 32767` →
    /// 65534 in column 0, 4096 elsewhere.
    #[test]
    fn known_answers_bayer() {
        let qmat = [1i16; 64];
        let curve: [u16; 8] = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768];
        let stride = 16usize; // rows advance by 2*linesize; linesize = 16
        let off = 1usize;
        let len = off + 7 * stride + 16 + off;

        let mut block = [0i32; 64];
        let mut out = vec![CANARY; len];
        prores_idct_put_bayer_12_scalar(
            &mut out[off..],
            stride as isize / 2,
            &mut block,
            &qmat,
            &curve,
        );
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(out[off + y * stride + x * 2], 4096, "zero y={y} x={x}");
                // odd columns untouched
                assert_eq!(out[off + y * stride + x * 2 + 1], CANARY, "odd y={y} x={x}");
            }
        }

        let mut block = [0i32; 64];
        block[0] = 32767;
        let mut out = vec![CANARY; len];
        prores_idct_put_bayer_12_scalar(
            &mut out[off..],
            stride as isize / 2,
            &mut block,
            &qmat,
            &curve,
        );
        // u = clip(32767 + 32768) = 65535, seg = 7, frac = 8191,
        // cp0 = 32768, cp1 = 0, d = 32768:
        // o = (32768*8192 + 32768*8191 + 4096) >> 13 = 65532.
        // The full (no-DC-shortcut) row butterfly also splats the DC across
        // row 0 (b == 0), so *every* column is the DC-only column and the
        // whole output is 65532.
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(out[off + y * stride + x * 2], 65532, "dc y={y} x={x}");
            }
        }
    }

    // ------------------------------------------------------- differential

    #[cfg(target_arch = "x86_64")]
    fn compare_put10(block: &[i16], qmat: &[i16], stride: usize, off: usize, ctx: &str) {
        // Capture the feature bits once: another test may be mutating the
        // global force/mask concurrently (the forced-flags test), and the
        // direct SIMD call and its comparison must agree on the path.
        let sse2 = has_sse2();
        let avx2 = has_avx2();
        let linesize = (stride as isize) * 2;
        let len = off + 7 * stride + 8 + off;
        let mut e = vec![CANARY; len];
        let mut d = vec![CANARY; len];
        let mut s = vec![CANARY; len];
        let mut a = vec![CANARY; len];
        let mut be = block.to_vec();
        let mut bd = block.to_vec();
        let mut bs = block.to_vec();
        let mut ba = block.to_vec();
        prores_idct_put_10_scalar(&mut e[off..], linesize, &mut be, qmat);
        prores_idct_put_10(&mut d[off..], linesize, &mut bd, qmat);
        if sse2 {
            // SAFETY: SSE2 verified by has_sse2().
            unsafe { prores_idct_put_10_sse2(&mut s[off..], linesize, &mut bs, qmat) };
        }
        if avx2 {
            // SAFETY: AVX2 verified by has_avx2().
            unsafe { prores_idct_put_10_avx2(&mut a[off..], linesize, &mut ba, qmat) };
        }
        let end = off + 7 * stride + 8;
        check_canary(&e, off, end, ctx);
        check_canary(&d, off, end, ctx);
        assert_rows_eq(&e, &d, stride, off, &format!("{ctx} dispatch"));
        if sse2 {
            check_canary(&s, off, end, ctx);
            assert_rows_eq(&e, &s, stride, off, &format!("{ctx} sse2"));
        }
        if avx2 {
            check_canary(&a, off, end, ctx);
            assert_rows_eq(&e, &a, stride, off, &format!("{ctx} avx2"));
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn compare_put12(block: &[i16], qmat: &[i16], stride: usize, off: usize, ctx: &str) {
        let avx2 = has_avx2();
        let linesize = (stride as isize) * 2;
        let len = off + 7 * stride + 8 + off;
        let mut e = vec![CANARY; len];
        let mut d = vec![CANARY; len];
        let mut a = vec![CANARY; len];
        let mut be = block.to_vec();
        let mut bd = block.to_vec();
        let mut ba = block.to_vec();
        prores_idct_put_12_scalar(&mut e[off..], linesize, &mut be, qmat);
        prores_idct_put_12(&mut d[off..], linesize, &mut bd, qmat);
        if avx2 {
            // SAFETY: AVX2 verified by has_avx2().
            unsafe { prores_idct_put_12_avx2(&mut a[off..], linesize, &mut ba, qmat) };
        }
        let end = off + 7 * stride + 8;
        check_canary(&e, off, end, ctx);
        check_canary(&d, off, end, ctx);
        assert_rows_eq(&e, &d, stride, off, &format!("{ctx} dispatch"));
        if avx2 {
            check_canary(&a, off, end, ctx);
            assert_rows_eq(&e, &a, stride, off, &format!("{ctx} avx2"));
        }
    }

    /// Exhaustive over all 65536 DC values (tight stride, unaligned by 1).
    #[test]
    fn put10_dc_exhaustive() {
        let qmat = [1i16; 64];
        let stride = 8usize;
        let off = 1usize;
        let len = off + 64 + off;
        let linesize = (stride as isize) * 2;
        #[cfg(target_arch = "x86_64")]
        let (sse2, avx2) = (has_sse2(), has_avx2());
        let mut e = vec![CANARY; len];
        let mut d = vec![CANARY; len];
        let mut s = vec![CANARY; len];
        let mut a = vec![CANARY; len];
        for c in 0..=0xFFFFu32 {
            let c = c as i16;
            let mut be = [0i16; 64];
            be[0] = c;
            let mut bd = be;
            let mut bs = be;
            let mut ba = be;
            prores_idct_put_10_scalar(&mut e[off..], linesize, &mut be, &qmat);
            prores_idct_put_10(&mut d[off..], linesize, &mut bd, &qmat);
            #[cfg(target_arch = "x86_64")]
            {
                if sse2 {
                    // SAFETY: SSE2 verified by has_sse2().
                    unsafe { prores_idct_put_10_sse2(&mut s[off..], linesize, &mut bs, &qmat) };
                }
                if avx2 {
                    // SAFETY: AVX2 verified by has_avx2().
                    unsafe { prores_idct_put_10_avx2(&mut a[off..], linesize, &mut ba, &qmat) };
                }
            }
            assert_eq!(&e[off..off + 64], &d[off..off + 64], "dispatch c={c}");
            #[cfg(target_arch = "x86_64")]
            {
                if sse2 {
                    assert_eq!(&e[off..off + 64], &s[off..off + 64], "sse2 c={c}");
                }
                if avx2 {
                    assert_eq!(&e[off..off + 64], &a[off..off + 64], "avx2 c={c}");
                }
            }
        }
        check_canary(&e, off, off + 64, "10b dc exhaustive scalar");
        check_canary(&d, off, off + 64, "10b dc exhaustive dispatch");
        #[cfg(target_arch = "x86_64")]
        {
            check_canary(&s, off, off + 64, "10b dc exhaustive sse2");
            check_canary(&a, off, off + 64, "10b dc exhaustive avx2");
        }
    }

    /// Exhaustive over all 65536 DC values (12-bit).
    #[test]
    fn put12_dc_exhaustive() {
        let qmat = [1i16; 64];
        let stride = 8usize;
        let off = 1usize;
        let len = off + 64 + off;
        let linesize = (stride as isize) * 2;
        #[cfg(target_arch = "x86_64")]
        let avx2 = has_avx2();
        let mut e = vec![CANARY; len];
        let mut d = vec![CANARY; len];
        let mut a = vec![CANARY; len];
        for c in 0..=0xFFFFu32 {
            let c = c as i16;
            let mut be = [0i16; 64];
            be[0] = c;
            let mut bd = be;
            let mut ba = be;
            prores_idct_put_12_scalar(&mut e[off..], linesize, &mut be, &qmat);
            prores_idct_put_12(&mut d[off..], linesize, &mut bd, &qmat);
            #[cfg(target_arch = "x86_64")]
            {
                if avx2 {
                    // SAFETY: AVX2 verified by has_avx2().
                    unsafe { prores_idct_put_12_avx2(&mut a[off..], linesize, &mut ba, &qmat) };
                }
            }
            assert_eq!(&e[off..off + 64], &d[off..off + 64], "dispatch c={c}");
            #[cfg(target_arch = "x86_64")]
            {
                if avx2 {
                    assert_eq!(&e[off..off + 64], &a[off..off + 64], "avx2 c={c}");
                }
            }
        }
        check_canary(&e, off, off + 64, "12b dc exhaustive scalar");
        check_canary(&d, off, off + 64, "12b dc exhaustive dispatch");
        #[cfg(target_arch = "x86_64")]
        {
            check_canary(&a, off, off + 64, "12b dc exhaustive avx2");
        }
    }

    /// Lane-position sweep: every one of the 64 coefficient positions with
    /// edge values (the asm/C lane layout is the classic trap).
    #[test]
    fn put10_single_coefficient_positions() {
        let qmat = [1i16; 64];
        let values: [i16; 21] = [
            i16::MIN,
            i16::MIN + 1,
            -32767,
            -24576,
            -16384,
            -1024,
            -1,
            0,
            1,
            2,
            1023,
            1024,
            16383,
            16384,
            24575,
            24576,
            24577,
            32766,
            32767,
            12345,
            -12345,
        ];
        for pos in 0..64 {
            for &v in &values {
                let mut block = [0i16; 64];
                block[pos] = v;
                compare_put10(&block, &qmat, 8, 1, &format!("single pos={pos} v={v}"));
            }
        }
    }

    #[test]
    fn put12_single_coefficient_positions() {
        let qmat = [1i16; 64];
        let values: [i16; 21] = [
            i16::MIN,
            i16::MIN + 1,
            -32767,
            -24576,
            -16384,
            -1024,
            -1,
            0,
            1,
            2,
            1023,
            1024,
            16383,
            16384,
            24575,
            24576,
            24577,
            32766,
            32767,
            12345,
            -12345,
        ];
        for pos in 0..64 {
            for &v in &values {
                let mut block = [0i16; 64];
                block[pos] = v;
                compare_put12(&block, &qmat, 8, 1, &format!("single pos={pos} v={v}"));
            }
        }
    }

    /// Random full-range blocks/qmat, odd strides, unaligned offsets.
    #[test]
    fn put10_random_matches_scalar() {
        let mut state = 0x10F00u32;
        let strides = [8usize, 9, 15, 16, 17, 31, 64, 100];
        for iter in 0..768 {
            let mut block = [0i16; 64];
            let mut qmat = [0i16; 64];
            fill_i16(&mut block, &mut state);
            fill_i16(&mut qmat, &mut state);
            let stride = strides[iter % strides.len()];
            let off = [0usize, 1, 3][iter % 3];
            compare_put10(&block, &qmat, stride, off, &format!("random iter={iter}"));
        }
    }

    #[test]
    fn put12_random_matches_scalar() {
        let mut state = 0x12F00u32;
        let strides = [8usize, 9, 15, 16, 17, 31, 64, 100];
        for iter in 0..768 {
            let mut block = [0i16; 64];
            let mut qmat = [0i16; 64];
            fill_i16(&mut block, &mut state);
            fill_i16(&mut qmat, &mut state);
            let stride = strides[iter % strides.len()];
            let off = [0usize, 1, 3][iter % 3];
            compare_put12(&block, &qmat, stride, off, &format!("random iter={iter}"));
        }
    }

    /// Edge patterns: all-zero, all-min/max, DC-only, checkerboard, ramp,
    /// and 10/12-bit-range random data with extreme qmat.
    #[test]
    fn put10_edge_patterns() {
        let mut state = 0xED6E10u32;
        let mut patterns: Vec<([i16; 64], &'static str)> = Vec::with_capacity(8);
        patterns.push(([0; 64], "zero"));
        patterns.push(([-1; 64], "all-min"));
        patterns.push(([i16::MAX; 64], "all-max"));
        patterns.push(([i16::MIN; 64], "all-min32768"));
        let mut dc = [0i16; 64];
        dc[0] = 32767;
        patterns.push((dc, "dc-max"));
        let mut dc2 = [0i16; 64];
        dc2[0] = -32768;
        patterns.push((dc2, "dc-min"));
        let mut checker = [0i16; 64];
        for (i, v) in checker.iter_mut().enumerate() {
            *v = if i % 2 == 0 { i16::MAX } else { i16::MIN };
        }
        patterns.push((checker, "checkerboard"));
        let mut ramp = [0i16; 64];
        for (i, v) in ramp.iter_mut().enumerate() {
            *v = (i as i16).wrapping_mul(1021);
        }
        patterns.push((ramp, "ramp"));
        let qmat_extremes: [[i16; 64]; 4] = [[1; 64], [i16::MAX; 64], [i16::MIN; 64], {
            let mut q = [0i16; 64];
            fill_i16(&mut q, &mut state);
            q
        }];
        for (block, name) in &patterns {
            for (qi, qmat) in qmat_extremes.iter().enumerate() {
                compare_put10(block, qmat, 8, 1, &format!("edge {name} qmat{qi}"));
                compare_put12(block, qmat, 8, 1, &format!("edge12 {name} qmat{qi}"));
            }
        }
        // 10-bit / 12-bit range random data (the realistic case).
        for bits in [10u32, 12] {
            for iter in 0..64 {
                let mut block = [0i16; 64];
                let mut qmat = [4i16; 64];
                fill_i16_bits(&mut block, &mut state, bits);
                fill_i16_bits(&mut qmat, &mut state, 8);
                compare_put10(&block, &qmat, 16, 0, &format!("range{bits} iter={iter}"));
                compare_put12(&block, &qmat, 16, 0, &format!("range12_{bits} iter={iter}"));
            }
        }
    }

    /// ProRes RAW (bayer): scalar pipeline composition + canary + unaligned
    /// + strides + extreme curves/blocks.
    #[test]
    fn bayer12_matches_pipeline() {
        let mut state = 0xBA7E12u32;
        // The bayer kernel advances rows by 2*linesize elements, so only
        // even strides are expressible through the C API.
        let strides = [8usize, 16, 32, 64];
        for iter in 0..256 {
            let mut block = [0i32; 64];
            let mut qmat = [0i16; 64];
            let mut curve = [0u16; 8];
            fill_i32(&mut block, &mut state);
            fill_i16(&mut qmat, &mut state);
            for v in curve.iter_mut() {
                *v = lcg_next(&mut state) as u16;
            }
            let stride = strides[iter % strides.len()];
            let off = [0usize, 1, 3][iter % 3];
            let linesize = stride as isize / 2;
            let len = off + 7 * stride + 16 + off;
            let mut e = vec![CANARY; len];
            let mut d = vec![CANARY; len];
            let mut be = block;
            let mut bd = block;
            prores_idct_put_bayer_12_scalar(&mut e[off..], linesize, &mut be, &qmat, &curve);
            prores_idct_put_bayer_12(&mut d[off..], linesize, &mut bd, &qmat, &curve);
            let end = off + 7 * stride + 16;
            check_canary(&e, off, end, &format!("bayer iter={iter}"));
            check_canary(&d, off, end, &format!("bayer iter={iter}"));
            for r in 0..8 {
                let base = off + r * stride;
                for x in 0..8 {
                    assert_eq!(
                        e[base + x * 2],
                        d[base + x * 2],
                        "bayer iter={iter} r={r} x={x}"
                    );
                    // odd columns must be untouched
                    assert_eq!(
                        d[base + x * 2 + 1],
                        CANARY,
                        "bayer odd iter={iter} r={r} x={x}"
                    );
                }
            }
        }
        // Extreme curves: all-zero, all-65535, monotonic extremes.
        let mut block = [0i32; 64];
        fill_i32(&mut block, &mut state);
        for curve in [
            [0u16; 8],
            [65535u16; 8],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [65535, 32768, 16384, 8192, 4096, 2048, 1024, 512],
        ] {
            let qmat = [1i16; 64];
            let stride = 16usize;
            let len = 7 * stride + 16 + 2;
            let mut e = vec![CANARY; len];
            let mut d = vec![CANARY; len];
            let mut be = block;
            let mut bd = block;
            prores_idct_put_bayer_12_scalar(&mut e[1..], 8, &mut be, &qmat, &curve);
            prores_idct_put_bayer_12(&mut d[1..], 8, &mut bd, &qmat, &curve);
            assert_eq!(e, d, "bayer extreme curve");
        }
    }

    /// Pipeline composition: the pure C-reference building blocks must
    /// compose into the idct_put entry points.
    #[test]
    fn pipeline_composition() {
        let mut state = 0xC0FFEE01u32;
        for iter in 0..64 {
            let mut block = [0i16; 64];
            let mut qmat = [0i16; 64];
            fill_i16(&mut block, &mut state);
            fill_i16(&mut qmat, &mut state);
            let stride = 8usize;
            let mut e = vec![CANARY; 64 + 2];
            let mut b1 = block;
            prores_idct_put_10_scalar(&mut e[1..], (stride * 2) as isize, &mut b1, &qmat);
            let mut b2 = block;
            prores_idct_10(&mut b2, &qmat);
            let mut e2 = vec![CANARY; 64 + 2];
            put_pixels_10(&mut e2[1..], stride, &b2);
            assert_eq!(e, e2, "compose 10 iter={iter}");

            let mut b3 = block;
            prores_idct_put_12_scalar(&mut e[1..], (stride * 2) as isize, &mut b3, &qmat);
            let mut b4 = block;
            prores_idct_12(&mut b4, &qmat);
            let mut e3 = vec![CANARY; 64 + 2];
            put_pixels_12(&mut e3[1..], stride, &b4);
            assert_eq!(e, e3, "compose 12 iter={iter}");
        }
    }

    // ------------------------------------------------------- init / perm

    /// Scalar 1D IDCT butterfly (column-wise, no DC shortcut) — the direct
    /// oracle for the SIMD butterflies.
    fn scalar_butterfly_col(v: [i32; 8], c: IdctConsts, a_round: u32, shift: u32) -> [i16; 8] {
        let mut a0 = suint_mul(c.w4, v[0]).wrapping_add(a_round);
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        let w2v2 = suint_mul(c.w2, v[2]);
        let w6v2 = suint_mul(c.w6, v[2]);
        a0 = a0.wrapping_add(w2v2);
        a1 = a1.wrapping_add(w6v2);
        a2 = a2.wrapping_sub(w6v2);
        a3 = a3.wrapping_sub(w2v2);
        let w4v4 = suint_mul(c.w4, v[4]);
        let w6v6 = suint_mul(c.w6, v[6]);
        let w2v6 = suint_mul(c.w2, v[6]);
        a0 = a0.wrapping_add(w4v4).wrapping_add(w6v6);
        a1 = a1.wrapping_sub(w4v4).wrapping_sub(w2v6);
        a2 = a2.wrapping_sub(w4v4).wrapping_add(w2v6);
        a3 = a3.wrapping_add(w4v4).wrapping_sub(w6v6);
        let mut b0 = suint_mul(c.w1, v[1]);
        let mut b1 = suint_mul(c.w3, v[1]);
        let mut b2 = suint_mul(c.w5, v[1]);
        let mut b3 = suint_mul(c.w7, v[1]);
        b0 = b0.wrapping_add(suint_mul(c.w3, v[3]));
        b1 = b1.wrapping_sub(suint_mul(c.w7, v[3]));
        b2 = b2.wrapping_sub(suint_mul(c.w1, v[3]));
        b3 = b3.wrapping_sub(suint_mul(c.w5, v[3]));
        b0 = b0
            .wrapping_add(suint_mul(c.w5, v[5]))
            .wrapping_add(suint_mul(c.w7, v[7]));
        b1 = b1
            .wrapping_sub(suint_mul(c.w1, v[5]))
            .wrapping_sub(suint_mul(c.w5, v[7]));
        b2 = b2
            .wrapping_add(suint_mul(c.w7, v[5]))
            .wrapping_add(suint_mul(c.w3, v[7]));
        b3 = b3
            .wrapping_add(suint_mul(c.w3, v[5]))
            .wrapping_sub(suint_mul(c.w1, v[7]));
        [
            (a0.wrapping_add(b0) as i32 >> shift) as i16,
            (a1.wrapping_add(b1) as i32 >> shift) as i16,
            (a2.wrapping_add(b2) as i32 >> shift) as i16,
            (a3.wrapping_add(b3) as i32 >> shift) as i16,
            (a3.wrapping_sub(b3) as i32 >> shift) as i16,
            (a2.wrapping_sub(b2) as i32 >> shift) as i16,
            (a1.wrapping_sub(b1) as i32 >> shift) as i16,
            (a0.wrapping_sub(b0) as i32 >> shift) as i16,
        ]
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[allow(clippy::needless_range_loop)] // 2D column/row indexing is the point here
    fn butterflies_match_scalar() {
        use core::arch::x86_64::*;
        let mut state = 0xB0FFu32;
        for iter in 0..256 {
            let mut rows = [[0i16; 8]; 8];
            for row in rows.iter_mut() {
                fill_i16(row, &mut state);
            }
            // expected[j][c] = output j of column c
            let mut expect = [[0i16; 8]; 8];
            for col in 0..8 {
                let v: [i32; 8] = std::array::from_fn(|r| rows[r][col] as i32);
                let out = scalar_butterfly_col(v, C10, 16384, 15);
                for j in 0..8 {
                    expect[j][col] = out[j];
                }
            }
            let rows_mm: [__m128i; 8] = std::array::from_fn(|r| {
                // SAFETY: rows[r] is a valid 16-byte buffer.
                unsafe { _mm_loadu_si128(rows[r].as_ptr() as *const __m128i) }
            });
            // SAFETY: SSE2 verified by target_arch.
            let got = unsafe { butterfly_sse2::<15>(rows_mm, _mm_set1_epi32(16384)) };
            for j in 0..8 {
                let mut tmp = [0i16; 8];
                // SAFETY: store into a local 16-byte buffer.
                unsafe { _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, got[j]) };
                assert_eq!(tmp, expect[j], "sse2 butterfly iter={iter} j={j}");
            }
        }
    }

    #[test]
    fn permutation_tables_match_c() {
        let mut p = [0u8; 64];
        ff_init_scantable_permutation(&mut p, FF_IDCT_PERM_NONE);
        for (i, &v) in p.iter().enumerate() {
            assert_eq!(v, i as u8, "none {i}");
        }
        ff_init_scantable_permutation(&mut p, FF_IDCT_PERM_TRANSPOSE);
        for (i, &v) in p.iter().enumerate() {
            assert_eq!(v, (((i & 7) << 3) | (i >> 3)) as u8, "transpose {i}");
        }
        ff_init_scantable_permutation(&mut p, FF_IDCT_PERM_LIBMPEG2);
        for (i, &v) in p.iter().enumerate() {
            assert_eq!(
                v,
                ((i & 0x38) | ((i & 6) >> 1) | ((i & 1) << 2)) as u8,
                "libmpeg2 {i}"
            );
        }
        ff_init_scantable_permutation(&mut p, FF_IDCT_PERM_PARTTRANS);
        for (i, &v) in p.iter().enumerate() {
            assert_eq!(
                v,
                ((i & 0x24) | ((i & 3) << 3) | ((i >> 3) & 3)) as u8,
                "parttrans {i}"
            );
        }
        // Unknown type: table unchanged.
        let before = p;
        ff_init_scantable_permutation(&mut p, 99);
        assert_eq!(p, before, "unknown perm type must not touch the table");

        // ff_permute_scantable: dst[i] = permutation[src[i]]
        let mut src = [0u8; 64];
        for (i, v) in src.iter_mut().enumerate() {
            *v = (63 - i) as u8;
        }
        let perm: [u8; 64] = std::array::from_fn(|i| (((i & 7) << 3) | (i >> 3)) as u8);
        let mut dst = [0u8; 64];
        ff_permute_scantable(&mut dst, &src, &perm);
        for i in 0..64 {
            assert_eq!(dst[i], perm[src[i] as usize], "permute {i}");
        }
    }

    #[test]
    fn proresdsp_init_context() {
        for bits in [10i32, 12] {
            let ctx = ff_proresdsp_init(bits);
            assert_eq!(ctx.idct_permutation_type, FF_IDCT_PERM_NONE);
            for (i, &v) in ctx.idct_permutation.iter().enumerate() {
                assert_eq!(v, i as u8, "bits={bits} {i}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "bits_per_raw_sample must be 10 or 12")]
    fn proresdsp_init_rejects_other_bit_depths() {
        let _ = ff_proresdsp_init(8);
    }
}
