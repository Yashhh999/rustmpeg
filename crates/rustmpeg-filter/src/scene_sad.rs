//! `libavfilter/scene_sad.c` + `libavfilter/scene_sad.h` (FFmpeg release/9.1)
//! — literal port of the scene-change SAD kernels and the bit-depth dispatch.
//!
//! # Coverage
//!
//! * [`ff_scene_sad_c`] — 8-bit sum-of-absolute-differences kernel
//!   (`void ff_scene_sad_c(SCENE_SAD_PARAMS)`).
//! * [`ff_scene_sad16_c`] — 16-bit kernel (native-endian `u16` samples).
//! * [`ff_scene_sad_get_fn`] — depth dispatch: `depth <= 8` -> 8-bit,
//!   `depth <= 16` -> 16-bit, else `None` (C `NULL`). The x86 SIMD override
//!   (`ff_scene_sad_get_fn_x86`, guarded by `ARCH_X86 && HAVE_X86ASM`) is not
//!   ported.
//! * [`SceneSadFn`] — the `ff_scene_sad_fn` callback typedef.
//!
//! # Calling model (`vf_scdet.c`, `vf_minterpolate.c`)
//!
//! `vf_scdet.c` (`config_input`): `s->sad = ff_scene_sad_get_fn(s->bitdepth)`
//! where `bitdepth = desc->comp[0].depth + desc->comp[0].shift`; a `NULL`
//! return fails with `AVERROR(EINVAL)`. Per plane (`get_scene_score`):
//!
//! ```text
//! s->sad(prev->data[plane], prev->linesize[plane],
//!        frame->data[plane], frame->linesize[plane],
//!        s->width[plane], s->height[plane], &plane_sad);
//! ```
//!
//! with `width[plane] = av_image_get_linesize(format, w, plane) >> (bitdepth > 8)`
//! (SAMPLES, not bytes) and `height[plane] = h >> log2_chroma_h` for chroma
//! planes. `vf_minterpolate.c` (`detect_scene_change`) calls
//! `mi_ctx->sad(p1, linesize1, p2, linesize2, input->w, input->h, &sad)` on
//! the luma plane only. Both then normalize:
//! `mafd = (double)sad * 100 / count / (1 << bitdepth)`.
//!
//! # Traps
//!
//! * **The 16-bit kernel divides the BYTE stride by 2** (`stride1 /= 2`,
//!   `ptrdiff_t` division truncating toward zero) and then advances the
//!   `uint16_t *` by that ELEMENT count. An odd byte stride therefore steps
//!   `2 * (stride / 2) = stride - 1` bytes per row, not `stride`: stride 9
//!   steps 8 bytes/row, stride 1 steps 0 (every row reads row 0). The 8-bit
//!   kernel has no division.
//! * Both kernels accumulate in `uint64_t` with C unsigned wrapping
//!   ([`u64::wrapping_add`]). The per-sample difference is computed in
//!   `int` (the `uint8_t` / `uint16_t` operands integer-promote), so
//!   `FFABS` is exact for every sample value: `|diff| <= 255` (8-bit) /
//!   `65535` (16-bit), never `INT_MIN`.
//! * The 16-bit kernel reinterprets the byte pointers as `uint16_t *` and
//!   reads **native-endian** samples (little-endian on x86-64).
//! * Dispatch is on the component depth (+ shift for MSB-aligned formats):
//!   `depth <= 8` (including 0 and negatives) selects the 8-bit kernel,
//!   `9..=16` the 16-bit one, `>= 17` returns `None`.
//! * Negative `width` or `height`: the C loops never execute and `*sum = 0`
//!   (the row pointers still advance, but nothing is read). `*sum` is
//!   written unconditionally at the end of both kernels — even when the
//!   loops run zero times.
//!
//! # Limits
//!
//! * The architecture SIMD override (`ff_scene_sad_get_fn_x86`) is not ported
//!   (it belongs to `rustmpeg-simd`). The scalar C reference is the oracle;
//!   the configured tree has `ARCH_X86 0` / `HAVE_X86ASM 0` (and
//!   `scene_sad.c` reaches `config.h` only transitively via
//!   `avfilter.h` -> `libavutil/internal.h`, so the guards evaluate to 0
//!   either way).
//! * Strides are `isize` (C `ptrdiff_t`) but must be non-negative: a
//!   negative stride walks before the slice start and panics on indexing
//!   (C: out-of-buffer read). Every caller passes an `AVFrame` linesize
//!   `>= 0`.
//! * `width` / `height` are `isize` (C `ptrdiff_t`); the C loop counters
//!   are `int`, so dimensions `> INT_MAX` are not representable (no caller
//!   has them).
//! * The u64 accumulator wrap regime (`width * height * 255 >= 2^64` for
//!   8-bit, `width * height * 65535 >= 2^64` for 16-bit) is unreachable
//!   with real buffers; `wrapping_add` preserves the C semantics should it
//!   ever occur. The oracle exercises the u32-overflow regime instead
//!   (sums `> 2^32`).
//! * Out-of-range slice accesses panic (C has no bounds check).
//!
//! # Cross-reference
//!
//! Several filter ports keep private `scene_sad*` copies — `filters23`
//! (greyedge), `filters34` (scdet), `filters37`, `filters41` (msad),
//! `filters47` (minterpolate), `filters50` (select) — some with non-literal
//! clamping (`.get(..).unwrap_or(0)`) or u32 accumulators. This module is
//! the bit-exact reference. The oracle fixture lives at
//! `tests/fixtures/scene_sad_oracle.txt` (see
//! `tests/oracle_filter_scene_sad.rs`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::doc_markdown
)]

/// `ff_scene_sad_fn` (`scene_sad.h`):
/// `typedef void (*ff_scene_sad_fn)(SCENE_SAD_PARAMS)`.
///
/// `src1` / `src2` are raw native-endian sample bytes (one byte per sample
/// for the 8-bit kernel, two for the 16-bit one); `stride1` / `stride2` are
/// BYTE strides (C `ptrdiff_t`, `>= 0`); `width` / `height` are the sample
/// rectangle (C `ptrdiff_t`, may be `<= 0`). The kernel writes the sum
/// through `sum` unconditionally.
pub type SceneSadFn = fn(
    src1: &[u8],
    stride1: isize,
    src2: &[u8],
    stride2: isize,
    width: isize,
    height: isize,
    sum: &mut u64,
);

/// `void ff_scene_sad_c(SCENE_SAD_PARAMS)` — 8-bit SAD kernel.
///
/// Sum of `FFABS(src1[x] - src2[x])` over `width` x `height`, advancing the
/// row pointers by `stride1` / `stride2` bytes per row. The accumulator is
/// `uint64_t` (C unsigned wrapping, see module docs).
pub fn ff_scene_sad_c(
    src1: &[u8],
    stride1: isize,
    src2: &[u8],
    stride2: isize,
    width: isize,
    height: isize,
    sum: &mut u64,
) {
    let mut sad = 0u64;
    let mut row1 = 0isize;
    let mut row2 = 0isize;
    for _y in 0..height {
        for x in 0..width {
            let d = i32::from(src1[row1.wrapping_add(x) as usize])
                - i32::from(src2[row2.wrapping_add(x) as usize]);
            sad = sad.wrapping_add(u64::from(d.unsigned_abs()));
        }
        row1 = row1.wrapping_add(stride1);
        row2 = row2.wrapping_add(stride2);
    }
    *sum = sad;
}

/// `void ff_scene_sad16_c(SCENE_SAD_PARAMS)` — 16-bit SAD kernel.
///
/// The byte strides are halved (`stride1 /= 2`, truncating toward zero) and
/// the row pointers advance by that ELEMENT count; samples are read as
/// native-endian `u16`. See the module docs for the odd-stride trap.
pub fn ff_scene_sad16_c(
    src1: &[u8],
    stride1: isize,
    src2: &[u8],
    stride2: isize,
    width: isize,
    height: isize,
    sum: &mut u64,
) {
    let mut sad = 0u64;
    // C: `stride1 /= 2;` — ptrdiff_t division, truncates toward zero.
    let s1 = stride1 / 2;
    let s2 = stride2 / 2;
    let mut row1 = 0isize;
    let mut row2 = 0isize;
    for _y in 0..height {
        for x in 0..width {
            let e1 = row1.wrapping_add(x);
            let e2 = row2.wrapping_add(x);
            let b1 = e1.wrapping_mul(2) as usize;
            let b2 = e2.wrapping_mul(2) as usize;
            let a = i32::from(u16::from_ne_bytes([src1[b1], src1[b1 + 1]]));
            let b = i32::from(u16::from_ne_bytes([src2[b2], src2[b2 + 1]]));
            sad = sad.wrapping_add(u64::from((a - b).unsigned_abs()));
        }
        row1 = row1.wrapping_add(s1);
        row2 = row2.wrapping_add(s2);
    }
    *sum = sad;
}

/// `ff_scene_sad_fn ff_scene_sad_get_fn(int depth)` — bit-depth dispatch.
///
/// `depth <= 8` -> [`ff_scene_sad_c`], `depth <= 16` -> [`ff_scene_sad16_c`],
/// else `None` (C `NULL`; `vf_scdet.c` / `vf_minterpolate.c` then fail with
/// `AVERROR(EINVAL)`). The `ARCH_X86 && HAVE_X86ASM` SIMD override is not
/// ported.
pub fn ff_scene_sad_get_fn(depth: i32) -> Option<SceneSadFn> {
    if depth <= 8 {
        Some(ff_scene_sad_c)
    } else if depth <= 16 {
        Some(ff_scene_sad16_c)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call8(
        src1: &[u8],
        s1: isize,
        src2: &[u8],
        s2: isize,
        w: isize,
        h: isize,
    ) -> u64 {
        let mut sum = 0;
        ff_scene_sad_c(src1, s1, src2, s2, w, h, &mut sum);
        sum
    }

    fn call16(
        src1: &[u8],
        s1: isize,
        src2: &[u8],
        s2: isize,
        w: isize,
        h: isize,
    ) -> u64 {
        let mut sum = 0;
        ff_scene_sad16_c(src1, s1, src2, s2, w, h, &mut sum);
        sum
    }

    #[test]
    fn dispatch_matches_bit_depth() {
        // The same 4 bytes: 8-bit [0xff,0xff,0,0] vs 16-bit LE [0xffff,0].
        let src1 = [0xffu8, 0xff, 0, 0];
        let src2 = [0u8; 4];
        let s8 = call8(&src1, 2, &src2, 2, 2, 1);
        assert_eq!(s8, 510);
        let s16 = call16(&src1, 2, &src2, 2, 2, 1);
        assert_eq!(s16, 65535);
        assert_ne!(s8, s16, "test buffers must discriminate the kernels");
        for depth in [-100, -1, 0, 1, 7, 8] {
            let f = ff_scene_sad_get_fn(depth).expect("depth <= 8");
            let mut s = 0;
            f(&src1, 2, &src2, 2, 2, 1, &mut s);
            assert_eq!(s, s8, "depth {depth} must select the 8-bit kernel");
        }
        for depth in [9, 10, 12, 14, 16] {
            let f = ff_scene_sad_get_fn(depth).expect("9 <= depth <= 16");
            let mut s = 0;
            f(&src1, 2, &src2, 2, 2, 1, &mut s);
            assert_eq!(s, s16, "depth {depth} must select the 16-bit kernel");
        }
        for depth in [17, 32, 64, 255, 1000] {
            assert!(
                ff_scene_sad_get_fn(depth).is_none(),
                "depth {depth} must return NULL"
            );
        }
    }

    #[test]
    fn odd_byte_stride_halves_to_element_step() {
        // stride 9 -> 9/2 = 4 elements -> 8 bytes/row (NOT 9).
        // Row 0: u16 LE 1 at byte 0; row 1: u16 LE 2 at byte 8.
        let mut src1 = [0u8; 12];
        src1[0] = 1;
        src1[8] = 2;
        let src2 = [0u8; 12];
        // A byte-step-9 reading would take row 1 from bytes 9..11 = 0 -> 1.
        assert_eq!(call16(&src1, 9, &src2, 9, 1, 2), 3);
    }

    #[test]
    fn stride_one_16bit_collapses_rows() {
        // stride 1 -> 1/2 = 0 elements -> every row reads row 0.
        let src1 = [0x03u8, 0x00, 0x00, 0x00]; // u16 LE [3, 0]
        let src2 = [0u8; 4];
        assert_eq!(call16(&src1, 1, &src2, 1, 2, 5), 5 * 3);
    }

    #[test]
    fn zero_stride_repeats_first_row() {
        let src1 = [0u8, 1, 2, 3];
        let src2 = [0u8; 4];
        assert_eq!(call8(&src1, 0, &src2, 0, 4, 10), 10 * 6);
        // 16-bit: u16 LE [0x0100, 0x0302] = [256, 770].
        assert_eq!(call16(&src1, 0, &src2, 0, 2, 10), 10 * (256 + 770));
    }

    #[test]
    fn negative_or_zero_dims_return_zero() {
        let src = [0xffu8; 64];
        for (w, h) in [
            (-1, 5),
            (5, -1),
            (-3, -2),
            (0, 0),
            (0, 5),
            (5, 0),
            (-100, 100),
        ] {
            // *sum is written unconditionally (C stores 0 here).
            let mut s = 12345u64;
            ff_scene_sad_c(&src, 8, &src, 8, w, h, &mut s);
            assert_eq!(s, 0, "8-bit w {w} h {h}");
            let mut s = 12345u64;
            ff_scene_sad16_c(&src, 8, &src, 8, w, h, &mut s);
            assert_eq!(s, 0, "16-bit w {w} h {h}");
        }
    }

    #[test]
    fn stride_smaller_than_width_overlaps_rows() {
        // width 8, height 2, stride 4: row 1 starts 4 bytes into row 0.
        let src1 = [0u8, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
        let src2 = [0u8; 12];
        assert_eq!(call8(&src1, 4, &src2, 4, 8, 2), 4 + 12);
    }

    #[test]
    fn accumulator_is_u64_not_u32() {
        // 8-bit: 65536 * 258 * 255 = 4,311,613,440 > 2^32
        // (a u32 accumulator would wrap to 16,646,144).
        let src1 = vec![0xffu8; 65536];
        let src2 = vec![0u8; 65536];
        assert_eq!(
            call8(&src1, 0, &src2, 0, 65536, 258),
            65536u64 * 258 * 255
        );
        // 16-bit: 256 * 257 * 65535 = 4,311,672,320 > 2^32.
        let src1 = vec![0xffu8; 512];
        let src2 = vec![0u8; 512];
        assert_eq!(
            call16(&src1, 0, &src2, 0, 256, 257),
            256u64 * 257 * 65535
        );
    }

    #[test]
    fn identical_buffers_are_zero() {
        let line8: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
        assert_eq!(call8(&line8, 1000, &line8, 1000, 1000, 1), 0);
        let line16: Vec<u8> = (0..=65535u16)
            .flat_map(u16::to_ne_bytes)
            .take(2000)
            .collect();
        assert_eq!(call16(&line16, 2000, &line16, 2000, 1000, 1), 0);
    }
}
