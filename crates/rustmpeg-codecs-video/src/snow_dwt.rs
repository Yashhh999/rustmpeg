//! Clean-room port of `libavcodec/snow_dwt.c` and `libavcodec/snow_dwt.h`
//! (FFmpeg release/9.1) — the spatial discrete wavelet transform used by
//! the Snow codec (`libavcodec/snowdec.c`, `libavcodec/snowenc.c`).
//!
//! # What is ported
//!
//! * `ff_slice_buffer_init` / `ff_slice_buffer_load_line` /
//!   `ff_slice_buffer_release` / `ff_slice_buffer_flush` /
//!   `ff_slice_buffer_destroy` and the `slice_buffer_get_line` macro —
//!   the line pool that lets the decoder run the IDWT slice by slice.
//! * The 5/3 (reversible) and 9/7 (irreversible) *decompose* kernels
//!   (`ff_spatial_dwt`): `lift` / `liftS`, the horizontal/vertical
//!   lifting stages and the mirror-boundary spatial loops.
//! * The 5/3 and 9/7 *compose* (inverse) kernels, both flat
//!   (`ff_spatial_idwt`) and slice-buffered
//!   (`ff_spatial_idwt_buffered_init` / `ff_spatial_idwt_buffered_slice`).
//! * The motion-estimation DWT scoring functions `ff_w53_32_c` /
//!   `ff_w97_32_c` (and the 8/16-wide static variants) plus
//!   `ff_dsputil_init_dwt`.
//! * `ff_snow_inner_add_yblock_c` (declared in `snow_dwt.h`, defined in
//!   `snow.c`; required by `ff_dwt_init`).
//! * The `snow_dwt.h` inline helpers used by the x86 SIMD kernels
//!   (`snow_interleave_line_header` / `_footer`,
//!   `snow_horizontal_compose_lift_lead_out` / `_liftS_lead_out`).
//! * `ff_dwt_init` (scalar C dispatch; `ff_dwt_init_x86` SIMD dispatch is
//!   out of scope — see *Documented limits*).
//!
//! # Bit-exactness contract
//!
//! Every integer operation is a literal translation of the C `int`
//! arithmetic.  Upstream `snow_dwt.c` uses plain signed `int`, so
//! overflowing intermediates are undefined behaviour; the reference
//! oracle is therefore compiled with `-fwrapv` (well-defined
//! two's-complement wrapping) and this port uses `wrapping_*` everywhere
//! so the results are identical for *all* inputs, including the
//! edge-value fixtures.  Real Snow usage never overflows (see
//! *Documented limits*).  Right shifts are arithmetic (Rust `>>` on
//! `i32`/`i16` == C `>>` on `int`); signed division truncates toward
//! zero in both languages.  Stores to `IDWTELEM` (`i16`) truncate
//! exactly like the C assignment (`v as i16`), and — critically — a
//! value that is stored and then re-read (e.g. the fused
//! `b2[x] -= ..; b1[x] += ..` loop) is re-read *after* truncation,
//! matching C.
//!
//! # Safe-Rust strategy (the crate forbids `unsafe`)
//!
//! The C code walks raw pointers whose `dst`/`src`/`ref` arguments alias
//! arbitrarily.  This port replaces pointers with element offsets into
//! flat slices:
//!
//! * Horizontal lifting stages (`lift` / `liftS`) take separate
//!   `dst: &mut [T]` / `src: &[T]` / `ref: &[T]` slices.  Where the C
//!   aliases `dst` and `ref` inside one allocation (always disjoint
//!   ranges split at `w2 = (width+1)>>1`) the caller uses
//!   `split_at_mut`, which reproduces the C element-by-element semantics
//!   exactly.
//! * Vertical stages and the spatial loops access one flat buffer through
//!   element offsets, reading before writing each element (the same
//!   order as C), so aliasing lines (mirror boundaries can map several
//!   logical rows to the same physical row) is bit-exact.
//! * `SliceBuffer` stores pooled lines in one flat `Vec<i16>` and hands
//!   out *slot indices* (the C `IDWTELEM*` surrogates) instead of
//!   pointers, so no aliasing `&mut` is ever created.
//!
//! # Documented limits / deliberate deviations
//!
//! * `ff_dwt_init_x86` (MMX/SSE2/AVX2 dispatch) is not ported; only the
//!   scalar C kernels are provided, which are the bit-exactness oracle.
//! * `MPVEncContext*` (unused by every `w53`/`w97` function) is dropped
//!   from the Rust signatures; `MECmpContext` is mirrored locally with
//!   just the `w53[6]`/`w97[6]` fields `ff_dsputil_init_dwt` touches.
//! * `slice_buffer.base_buffer` is stored-but-never-read upstream (a dead
//!   field); the parameter is dropped.
//! * `DwtCompose.b0..b3` are `i32` pointer surrogates: *slot indices* in
//!   the buffered path, *element offsets* in the flat path (the C struct
//!   holds raw pointers in both cases).
//! * `w_c` reads uninitialised stack `tmp` when `h != w` (upstream quirk;
//!   real usage is `w == h`, cf. `av_assert1(w == h)`).  The port
//!   zero-initialises `tmp`/`tmp2`, matching the gcc oracle built with
//!   `-ftrivial-auto-var-init=zero`.
//! * The C oracle is compiled with `-fwrapv`: upstream `snow_dwt.c` uses
//!   plain signed `int` arithmetic, so overflowing intermediates are
//!   undefined behaviour that gcc exploits (the whole-expression result
//!   can differ from the step-by-step wrapped result).  Real Snow usage
//!   never overflows (8-bit pixels scaled by `1 << FRAC_BITS`, bounded
//!   coefficients), so `-fwrapv` is faithful to the real codec and makes
//!   the edge-value fixtures well-defined wrapping, matching the Rust
//!   `wrapping_*` operations bit-for-bit.
//! * Invalid `type` values other than `DWT_97`/`DWT_53`/`2` would hang
//!   the C `while` loops (no switch case advances the state); the port
//!   breaks out instead.  Snow only ever uses 0/1.
//! * `av_assert0` panics (C `abort()`); `av_assert1`/`av_assert2` are
//!   `debug_assert!` (C compiles them out at `ASSERT_LEVEL == 0`).
//!
//! # Oracle
//!
//! `tests/oracle_video_snow_dwt.rs` replays a 10800-case table against
//! FNV-1a-64 hashes produced by the *verbatim* FFmpeg release/9.1
//! `snow_dwt.c` compiled with gcc 15.2.0 `-fwrapv` (`-O2` and `-O0`,
//! identical output), plus round-trip and live-ffmpeg checks.

#![allow(non_snake_case)]
// The kernels are a 1:1 translation of the C reference: identifiers mirror
// the C (`b0`, `b1`, `w2`, ...), offsets are `i32` like C `int`, and the
// arithmetic is wrapping.  These lints are inherent to that translation.
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::unnecessary_cast,
    clippy::unused_unit
)]

// ============================================================================
// Constants and types (snow_dwt.h)
// ============================================================================

/// `DWTELEM` — decompose-side sample type (`int`).
pub type DWTELEM = i32;
/// `IDWTELEM` — compose-side sample type (`short`).
pub type IDWTELEM = i16;

/// `MAX_DECOMPOSITIONS`.
pub const MAX_DECOMPOSITIONS: i32 = 8;

/// `DWT_97` — irreversible 9/7 transform.
pub const DWT_97: i32 = 0;
/// `DWT_53` — reversible 5/3 transform.
pub const DWT_53: i32 = 1;

// `snow_dwt.h` lifting constants.
pub const W_AM: i32 = 3;
pub const W_AO: i32 = 0;
pub const W_AS: i32 = 1;
pub const W_BM: i32 = 1;
pub const W_BO: i32 = 8;
pub const W_BS: i32 = 4;
pub const W_CM: i32 = 1;
pub const W_CO: i32 = 0;
pub const W_CS: i32 = 0;
pub const W_DM: i32 = 3;
pub const W_DO: i32 = 4;
pub const W_DS: i32 = 3;

// `snow.h` constants needed by ff_snow_inner_add_yblock_c.
const FRAC_BITS: i32 = 4;
const LOG2_OBMC_MAX: i32 = 6;

/// `FFMIN(a, b)`.
#[inline]
fn ffmin(a: i32, b: i32) -> i32 {
    if a > b {
        b
    } else {
        a
    }
}

/// `avpriv_mirror(x, w)` (libavutil/internal.h) — mirror without the modulo.
///
/// Verbatim from FFmpeg release/9.1:
/// ```c
/// if (!w) return 0;
/// while ((unsigned)x > (unsigned)w) { x = -x; if (x < 0) x += 2 * w; }
/// return x;
/// ```
#[inline]
fn avpriv_mirror(mut x: i32, w: i32) -> i32 {
    if w == 0 {
        return 0;
    }
    while (x as u32) > (w as u32) {
        x = -x;
        if x < 0 {
            x += 2 * w;
        }
    }
    x
}

// ============================================================================
// DWTCompose (snow_dwt.h)
// ============================================================================

/// `DWTCompose`.  `b0..b3` are pointer surrogates: *slot indices* into the
/// `SliceBuffer` pool in the buffered path, *element offsets* into the flat
/// buffer in the non-buffered path (C holds raw `IDWTELEM*` in both cases).
#[derive(Clone, Copy, Default, Debug)]
pub struct DwtCompose {
    pub b0: i32,
    pub b1: i32,
    pub b2: i32,
    pub b3: i32,
    pub y: i32,
}

// ============================================================================
// slice_buffer (snow_dwt.h / snow_dwt.c)
// ============================================================================

/// `slice_buffer` — line pool that minimises cache footprint during the
/// sliced IDWT.  The C struct keeps one `malloc` per line; this port keeps
/// one flat `Vec<i16>` of `data_count * line_width` samples and hands out
/// slot indices (`-1` == free / NULL).
pub struct SliceBuffer {
    /// `line` — per-logical-line slot index, `-1` when not resident.
    line: Vec<i32>,
    /// `data_stack` — LIFO of free slot indices.
    data_stack: Vec<i32>,
    data_stack_top: i32,
    line_count: i32,
    line_width: i32,
    data_count: i32,
    /// Pooled line storage (`data_count * line_width` samples).
    pool: Vec<i16>,
}

impl SliceBuffer {
    /// Empty (destroyed) slice buffer, as after `ff_slice_buffer_destroy`.
    pub fn new() -> Self {
        Self {
            line: Vec::new(),
            data_stack: Vec::new(),
            data_stack_top: -1,
            line_count: 0,
            line_width: 0,
            data_count: 0,
            pool: Vec::new(),
        }
    }

    /// `ff_slice_buffer_init`.  Returns `AVERROR(ENOMEM)` (= `-12`) on
    /// allocation failure (never in practice).  The C `base_buffer`
    /// parameter is stored-but-never-read upstream and is dropped.
    pub fn init(&mut self, line_count: i32, max_allocated_lines: i32, line_width: i32) -> Result<(), i32> {
        if line_count < 0 || max_allocated_lines < 0 || line_width < 0 {
            return Err(-12); // AVERROR(ENOMEM)
        }
        self.line_count = line_count;
        self.line_width = line_width;
        self.data_count = max_allocated_lines;
        self.line = vec![-1i32; line_count as usize];
        self.data_stack = vec![0i32; max_allocated_lines as usize];
        for (i, slot) in self.data_stack.iter_mut().enumerate() {
            *slot = i as i32;
        }
        self.data_stack_top = max_allocated_lines - 1;
        self.pool = vec![0i16; (max_allocated_lines as usize) * (line_width as usize)];
        Ok(())
    }

    /// `ff_slice_buffer_load_line`.  Returns the slot index for `line`,
    /// popping a free slot from the pool (panics if the pool is exhausted,
    /// matching `av_assert0(buf->data_stack_top >= 0)`).
    pub fn load_line(&mut self, line: i32) -> i32 {
        assert!(self.data_stack_top >= 0, "slice_buffer: data_stack_top >= 0");
        let li = line as usize;
        if self.line[li] != -1 {
            return self.line[li];
        }
        let slot = self.data_stack[self.data_stack_top as usize];
        self.data_stack_top -= 1;
        self.line[li] = slot;
        slot
    }

    /// `ff_slice_buffer_release`.
    pub fn release_line(&mut self, line: i32) {
        debug_assert!(line >= 0 && line < self.line_count);
        debug_assert!(self.line[line as usize] != -1);
        let li = line as usize;
        let slot = self.line[li];
        self.data_stack_top += 1;
        self.data_stack[self.data_stack_top as usize] = slot;
        self.line[li] = -1;
    }

    /// `ff_slice_buffer_flush`.
    pub fn flush(&mut self) {
        if self.line.is_empty() {
            return; // C: if (!buf->line) return;
        }
        for i in 0..self.line_count {
            if self.line[i as usize] != -1 {
                self.release_line(i);
            }
        }
    }

    /// `ff_slice_buffer_destroy`.
    pub fn destroy(&mut self) {
        self.flush();
        self.line.clear();
        self.data_stack.clear();
        self.pool.clear();
        self.data_stack_top = -1;
        self.data_count = 0;
        self.line_count = 0;
        self.line_width = 0;
    }

    /// `slice_buffer_get_line(slice_buf, line_num)` — returns the slot
    /// index, loading the line from the pool on first use.
    #[inline]
    pub fn get_line(&mut self, line: i32) -> i32 {
        let li = line as usize;
        if self.line[li] != -1 {
            self.line[li]
        } else {
            self.load_line(line)
        }
    }

    /// Element offset of a slot in the pool.
    #[inline]
    pub fn line_off(&self, slot: i32) -> usize {
        (slot as usize) * (self.line_width as usize)
    }

    /// Mutable view of the pooled line storage.
    #[inline]
    pub fn pool_mut(&mut self) -> &mut [i16] {
        &mut self.pool
    }

    /// Immutable view of the pooled line storage.
    #[inline]
    pub fn pool(&self) -> &[i16] {
        &self.pool
    }

    /// `line_count` accessor.
    #[inline]
    pub fn line_count(&self) -> i32 {
        self.line_count
    }

    /// `line_width` accessor.
    #[inline]
    pub fn line_width(&self) -> i32 {
        self.line_width
    }

    /// `data_stack_top` accessor (oracle / debugging).
    #[inline]
    pub fn data_stack_top(&self) -> i32 {
        self.data_stack_top
    }

    /// `line[line]` slot accessor (`-1` == not resident).
    #[inline]
    pub fn line_slot(&self, line: i32) -> i32 {
        self.line[line as usize]
    }

    /// `data_stack[i]` slot accessor.
    #[inline]
    pub fn data_stack_slot(&self, i: i32) -> i32 {
        self.data_stack[i as usize]
    }
}

impl Default for SliceBuffer {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// SnowDWTContext (snow_dwt.h) — scalar C dispatch
// ============================================================================

/// `vertical_compose97i` function pointer: pooled lines addressed by
/// element offsets into a flat `i16` buffer.
pub type VerticalCompose97iFn = fn(&mut [i16], usize, usize, usize, usize, usize, usize, i32);
/// `horizontal_compose97i` function pointer.
pub type HorizontalCompose97iFn = fn(&mut [i16], usize, &mut [i16], i32);
/// `inner_add_yblock` function pointer.  `lines` is the flat `i16` pool and
/// `line_offsets[y]` the element offset of row `y` (the C `IDWTELEM*const*`).
pub type InnerAddYblockFn = fn(
    &[u8],
    i32,
    [&[u8]; 4],
    i32,
    i32,
    i32,
    i32,
    &mut [i16],
    &[usize],
    i32,
    &mut [u8],
);

/// `SnowDWTContext`.  Upstream this carries function pointers so the x86
/// SIMD kernels can be swapped in; this port installs the scalar C kernels
/// (`ff_dwt_init`), which are the bit-exactness reference.
pub struct SnowDWTContext {
    pub vertical_compose97i: VerticalCompose97iFn,
    pub horizontal_compose97i: HorizontalCompose97iFn,
    pub inner_add_yblock: InnerAddYblockFn,
}

impl SnowDWTContext {
    /// Convenience constructor equivalent to `ff_dwt_init`.
    pub fn new() -> Self {
        let mut c = Self {
            vertical_compose97i: snow_vertical_compose97i,
            horizontal_compose97i: snow_horizontal_compose97i,
            inner_add_yblock: ff_snow_inner_add_yblock_c,
        };
        ff_dwt_init(&mut c);
        c
    }
}

impl Default for SnowDWTContext {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Decompose lifting primitives (snow_dwt.c, static)
// ============================================================================

/// `LIFT(src, ref, inv)` = `src + (inv ? -ref : +ref)`.
#[inline]
fn lift_op(src: i32, r: i32, inverse: i32) -> i32 {
    if inverse != 0 {
        src.wrapping_sub(r)
    } else {
        src.wrapping_add(r)
    }
}

/// `lift` — one horizontal lifting step.  `dst`/`src`/`ref` are slices
/// positioned at the C pointer arguments; `dst_step`/`src_step`/`ref_step`
/// are the C strides.  `ref` is never advanced (C advances only `dst` and
/// `src` after the left mirror).
#[allow(clippy::too_many_arguments)]
#[inline]
fn lift(
    dst: &mut [i32],
    src: &[i32],
    r#ref: &[i32],
    dst_step: i32,
    src_step: i32,
    ref_step: i32,
    width: i32,
    mul: i32,
    add: i32,
    shift: i32,
    highpass: i32,
    inverse: i32,
) {
    let mirror_left = highpass == 0;
    let mirror_right = ((width & 1) ^ highpass) != 0;
    let w = (width >> 1) - 1 + (highpass & width);
    let dst_step = dst_step as usize;
    let src_step = src_step as usize;
    let ref_step = ref_step as usize;
    let mut d = 0usize;
    let mut s = 0usize;
    if mirror_left {
        let r = (mul.wrapping_mul(2).wrapping_mul(r#ref[0]).wrapping_add(add)) >> shift;
        dst[0] = lift_op(src[0], r, inverse);
        d += dst_step;
        s += src_step;
    }
    for i in 0..w as usize {
        let r = r#ref[i * ref_step].wrapping_add(r#ref[(i + 1) * ref_step]);
        let r = (mul.wrapping_mul(r).wrapping_add(add)) >> shift;
        dst[d + i * dst_step] = lift_op(src[s + i * src_step], r, inverse);
    }
    if mirror_right {
        let r = (mul.wrapping_mul(2).wrapping_mul(r#ref[w as usize * ref_step]).wrapping_add(add)) >> shift;
        dst[d + w as usize * dst_step] = lift_op(src[s + w as usize * src_step], r, inverse);
    }
}

/// `LIFTS(src, ref, inv, add, shift)` — the `liftS` macro body.  `ref` is
/// the already-computed `mul * (...) + add` expression.
#[inline]
fn lift_s_op(src: i32, r: i32, add: i32, shift: i32, inverse: i32) -> i32 {
    if inverse != 0 {
        src.wrapping_add(r.wrapping_add(4i32.wrapping_mul(src)) >> shift)
    } else {
        // -(((-16 * src + ref + add / 4 + 1 + (5 << 25)) / (5 * 4)) - (1 << 23))
        let num = (-16i32)
            .wrapping_mul(src)
            .wrapping_add(r)
            .wrapping_add(add / 4)
            .wrapping_add(1)
            .wrapping_add(5 << 25);
        num.wrapping_div(5 * 4).wrapping_sub(1 << 23).wrapping_neg()
    }
}

/// `liftS` — the 5/3-style lifting step with the `add`-bias macro.
/// `av_assert1(shift == 4)` upstream; `debug_assert` here.
#[allow(clippy::too_many_arguments)]
#[inline]
fn lift_s(
    dst: &mut [i32],
    src: &[i32],
    r#ref: &[i32],
    dst_step: i32,
    src_step: i32,
    ref_step: i32,
    width: i32,
    mul: i32,
    add: i32,
    shift: i32,
    highpass: i32,
    inverse: i32,
) {
    debug_assert_eq!(shift, 4);
    let mirror_left = highpass == 0;
    let mirror_right = ((width & 1) ^ highpass) != 0;
    let w = (width >> 1) - 1 + (highpass & width);
    let dst_step = dst_step as usize;
    let src_step = src_step as usize;
    let ref_step = ref_step as usize;
    let mut d = 0usize;
    let mut s = 0usize;
    if mirror_left {
        let r = mul.wrapping_mul(2).wrapping_mul(r#ref[0]).wrapping_add(add);
        dst[0] = lift_s_op(src[0], r, add, shift, inverse);
        d += dst_step;
        s += src_step;
    }
    for i in 0..w as usize {
        let r = r#ref[i * ref_step].wrapping_add(r#ref[(i + 1) * ref_step]);
        let r = mul.wrapping_mul(r).wrapping_add(add);
        dst[d + i * dst_step] = lift_s_op(src[s + i * src_step], r, add, shift, inverse);
    }
    if mirror_right {
        let r = mul.wrapping_mul(2).wrapping_mul(r#ref[w as usize * ref_step]).wrapping_add(add);
        dst[d + w as usize * dst_step] = lift_s_op(src[s + w as usize * src_step], r, add, shift, inverse);
    }
}

// ============================================================================
// 5/3 decompose (snow_dwt.c, static)
// ============================================================================

/// `horizontal_decompose53i`.
fn horizontal_decompose53i(b: &mut [i32], temp: &mut [i32], width: i32) {
    let width2 = width >> 1;
    let w2 = (width + 1) >> 1;
    for x in 0..width2 as usize {
        temp[x] = b[2 * x];
        temp[x + w2 as usize] = b[2 * x + 1];
    }
    if width & 1 != 0 {
        temp[width2 as usize] = b[2 * width2 as usize];
    }
    // lift(b + w2, temp + w2, temp,   1, 1, 1, width, -1, 0, 1, 1, 0);
    {
        let (_, b_hi) = b.split_at_mut(w2 as usize);
        let (t_lo, t_hi) = temp.split_at_mut(w2 as usize);
        lift(b_hi, t_hi, t_lo, 1, 1, 1, width, -1, 0, 1, 1, 0);
    }
    // lift(b,      temp,      b + w2, 1, 1, 1, width,  1, 2, 2, 0, 0);
    {
        let (b_lo, b_hi) = b.split_at_mut(w2 as usize);
        lift(b_lo, temp, b_hi, 1, 1, 1, width, 1, 2, 2, 0, 0);
    }
}

/// `vertical_decompose53iH0`.
fn vertical_decompose53i_h0(buf: &mut [i32], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = buf[b1 + i].wrapping_sub((buf[b0 + i].wrapping_add(buf[b2 + i])) >> 1);
        buf[b1 + i] = v;
    }
}

/// `vertical_decompose53iL0`.
fn vertical_decompose53i_l0(buf: &mut [i32], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = buf[b1 + i].wrapping_add((buf[b0 + i].wrapping_add(buf[b2 + i]).wrapping_add(2)) >> 2);
        buf[b1 + i] = v;
    }
}

/// `spatial_decompose53i`.
fn spatial_decompose53i(buffer: &mut [i32], temp: &mut [i32], width: i32, height: i32, stride: i32) {
    let mut b0 = avpriv_mirror(-2 - 1, height - 1).wrapping_mul(stride);
    let mut b1 = avpriv_mirror(-2, height - 1).wrapping_mul(stride);
    let mut y = -2i32;
    while y < height {
        let b2 = avpriv_mirror(y + 1, height - 1).wrapping_mul(stride);
        let b3 = avpriv_mirror(y + 2, height - 1).wrapping_mul(stride);
        if ((y + 1) as u32) < height as u32 {
            horizontal_decompose53i(&mut buffer[b2 as usize..b2 as usize + width as usize], temp, width);
        }
        if ((y + 2) as u32) < height as u32 {
            horizontal_decompose53i(&mut buffer[b3 as usize..b3 as usize + width as usize], temp, width);
        }
        if ((y + 1) as u32) < height as u32 {
            vertical_decompose53i_h0(buffer, b1, b2, b3, width);
        }
        if (y as u32) < height as u32 {
            vertical_decompose53i_l0(buffer, b0, b1, b2, width);
        }
        b0 = b2;
        b1 = b3;
        y += 2;
    }
}

// ============================================================================
// 9/7 decompose (snow_dwt.c, static)
// ============================================================================

/// `horizontal_decompose97i`.
fn horizontal_decompose97i(b: &mut [i32], temp: &mut [i32], width: i32) {
    let w2 = (width + 1) >> 1;
    // lift(temp + w2, b + 1, b,         1, 2, 2, width, W_AM, W_AO, W_AS, 1, 1);
    {
        let (_, t_hi) = temp.split_at_mut(w2 as usize);
        let b_shared = &*b;
        lift(t_hi, &b_shared[1..], b_shared, 1, 2, 2, width, W_AM, W_AO, W_AS, 1, 1);
    }
    // liftS(temp,     b,     temp + w2, 1, 2, 1, width, W_BM, W_BO, W_BS, 0, 0);
    {
        let (t_lo, t_hi) = temp.split_at_mut(w2 as usize);
        lift_s(t_lo, b, t_hi, 1, 2, 1, width, W_BM, W_BO, W_BS, 0, 0);
    }
    // lift(b + w2, temp + w2, temp,     1, 1, 1, width, W_CM, W_CO, W_CS, 1, 0);
    {
        let (_, b_hi) = b.split_at_mut(w2 as usize);
        let (t_lo, t_hi) = temp.split_at_mut(w2 as usize);
        lift(b_hi, t_hi, t_lo, 1, 1, 1, width, W_CM, W_CO, W_CS, 1, 0);
    }
    // lift(b,      temp,      b + w2,   1, 1, 1, width, W_DM, W_DO, W_DS, 0, 0);
    {
        let (b_lo, b_hi) = b.split_at_mut(w2 as usize);
        lift(b_lo, temp, b_hi, 1, 1, 1, width, W_DM, W_DO, W_DS, 0, 0);
    }
}

/// `vertical_decompose97iH0`.
fn vertical_decompose97i_h0(buf: &mut [i32], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = buf[b1 + i]
            .wrapping_sub((W_AM.wrapping_mul(buf[b0 + i].wrapping_add(buf[b2 + i])).wrapping_add(W_AO)) >> W_AS);
        buf[b1 + i] = v;
    }
}

/// `vertical_decompose97iH1`.
fn vertical_decompose97i_h1(buf: &mut [i32], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = buf[b1 + i]
            .wrapping_add((W_CM.wrapping_mul(buf[b0 + i].wrapping_add(buf[b2 + i])).wrapping_add(W_CO)) >> W_CS);
        buf[b1 + i] = v;
    }
}

/// `vertical_decompose97iL0`.
fn vertical_decompose97i_l0(buf: &mut [i32], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let num = (16i32 * 4)
            .wrapping_mul(buf[b1 + i])
            .wrapping_sub(4i32.wrapping_mul(buf[b0 + i].wrapping_add(buf[b2 + i])))
            .wrapping_add(W_BO * 5)
            .wrapping_add(5 << 27);
        let v = num.wrapping_div(5 * 16).wrapping_sub(1 << 23);
        buf[b1 + i] = v;
    }
}

/// `vertical_decompose97iL1`.
fn vertical_decompose97i_l1(buf: &mut [i32], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = buf[b1 + i]
            .wrapping_add((W_DM.wrapping_mul(buf[b0 + i].wrapping_add(buf[b2 + i])).wrapping_add(W_DO)) >> W_DS);
        buf[b1 + i] = v;
    }
}

/// `spatial_decompose97i`.
fn spatial_decompose97i(buffer: &mut [i32], temp: &mut [i32], width: i32, height: i32, stride: i32) {
    let mut b0 = avpriv_mirror(-4 - 1, height - 1).wrapping_mul(stride);
    let mut b1 = avpriv_mirror(-4, height - 1).wrapping_mul(stride);
    let mut b2 = avpriv_mirror(-4 + 1, height - 1).wrapping_mul(stride);
    let mut b3 = avpriv_mirror(-4 + 2, height - 1).wrapping_mul(stride);
    let mut y = -4i32;
    while y < height {
        let b4 = avpriv_mirror(y + 3, height - 1).wrapping_mul(stride);
        let b5 = avpriv_mirror(y + 4, height - 1).wrapping_mul(stride);
        if ((y + 3) as u32) < height as u32 {
            horizontal_decompose97i(&mut buffer[b4 as usize..b4 as usize + width as usize], temp, width);
        }
        if ((y + 4) as u32) < height as u32 {
            horizontal_decompose97i(&mut buffer[b5 as usize..b5 as usize + width as usize], temp, width);
        }
        if ((y + 3) as u32) < height as u32 {
            vertical_decompose97i_h0(buffer, b3, b4, b5, width);
        }
        if ((y + 2) as u32) < height as u32 {
            vertical_decompose97i_l0(buffer, b2, b3, b4, width);
        }
        if ((y + 1) as u32) < height as u32 {
            vertical_decompose97i_h1(buffer, b1, b2, b3, width);
        }
        if (y as u32) < height as u32 {
            vertical_decompose97i_l1(buffer, b0, b1, b2, width);
        }
        b0 = b2;
        b1 = b3;
        b2 = b4;
        b3 = b5;
        y += 2;
    }
}

/// `ff_spatial_dwt` — in-place spatial decompose.
///
/// `buffer` must hold `height * stride` samples, `temp` at least `width`.
/// `stride >= width` is required (the C code reads/writes whole rows).
pub fn ff_spatial_dwt(
    buffer: &mut [DWTELEM],
    temp: &mut [DWTELEM],
    width: i32,
    height: i32,
    stride: i32,
    type_: i32,
    decomposition_count: i32,
) {
    for level in 0..decomposition_count {
        match type_ {
            DWT_97 => spatial_decompose97i(
                buffer,
                temp,
                width >> level,
                height >> level,
                stride << level,
            ),
            DWT_53 => spatial_decompose53i(
                buffer,
                temp,
                width >> level,
                height >> level,
                stride << level,
            ),
            _ => {}
        }
    }
}

// ============================================================================
// 5/3 compose (snow_dwt.c, static) — flat (i16) kernels
// ============================================================================

/// `horizontal_compose53i`.
fn horizontal_compose53i(b: &mut [i16], temp: &mut [i16], width: i32) {
    let width2 = width >> 1;
    let w2 = (width + 1) >> 1;
    for x in 0..width2 as usize {
        temp[2 * x] = b[x];
        temp[2 * x + 1] = b[x + w2 as usize];
    }
    if width & 1 != 0 {
        temp[2 * width2 as usize] = b[width2 as usize];
    }
    let t0 = temp[0] as i32;
    let t1 = temp[1] as i32;
    b[0] = t0.wrapping_sub((t1.wrapping_add(1)) >> 1) as i16;
    let mut x = 2i32;
    while x < width - 1 {
        let xu = x as usize;
        let tx = temp[xu] as i32;
        let txm1 = temp[xu - 1] as i32;
        let txp1 = temp[xu + 1] as i32;
        let v = tx.wrapping_sub((txm1.wrapping_add(txp1).wrapping_add(2)) >> 2);
        b[xu] = v as i16;
        let bx2 = b[xu - 2] as i32;
        let bx = b[xu] as i32;
        let v2 = txm1.wrapping_add(bx2.wrapping_add(bx).wrapping_add(1) >> 1);
        b[xu - 1] = v2 as i16;
        x += 2;
    }
    if width & 1 != 0 {
        let xu = x as usize;
        let tx = temp[xu] as i32;
        let txm1 = temp[xu - 1] as i32;
        let v = tx.wrapping_sub((txm1.wrapping_add(1)) >> 1);
        b[xu] = v as i16;
        let bx2 = b[xu - 2] as i32;
        let bx = b[xu] as i32;
        let v2 = txm1.wrapping_add(bx2.wrapping_add(bx).wrapping_add(1) >> 1);
        b[xu - 1] = v2 as i16;
    } else {
        let xu = x as usize;
        let txm1 = temp[xu - 1] as i32;
        let bx2 = b[xu - 2] as i32;
        b[xu - 1] = txm1.wrapping_add(bx2) as i16;
    }
}

/// `vertical_compose53iH0`.
fn vertical_compose53i_h0(buf: &mut [i16], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = (buf[b1 + i] as i32).wrapping_add((buf[b0 + i] as i32).wrapping_add(buf[b2 + i] as i32) >> 1);
        buf[b1 + i] = v as i16;
    }
}

/// `vertical_compose53iL0`.
fn vertical_compose53i_l0(buf: &mut [i16], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = (buf[b1 + i] as i32)
            .wrapping_sub((buf[b0 + i] as i32).wrapping_add(buf[b2 + i] as i32).wrapping_add(2) >> 2);
        buf[b1 + i] = v as i16;
    }
}

/// `spatial_compose53i_buffered_init`.
fn spatial_compose53i_buffered_init(cs: &mut DwtCompose, sb: &mut SliceBuffer, height: i32, stride_line: i32) {
    cs.b0 = sb.get_line(avpriv_mirror(-1 - 1, height - 1).wrapping_mul(stride_line));
    cs.b1 = sb.get_line(avpriv_mirror(-1, height - 1).wrapping_mul(stride_line));
    cs.y = -1;
}

/// `spatial_compose53i_init` (flat).
fn spatial_compose53i_init(cs: &mut DwtCompose, buffer: &[i16], height: i32, stride: i32) {
    let _ = buffer;
    cs.b0 = avpriv_mirror(-1 - 1, height - 1).wrapping_mul(stride);
    cs.b1 = avpriv_mirror(-1, height - 1).wrapping_mul(stride);
    cs.y = -1;
}

/// `spatial_compose53i_dy_buffered`.
fn spatial_compose53i_dy_buffered(
    cs: &mut DwtCompose,
    sb: &mut SliceBuffer,
    temp: &mut [i16],
    width: i32,
    height: i32,
    stride_line: i32,
) {
    let y = cs.y;
    let b0 = cs.b0;
    let b1 = cs.b1;
    let b2 = sb.get_line(avpriv_mirror(y + 1, height - 1).wrapping_mul(stride_line));
    let b3 = sb.get_line(avpriv_mirror(y + 2, height - 1).wrapping_mul(stride_line));
    let o0 = sb.line_off(b0);
    let o1 = sb.line_off(b1);
    let o2 = sb.line_off(b2);
    let o3 = sb.line_off(b3);
    let pool = sb.pool_mut();
    if ((y + 1) as u32) < height as u32 && (y as u32) < height as u32 {
        for x in 0..width as usize {
            // b2[x] -= (b1[x] + b3[x] + 2) >> 2;
            let v2 = (pool[o2 + x] as i32)
                .wrapping_sub((pool[o1 + x] as i32).wrapping_add(pool[o3 + x] as i32).wrapping_add(2) >> 2);
            pool[o2 + x] = v2 as i16;
            // b1[x] += (b0[x] + b2[x]) >> 1;  (b2[x] is the truncated store)
            let v1 = (pool[o1 + x] as i32)
                .wrapping_add((pool[o0 + x] as i32).wrapping_add(pool[o2 + x] as i32) >> 1);
            pool[o1 + x] = v1 as i16;
        }
    } else {
        if ((y + 1) as u32) < height as u32 {
            vertical_compose53i_l0(pool, o1 as i32, o2 as i32, o3 as i32, width);
        }
        if (y as u32) < height as u32 {
            vertical_compose53i_h0(pool, o0 as i32, o1 as i32, o2 as i32, width);
        }
    }
    if ((y - 1) as u32) < height as u32 {
        horizontal_compose53i(&mut pool[o0..o0 + width as usize], temp, width);
    }
    if (y as u32) < height as u32 {
        horizontal_compose53i(&mut pool[o1..o1 + width as usize], temp, width);
    }
    cs.b0 = b2;
    cs.b1 = b3;
    cs.y += 2;
}

/// `spatial_compose53i_dy` (flat).
fn spatial_compose53i_dy(
    cs: &mut DwtCompose,
    buffer: &mut [i16],
    temp: &mut [i16],
    width: i32,
    height: i32,
    stride: i32,
) {
    let y = cs.y;
    let b0 = cs.b0;
    let b1 = cs.b1;
    let b2 = avpriv_mirror(y + 1, height - 1).wrapping_mul(stride);
    let b3 = avpriv_mirror(y + 2, height - 1).wrapping_mul(stride);
    if ((y + 1) as u32) < height as u32 {
        vertical_compose53i_l0(buffer, b1, b2, b3, width);
    }
    if (y as u32) < height as u32 {
        vertical_compose53i_h0(buffer, b0, b1, b2, width);
    }
    if ((y - 1) as u32) < height as u32 {
        let o = b0 as usize;
        horizontal_compose53i(&mut buffer[o..o + width as usize], temp, width);
    }
    if (y as u32) < height as u32 {
        let o = b1 as usize;
        horizontal_compose53i(&mut buffer[o..o + width as usize], temp, width);
    }
    cs.b0 = b2;
    cs.b1 = b3;
    cs.y += 2;
}

// ============================================================================
// 9/7 compose (snow_dwt.c, static)
// ============================================================================

/// `snow_horizontal_compose97i` — flat core operating on one line
/// (`b` positioned at the line start).
fn horizontal_compose97i_core(b: &mut [i16], temp: &mut [i16], width: i32) {
    let w2 = (width + 1) >> 1;
    let b0 = b[0] as i32;
    let bw2 = b[w2 as usize] as i32;
    temp[0] = b0.wrapping_sub((3i32.wrapping_mul(bw2).wrapping_add(2)) >> 2) as i16;
    let mut x = 1i32;
    while x < width >> 1 {
        let xu = x as usize;
        let bx = b[xu] as i32;
        let a = b[xu + w2 as usize - 1] as i32;
        let bb = b[xu + w2 as usize] as i32;
        let t2x = bx.wrapping_sub((3i32.wrapping_mul(a.wrapping_add(bb)).wrapping_add(4)) >> 3);
        temp[2 * xu] = t2x as i16;
        let t2xm2 = temp[2 * xu - 2] as i32;
        temp[2 * xu - 1] = a.wrapping_sub(t2xm2).wrapping_sub(t2x) as i16;
        x += 1;
    }
    if width & 1 != 0 {
        let xu = x as usize;
        let bx = b[xu] as i32;
        let a = b[xu + w2 as usize - 1] as i32;
        let t2x = bx.wrapping_sub((3i32.wrapping_mul(a).wrapping_add(2)) >> 2);
        temp[2 * xu] = t2x as i16;
        let t2xm2 = temp[2 * xu - 2] as i32;
        temp[2 * xu - 1] = a.wrapping_sub(t2xm2).wrapping_sub(t2x) as i16;
    } else {
        let xu = x as usize;
        let a = b[xu + w2 as usize - 1] as i32;
        let t2xm2 = temp[2 * xu - 2] as i32;
        temp[2 * xu - 1] = a.wrapping_sub(2i32.wrapping_mul(t2xm2)) as i16;
    }
    let t0 = temp[0] as i32;
    let t1 = temp[1] as i32;
    b[0] = t0.wrapping_add((2i32.wrapping_mul(t0).wrapping_add(t1).wrapping_add(4)) >> 3) as i16;
    let mut x = 2i32;
    while x < width - 1 {
        let xu = x as usize;
        let tx = temp[xu] as i32;
        let txm1 = temp[xu - 1] as i32;
        let txp1 = temp[xu + 1] as i32;
        let v = tx.wrapping_add((4i32.wrapping_mul(tx).wrapping_add(txm1).wrapping_add(txp1).wrapping_add(8)) >> 4);
        b[xu] = v as i16;
        let bx2 = b[xu - 2] as i32;
        let bx = b[xu] as i32;
        let v2 = txm1.wrapping_add((3i32.wrapping_mul(bx2.wrapping_add(bx))) >> 1);
        b[xu - 1] = v2 as i16;
        x += 2;
    }
    if width & 1 != 0 {
        let xu = x as usize;
        let tx = temp[xu] as i32;
        let txm1 = temp[xu - 1] as i32;
        let v = tx.wrapping_add((2i32.wrapping_mul(tx).wrapping_add(txm1).wrapping_add(4)) >> 3);
        b[xu] = v as i16;
        let bx2 = b[xu - 2] as i32;
        let bx = b[xu] as i32;
        let v2 = txm1.wrapping_add((3i32.wrapping_mul(bx2.wrapping_add(bx))) >> 1);
        b[xu - 1] = v2 as i16;
    } else {
        let xu = x as usize;
        let txm1 = temp[xu - 1] as i32;
        let bx2 = b[xu - 2] as i32;
        b[xu - 1] = txm1.wrapping_add(3i32.wrapping_mul(bx2)) as i16;
    }
}

/// `snow_horizontal_compose97i` — pool + line offset form (the C
/// `IDWTELEM *b` argument becomes `buffer` + `b` offset).
pub fn snow_horizontal_compose97i(buffer: &mut [i16], b: usize, temp: &mut [i16], width: i32) {
    let (_, hi) = buffer.split_at_mut(b);
    horizontal_compose97i_core(&mut hi[..width as usize], temp, width);
}

/// `vertical_compose97iH0`.
fn vertical_compose97i_h0(buf: &mut [i16], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = (buf[b1 + i] as i32)
            .wrapping_add((W_AM.wrapping_mul(buf[b0 + i] as i32 + buf[b2 + i] as i32).wrapping_add(W_AO)) >> W_AS);
        buf[b1 + i] = v as i16;
    }
}

/// `vertical_compose97iH1`.
fn vertical_compose97i_h1(buf: &mut [i16], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = (buf[b1 + i] as i32)
            .wrapping_sub((W_CM.wrapping_mul(buf[b0 + i] as i32 + buf[b2 + i] as i32).wrapping_add(W_CO)) >> W_CS);
        buf[b1 + i] = v as i16;
    }
}

/// `vertical_compose97iL0`.
fn vertical_compose97i_l0(buf: &mut [i16], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = (buf[b1 + i] as i32).wrapping_add(
            (W_BM.wrapping_mul(buf[b0 + i] as i32 + buf[b2 + i] as i32)
                .wrapping_add(4i32.wrapping_mul(buf[b1 + i] as i32))
                .wrapping_add(W_BO))
                >> W_BS,
        );
        buf[b1 + i] = v as i16;
    }
}

/// `vertical_compose97iL1`.
fn vertical_compose97i_l1(buf: &mut [i16], b0: i32, b1: i32, b2: i32, width: i32) {
    let (b0, b1, b2) = (b0 as usize, b1 as usize, b2 as usize);
    for i in 0..width as usize {
        let v = (buf[b1 + i] as i32)
            .wrapping_sub((W_DM.wrapping_mul(buf[b0 + i] as i32 + buf[b2 + i] as i32).wrapping_add(W_DO)) >> W_DS);
        buf[b1 + i] = v as i16;
    }
}

/// `snow_vertical_compose97i` — pool + line offsets form.
pub fn snow_vertical_compose97i(
    buffer: &mut [i16],
    b0: usize,
    b1: usize,
    b2: usize,
    b3: usize,
    b4: usize,
    b5: usize,
    width: i32,
) {
    for i in 0..width as usize {
        // b4[i] -= (W_DM * (b3[i] + b5[i]) + W_DO) >> W_DS;
        let v4 = (buffer[b4 + i] as i32)
            .wrapping_sub((W_DM.wrapping_mul(buffer[b3 + i] as i32 + buffer[b5 + i] as i32).wrapping_add(W_DO)) >> W_DS);
        buffer[b4 + i] = v4 as i16;
        // b3[i] -= (W_CM * (b2[i] + b4[i]) + W_CO) >> W_CS;  (b4 truncated)
        let v3 = (buffer[b3 + i] as i32)
            .wrapping_sub((W_CM.wrapping_mul(buffer[b2 + i] as i32 + buffer[b4 + i] as i32).wrapping_add(W_CO)) >> W_CS);
        buffer[b3 + i] = v3 as i16;
        // b2[i] += (W_BM * (b1[i] + b3[i]) + 4 * b2[i] + W_BO) >> W_BS;
        let v2 = (buffer[b2 + i] as i32).wrapping_add(
            (W_BM.wrapping_mul(buffer[b1 + i] as i32 + buffer[b3 + i] as i32)
                .wrapping_add(4i32.wrapping_mul(buffer[b2 + i] as i32))
                .wrapping_add(W_BO))
                >> W_BS,
        );
        buffer[b2 + i] = v2 as i16;
        // b1[i] += (W_AM * (b0[i] + b2[i]) + W_AO) >> W_AS;
        let v1 = (buffer[b1 + i] as i32)
            .wrapping_add((W_AM.wrapping_mul(buffer[b0 + i] as i32 + buffer[b2 + i] as i32).wrapping_add(W_AO)) >> W_AS);
        buffer[b1 + i] = v1 as i16;
    }
}

/// `spatial_compose97i_buffered_init`.
fn spatial_compose97i_buffered_init(cs: &mut DwtCompose, sb: &mut SliceBuffer, height: i32, stride_line: i32) {
    cs.b0 = sb.get_line(avpriv_mirror(-3 - 1, height - 1).wrapping_mul(stride_line));
    cs.b1 = sb.get_line(avpriv_mirror(-3, height - 1).wrapping_mul(stride_line));
    cs.b2 = sb.get_line(avpriv_mirror(-3 + 1, height - 1).wrapping_mul(stride_line));
    cs.b3 = sb.get_line(avpriv_mirror(-3 + 2, height - 1).wrapping_mul(stride_line));
    cs.y = -3;
}

/// `spatial_compose97i_init` (flat).
fn spatial_compose97i_init(cs: &mut DwtCompose, buffer: &[i16], height: i32, stride: i32) {
    let _ = buffer;
    cs.b0 = avpriv_mirror(-3 - 1, height - 1).wrapping_mul(stride);
    cs.b1 = avpriv_mirror(-3, height - 1).wrapping_mul(stride);
    cs.b2 = avpriv_mirror(-3 + 1, height - 1).wrapping_mul(stride);
    cs.b3 = avpriv_mirror(-3 + 2, height - 1).wrapping_mul(stride);
    cs.y = -3;
}

/// `spatial_compose97i_dy_buffered`.
fn spatial_compose97i_dy_buffered(
    dsp: &SnowDWTContext,
    cs: &mut DwtCompose,
    sb: &mut SliceBuffer,
    temp: &mut [i16],
    width: i32,
    height: i32,
    stride_line: i32,
) {
    let y = cs.y;
    let b0 = cs.b0;
    let b1 = cs.b1;
    let b2 = cs.b2;
    let b3 = cs.b3;
    let b4 = sb.get_line(avpriv_mirror(y + 3, height - 1).wrapping_mul(stride_line));
    let b5 = sb.get_line(avpriv_mirror(y + 4, height - 1).wrapping_mul(stride_line));
    let o0 = sb.line_off(b0);
    let o1 = sb.line_off(b1);
    let o2 = sb.line_off(b2);
    let o3 = sb.line_off(b3);
    let o4 = sb.line_off(b4);
    let o5 = sb.line_off(b5);
    let pool = sb.pool_mut();
    if y > 0 && y + 4 < height {
        (dsp.vertical_compose97i)(pool, o0, o1, o2, o3, o4, o5, width);
    } else {
        if ((y + 3) as u32) < height as u32 {
            vertical_compose97i_l1(pool, o3 as i32, o4 as i32, o5 as i32, width);
        }
        if ((y + 2) as u32) < height as u32 {
            vertical_compose97i_h1(pool, o2 as i32, o3 as i32, o4 as i32, width);
        }
        if ((y + 1) as u32) < height as u32 {
            vertical_compose97i_l0(pool, o1 as i32, o2 as i32, o3 as i32, width);
        }
        if (y as u32) < height as u32 {
            vertical_compose97i_h0(pool, o0 as i32, o1 as i32, o2 as i32, width);
        }
    }
    if ((y - 1) as u32) < height as u32 {
        (dsp.horizontal_compose97i)(pool, o0, temp, width);
    }
    if (y as u32) < height as u32 {
        (dsp.horizontal_compose97i)(pool, o1, temp, width);
    }
    cs.b0 = b2;
    cs.b1 = b3;
    cs.b2 = b4;
    cs.b3 = b5;
    cs.y += 2;
}

/// `spatial_compose97i_dy` (flat).
fn spatial_compose97i_dy(
    cs: &mut DwtCompose,
    buffer: &mut [i16],
    temp: &mut [i16],
    width: i32,
    height: i32,
    stride: i32,
) {
    let y = cs.y;
    let b0 = cs.b0;
    let b1 = cs.b1;
    let b2 = cs.b2;
    let b3 = cs.b3;
    let b4 = avpriv_mirror(y + 3, height - 1).wrapping_mul(stride);
    let b5 = avpriv_mirror(y + 4, height - 1).wrapping_mul(stride);
    if ((y + 3) as u32) < height as u32 {
        vertical_compose97i_l1(buffer, b3, b4, b5, width);
    }
    if ((y + 2) as u32) < height as u32 {
        vertical_compose97i_h1(buffer, b2, b3, b4, width);
    }
    if ((y + 1) as u32) < height as u32 {
        vertical_compose97i_l0(buffer, b1, b2, b3, width);
    }
    if (y as u32) < height as u32 {
        vertical_compose97i_h0(buffer, b0, b1, b2, width);
    }
    if ((y - 1) as u32) < height as u32 {
        snow_horizontal_compose97i(buffer, b0 as usize, temp, width);
    }
    if (y as u32) < height as u32 {
        snow_horizontal_compose97i(buffer, b1 as usize, temp, width);
    }
    cs.b0 = b2;
    cs.b1 = b3;
    cs.b2 = b4;
    cs.b3 = b5;
    cs.y += 2;
}

// ============================================================================
// Public IDWT entry points
// ============================================================================

/// `ff_spatial_idwt_buffered_init`.
pub fn ff_spatial_idwt_buffered_init(
    cs: &mut [DwtCompose],
    sb: &mut SliceBuffer,
    width: i32,
    height: i32,
    stride_line: i32,
    type_: i32,
    decomposition_count: i32,
) {
    let _ = width;
    let mut level = decomposition_count - 1;
    while level >= 0 {
        match type_ {
            DWT_97 => spatial_compose97i_buffered_init(&mut cs[level as usize], sb, height >> level, stride_line << level),
            DWT_53 => spatial_compose53i_buffered_init(&mut cs[level as usize], sb, height >> level, stride_line << level),
            _ => {}
        }
        level -= 1;
    }
}

/// `ff_spatial_idwt_buffered_slice`.
pub fn ff_spatial_idwt_buffered_slice(
    dsp: &SnowDWTContext,
    cs: &mut [DwtCompose],
    slice_buf: &mut SliceBuffer,
    temp: &mut [i16],
    width: i32,
    height: i32,
    stride_line: i32,
    type_: i32,
    decomposition_count: i32,
    y: i32,
) {
    let support = if type_ == 1 { 3 } else { 5 };
    if type_ == 2 {
        return;
    }
    let mut level = decomposition_count - 1;
    while level >= 0 {
        while cs[level as usize].y <= ffmin((y >> level) + support, height >> level) {
            match type_ {
                DWT_97 => spatial_compose97i_dy_buffered(
                    dsp,
                    &mut cs[level as usize],
                    slice_buf,
                    temp,
                    width >> level,
                    height >> level,
                    stride_line << level,
                ),
                DWT_53 => spatial_compose53i_dy_buffered(
                    &mut cs[level as usize],
                    slice_buf,
                    temp,
                    width >> level,
                    height >> level,
                    stride_line << level,
                ),
                _ => break,
            }
        }
        level -= 1;
    }
}

/// `spatial_idwt_init` (flat).
fn spatial_idwt_init(
    cs: &mut [DwtCompose],
    buffer: &[i16],
    width: i32,
    height: i32,
    stride: i32,
    type_: i32,
    decomposition_count: i32,
) {
    let _ = width;
    let mut level = decomposition_count - 1;
    while level >= 0 {
        match type_ {
            DWT_97 => spatial_compose97i_init(&mut cs[level as usize], buffer, height >> level, stride << level),
            DWT_53 => spatial_compose53i_init(&mut cs[level as usize], buffer, height >> level, stride << level),
            _ => {}
        }
        level -= 1;
    }
}

/// `spatial_idwt_slice` (flat).
fn spatial_idwt_slice(
    cs: &mut [DwtCompose],
    buffer: &mut [i16],
    temp: &mut [i16],
    width: i32,
    height: i32,
    stride: i32,
    type_: i32,
    decomposition_count: i32,
    y: i32,
) {
    let support = if type_ == 1 { 3 } else { 5 };
    if type_ == 2 {
        return;
    }
    let mut level = decomposition_count - 1;
    while level >= 0 {
        while cs[level as usize].y <= ffmin((y >> level) + support, height >> level) {
            match type_ {
                DWT_97 => spatial_compose97i_dy(
                    &mut cs[level as usize],
                    buffer,
                    temp,
                    width >> level,
                    height >> level,
                    stride << level,
                ),
                DWT_53 => spatial_compose53i_dy(
                    &mut cs[level as usize],
                    buffer,
                    temp,
                    width >> level,
                    height >> level,
                    stride << level,
                ),
                _ => break,
            }
        }
        level -= 1;
    }
}

/// `ff_spatial_idwt` — in-place spatial compose (inverse DWT).
///
/// `buffer` must hold `height * stride` samples, `temp` at least `width`.
pub fn ff_spatial_idwt(
    buffer: &mut [IDWTELEM],
    temp: &mut [IDWTELEM],
    width: i32,
    height: i32,
    stride: i32,
    type_: i32,
    decomposition_count: i32,
) {
    let mut cs = [DwtCompose::default(); MAX_DECOMPOSITIONS as usize];
    spatial_idwt_init(&mut cs, buffer, width, height, stride, type_, decomposition_count);
    let mut y = 0;
    while y < height {
        spatial_idwt_slice(&mut cs, buffer, temp, width, height, stride, type_, decomposition_count, y);
        y += 4;
    }
}

// ============================================================================
// Motion-estimation DWT scoring (snow_dwt.c)
// ============================================================================

/// `scale[2][2][4][4]` from `w_c` (9/7 and 5/3, dec=3 and dec=4).
const SCALE: [[[[i32; 4]; 4]; 2]; 2] = [
    [
        // 9/7 8x8 dec=3
        [
            [268, 239, 239, 213],
            [0, 224, 224, 152],
            [0, 135, 135, 110],
            [0, 0, 0, 0],
        ],
        // 9/7 16x16 or 32x32 dec=4
        [
            [344, 310, 310, 280],
            [0, 320, 320, 228],
            [0, 175, 175, 136],
            [0, 129, 129, 102],
        ],
    ],
    [
        // 5/3 8x8 dec=3
        [
            [275, 245, 245, 218],
            [0, 230, 230, 156],
            [0, 138, 138, 113],
            [0, 0, 0, 0],
        ],
        // 5/3 16x16 or 32x32 dec=4
        [
            [352, 317, 317, 286],
            [0, 328, 328, 233],
            [0, 180, 180, 140],
            [0, 132, 132, 105],
        ],
    ],
];

/// Bounds-checked `uint8_t` load (the C reads `pix[i * line_size + j]`).
#[inline]
fn ld_u8(buf: &[u8], idx: usize) -> i32 {
    buf.get(idx).copied().unwrap_or(0) as i32
}

/// `w_c` — DWT-based block difference score.  The unused `MPVEncContext*`
/// parameter is dropped.  `tmp`/`tmp2` are zero-initialised (see module
/// docs: upstream reads uninitialised stack when `h != w`).
#[allow(clippy::too_many_arguments)]
fn w_c(pix1: &[u8], pix2: &[u8], line_size: i32, w: i32, h: i32, type_: i32) -> i32 {
    let dec_count = if w == 8 { 3 } else { 4 };
    let mut tmp = [0i32; 32 * 32];
    let mut tmp2 = [0i32; 32];
    let line_size = line_size as usize;
    for i in 0..h as usize {
        let mut j = 0usize;
        while j < w as usize {
            let base = i * line_size + j;
            tmp[32 * i + j] = ld_u8(pix1, base).wrapping_sub(ld_u8(pix2, base)) * (1 << 4);
            tmp[32 * i + j + 1] = ld_u8(pix1, base + 1).wrapping_sub(ld_u8(pix2, base + 1)) * (1 << 4);
            tmp[32 * i + j + 2] = ld_u8(pix1, base + 2).wrapping_sub(ld_u8(pix2, base + 2)) * (1 << 4);
            tmp[32 * i + j + 3] = ld_u8(pix1, base + 3).wrapping_sub(ld_u8(pix2, base + 3)) * (1 << 4);
            j += 4;
        }
    }
    ff_spatial_dwt(&mut tmp, &mut tmp2, w, h, 32, type_, dec_count);
    let mut s = 0i32;
    for level in 0..dec_count {
        let mut ori = if level == 0 { 0 } else { 1 };
        while ori < 4 {
            let size = w >> (dec_count - level);
            let sx = if ori & 1 != 0 { size } else { 0 };
            let stride = 32 << (dec_count - level);
            let sy = if ori & 2 != 0 { stride >> 1 } else { 0 };
            for i in 0..size {
                for j in 0..size {
                    let v = tmp[(sx + sy + i * stride + j) as usize]
                        .wrapping_mul(SCALE[type_ as usize][(dec_count - 3) as usize][level as usize][ori as usize]);
                    s = s.wrapping_add(v.wrapping_abs());
                }
            }
            ori += 1;
        }
    }
    s >> 9
}

/// `w53_8_c` (static upstream).
pub fn w53_8_c(pix1: &[u8], pix2: &[u8], line_size: i32, h: i32) -> i32 {
    w_c(pix1, pix2, line_size, 8, h, 1)
}
/// `w97_8_c` (static upstream).
pub fn w97_8_c(pix1: &[u8], pix2: &[u8], line_size: i32, h: i32) -> i32 {
    w_c(pix1, pix2, line_size, 8, h, 0)
}
/// `w53_16_c` (static upstream).
pub fn w53_16_c(pix1: &[u8], pix2: &[u8], line_size: i32, h: i32) -> i32 {
    w_c(pix1, pix2, line_size, 16, h, 1)
}
/// `w97_16_c` (static upstream).
pub fn w97_16_c(pix1: &[u8], pix2: &[u8], line_size: i32, h: i32) -> i32 {
    w_c(pix1, pix2, line_size, 16, h, 0)
}
/// `ff_w53_32_c`.
pub fn ff_w53_32_c(pix1: &[u8], pix2: &[u8], line_size: i32, h: i32) -> i32 {
    w_c(pix1, pix2, line_size, 32, h, 1)
}
/// `ff_w97_32_c`.
pub fn ff_w97_32_c(pix1: &[u8], pix2: &[u8], line_size: i32, h: i32) -> i32 {
    w_c(pix1, pix2, line_size, 32, h, 0)
}

/// `me_cmp_func` — the DWT scoring function pointer type (the unused
/// `MPVEncContext*` first argument is dropped).
pub type MeCmpFunc = fn(pix1: &[u8], pix2: &[u8], line_size: i32, h: i32) -> i32;

/// Minimal local mirror of the `MECmpContext` fields `ff_dsputil_init_dwt`
/// touches (`w53[6]`, `w97[6]`).  The full `MECmpContext` lives in
/// `me_cmp.h`; reconcile when that module is ported.
#[derive(Default)]
pub struct MeCmpContext {
    pub w53: [Option<MeCmpFunc>; 6],
    pub w97: [Option<MeCmpFunc>; 6],
}

/// `ff_dsputil_init_dwt`.
pub fn ff_dsputil_init_dwt(c: &mut MeCmpContext) {
    c.w53[0] = Some(w53_16_c);
    c.w53[1] = Some(w53_8_c);
    c.w97[0] = Some(w97_16_c);
    c.w97[1] = Some(w97_8_c);
}

// ============================================================================
// ff_snow_inner_add_yblock_c (defined in snow.c, declared in snow_dwt.h)
// ============================================================================

/// `ff_snow_inner_add_yblock_c` — OBMC-weighted accumulation of four
/// predicted blocks into the IDWT line pool (or the 8-bit output).
///
/// `lines` is the flat `i16` pool and `line_offsets[y]` the element offset
/// of row `y` (the C `IDWTELEM *const *lines`).  `block[0..3]` may alias
/// (shared slices).  `add == 0` is unused upstream (`av_assume(add)`);
/// both branches are ported faithfully.
#[allow(clippy::too_many_arguments)]
pub fn ff_snow_inner_add_yblock_c(
    obmc: &[u8],
    obmc_stride: i32,
    block: [&[u8]; 4],
    b_w: i32,
    b_h: i32,
    src_x: i32,
    src_stride: i32,
    lines: &mut [i16],
    line_offsets: &[usize],
    add: i32,
    dst8: &mut [u8],
) {
    let obmc_stride = obmc_stride as usize;
    let src_stride = src_stride as usize;
    let src_x = src_x as usize;
    for (y, &off) in line_offsets.iter().enumerate().take(b_h as usize) {
        // FIXME ugly misuse of obmc_stride
        let obmc1 = y * obmc_stride;
        let obmc2 = obmc1 + (obmc_stride >> 1);
        let obmc3 = obmc1 + obmc_stride * (obmc_stride >> 1);
        let obmc4 = obmc3 + (obmc_stride >> 1);
        for x in 0..b_w as usize {
            let v = ld_u8_slice(obmc, obmc1 + x) * ld_u8_slice(block[3], x + y * src_stride)
                + ld_u8_slice(obmc, obmc2 + x) * ld_u8_slice(block[2], x + y * src_stride)
                + ld_u8_slice(obmc, obmc3 + x) * ld_u8_slice(block[1], x + y * src_stride)
                + ld_u8_slice(obmc, obmc4 + x) * ld_u8_slice(block[0], x + y * src_stride);
            // FRAC_BITS (4) < LOG2_OBMC_MAX (6): v >>= LOG2_OBMC_MAX - FRAC_BITS
            let v = v >> (LOG2_OBMC_MAX - FRAC_BITS);
            if add != 0 {
                let v = v.wrapping_add(lines[off + x + src_x] as i32);
                let v = (v + (1 << (FRAC_BITS - 1))) >> FRAC_BITS;
                let v = if v & !255 != 0 { !(v >> 31) } else { v };
                let di = x + y * src_stride;
                if let Some(slot) = dst8.get_mut(di) {
                    *slot = v as u8;
                }
            } else {
                let li = off + x + src_x;
                if let Some(slot) = lines.get_mut(li) {
                    *slot = (*slot as i32 - v) as i16;
                }
            }
        }
    }
}

/// Bounds-checked `uint8_t` load returning the raw byte (not sign extended).
/// Alias of [`ld_u8`] kept for readability at the `ff_snow_inner_add_yblock_c`
/// call site.
#[inline]
fn ld_u8_slice(buf: &[u8], idx: usize) -> i32 {
    ld_u8(buf, idx)
}

// ============================================================================
// snow_dwt.h inline helpers (used by the x86 SIMD kernels)
// ============================================================================

/// `snow_interleave_line_header`.
pub fn snow_interleave_line_header(i: &mut i32, width: i32, low: &mut [i16], high: &[i16]) {
    let _ = high;
    *i = width - 2;
    if width & 1 != 0 {
        low[(*i + 1) as usize] = low[((*i + 1) >> 1) as usize];
        *i -= 1;
    }
}

/// `snow_interleave_line_footer`.
pub fn snow_interleave_line_footer(i: &mut i32, low: &mut [i16], high: &[i16]) {
    while *i >= 0 {
        low[(*i + 1) as usize] = high[(*i >> 1) as usize];
        low[*i as usize] = low[(*i >> 1) as usize];
        *i -= 2;
    }
}

/// `snow_horizontal_compose_lift_lead_out`.
#[allow(clippy::too_many_arguments)]
pub fn snow_horizontal_compose_lift_lead_out(
    i: i32,
    dst: &mut [i16],
    src: &[i16],
    r#ref: &[i16],
    width: i32,
    w: i32,
    lift_high: i32,
    mul: i32,
    add: i32,
    shift: i32,
) {
    let mut i = i;
    while i < w {
        let iu = i as usize;
        let v = src[iu] as i32
            - ((mul.wrapping_mul(r#ref[iu] as i32 + r#ref[iu + 1] as i32).wrapping_add(add)) >> shift);
        dst[iu] = v as i16;
        i += 1;
    }
    if (width ^ lift_high) & 1 != 0 {
        let wu = w as usize;
        let v = src[wu] as i32
            - ((mul.wrapping_mul(2).wrapping_mul(r#ref[wu] as i32).wrapping_add(add)) >> shift);
        dst[wu] = v as i16;
    }
}

/// `snow_horizontal_compose_liftS_lead_out`.
pub fn snow_horizontal_compose_liftS_lead_out(
    i: i32,
    dst: &mut [i16],
    src: &[i16],
    r#ref: &[i16],
    width: i32,
    w: i32,
) {
    let mut i = i;
    while i < w {
        let iu = i as usize;
        let v = src[iu] as i32
            + ((r#ref[iu] as i32 + r#ref[iu + 1] as i32 + W_BO + 4 * src[iu] as i32) >> W_BS);
        dst[iu] = v as i16;
        i += 1;
    }
    if width & 1 != 0 {
        let wu = w as usize;
        let v = src[wu] as i32 + ((2 * r#ref[wu] as i32 + W_BO + 4 * src[wu] as i32) >> W_BS);
        dst[wu] = v as i16;
    }
}

// ============================================================================
// ff_dwt_init (snow_dwt.c)
// ============================================================================

/// `ff_dwt_init` — install the scalar C kernels.  `ff_dwt_init_x86`
/// (SIMD dispatch) is out of scope.
pub fn ff_dwt_init(c: &mut SnowDWTContext) {
    c.vertical_compose97i = snow_vertical_compose97i;
    c.horizontal_compose97i = snow_horizontal_compose97i;
    c.inner_add_yblock = ff_snow_inner_add_yblock_c;
}

// ============================================================================
// Unit tests (lib) — the comprehensive bit-exactness oracle lives in
// tests/oracle_video_snow_dwt.rs.
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avpriv_mirror_matches_c() {
        // Verbatim avpriv_mirror(x, w) edge cases.
        assert_eq!(avpriv_mirror(0, 0), 0);
        assert_eq!(avpriv_mirror(5, 0), 0);
        assert_eq!(avpriv_mirror(3, 10), 3);
        assert_eq!(avpriv_mirror(10, 10), 10);
        assert_eq!(avpriv_mirror(12, 10), 8);
        assert_eq!(avpriv_mirror(-3, 10), 3);
        assert_eq!(avpriv_mirror(-12, 10), 8);
        assert_eq!(avpriv_mirror(25, 10), 5);
        assert_eq!(avpriv_mirror(-1, 0), 0);
        assert_eq!(avpriv_mirror(-1, 1), 1);
        assert_eq!(avpriv_mirror(-2, 1), 0);
        assert_eq!(avpriv_mirror(-5, 1), 1);
    }

    #[test]
    fn slice_buffer_lifecycle() {
        let mut sb = SliceBuffer::new();
        assert_eq!(sb.data_stack_top(), -1);
        sb.init(4, 2, 8).unwrap();
        assert_eq!(sb.data_stack_top(), 1);
        // Load two lines (pool exhausted), release one, reload.
        let s0 = sb.get_line(0);
        let s1 = sb.get_line(1);
        assert_ne!(s0, s1);
        assert_eq!(sb.data_stack_top(), -1);
        sb.release_line(0);
        assert_eq!(sb.data_stack_top(), 0);
        let s0b = sb.get_line(2);
        assert_eq!(s0b, s0, "LIFO slot reuse");
        // Content round-trips through the pool.
        {
            let off = sb.line_off(s1);
            let pool = sb.pool_mut();
            for (x, v) in pool[off..off + 8].iter_mut().enumerate() {
                *v = x as i16;
            }
        }
        {
            let off = sb.line_off(s1);
            let pool = sb.pool();
            assert_eq!(pool[off..off + 8], [0, 1, 2, 3, 4, 5, 6, 7]);
        }
        sb.flush();
        assert_eq!(sb.data_stack_top(), 1);
        sb.destroy();
        assert_eq!(sb.data_stack_top(), -1);
        // Double destroy is a no-op (C: if (!buf->line) return).
        sb.destroy();
    }

    #[test]
    fn slice_buffer_load_exhaustion_panics() {
        // av_assert0(data_stack_top >= 0) -> panic when the pool is empty.
        let mut sb = SliceBuffer::new();
        sb.init(2, 1, 4).unwrap();
        let _ = sb.get_line(0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut sb = sb;
            let _ = sb.get_line(1);
        }));
        assert!(r.is_err(), "load_line past pool exhaustion must panic");
    }

    fn roundtrip(w: i32, h: i32, dec: i32) {
        let mut buf: Vec<i32> = (0..w * h).map(|i| (i * 7) % 31 - 15).collect();
        let orig: Vec<i16> = buf.iter().map(|v| *v as i16).collect();
        let mut temp = vec![0i32; w as usize];
        ff_spatial_dwt(&mut buf, &mut temp, w, h, w, DWT_53, dec);
        let mut buf16: Vec<i16> = buf.iter().map(|v| *v as i16).collect();
        let mut temp16 = vec![0i16; w as usize];
        ff_spatial_idwt(&mut buf16, &mut temp16, w, h, w, DWT_53, dec);
        assert_eq!(buf16, orig, "5/3 round-trip w={w} h={h} dec={dec}");
    }

    #[test]
    fn dwt53_roundtrip() {
        for &(w, h, dec) in &[
            (2, 2, 1),
            (4, 4, 2),
            (8, 8, 3),
            (16, 16, 4),
            (3, 3, 1),
            (5, 7, 1),
            (9, 9, 2),
            (17, 5, 1),
        ] {
            roundtrip(w, h, dec);
        }
    }

    #[test]
    fn dwt97_decompose_compose_smoke() {
        // 9/7 is lossy; just exercise decompose+compose for panics and
        // dimension coverage (odd sizes included).
        for &(w, h, dec) in &[
            (2, 2, 1),
            (4, 4, 2),
            (8, 8, 3),
            (16, 16, 4),
            (3, 3, 1),
            (5, 7, 1),
            (9, 9, 2),
            (17, 5, 1),
            (32, 64, 3),
        ] {
            let mut buf: Vec<i32> = (0..w * h).map(|i| (i * 13) % 101 - 50).collect();
            let mut temp = vec![0i32; w as usize];
            ff_spatial_dwt(&mut buf, &mut temp, w, h, w, DWT_97, dec);
            let mut buf16: Vec<i16> = buf.iter().map(|v| *v as i16).collect();
            let mut temp16 = vec![0i16; w as usize];
            ff_spatial_idwt(&mut buf16, &mut temp16, w, h, w, DWT_97, dec);
        }
    }

    #[test]
    fn dwt_buffered_matches_flat() {
        // The slice-buffered IDWT must produce the same pixels as the flat
        // IDWT for identical coefficient input.
        let cases: &[(i32, i32, i32)] = &[(8, 8, 1), (16, 16, 2), (9, 9, 1), (5, 7, 2)];
        for &(w, h, dec) in cases {
            for &type_ in &[DWT_53, DWT_97] {
                let mut flat: Vec<i16> = (0..w * h).map(|i| ((i * 11) % 201 - 100) as i16).collect();
                let flat2 = flat.clone();
                let mut temp = vec![0i16; w as usize];
                ff_spatial_idwt(&mut flat, &mut temp, w, h, w, type_, dec);

                let mut sb = SliceBuffer::new();
                sb.init(h, h, w).unwrap();
                for y in 0..h {
                    let slot = sb.get_line(y);
                    let off = sb.line_off(slot);
                    let pool = sb.pool_mut();
                    pool[off..off + w as usize]
                        .copy_from_slice(&flat2[(y * w) as usize..(y * w + w) as usize]);
                }
                let dsp = SnowDWTContext::new();
                let mut cs = [DwtCompose::default(); MAX_DECOMPOSITIONS as usize];
                ff_spatial_idwt_buffered_init(&mut cs, &mut sb, w, h, 1, type_, dec);
                let mut y = 0;
                while y < h {
                    ff_spatial_idwt_buffered_slice(&dsp, &mut cs, &mut sb, &mut temp, w, h, 1, type_, dec, y);
                    y += 4;
                }
                let mut got = Vec::with_capacity((w * h) as usize);
                for y in 0..h {
                    let slot = sb.get_line(y);
                    let off = sb.line_off(slot);
                    let pool = sb.pool();
                    got.extend_from_slice(&pool[off..off + w as usize]);
                }
                assert_eq!(got, flat, "buffered vs flat w={w} h={h} dec={dec} type={type_}");
            }
        }
    }

    #[test]
    fn ff_dwt_init_sets_scalar_kernels() {
        let mut c = SnowDWTContext::default();
        ff_dwt_init(&mut c);
        // The installed horizontal_compose97i must behave exactly like the
        // direct scalar kernel (behavioral dispatch check).
        let mut b1 = [4i16, 8, 15, 16];
        let mut t1 = [0i16; 4];
        (c.horizontal_compose97i)(&mut b1, 0, &mut t1, 4);
        let mut b2 = [4i16, 8, 15, 16];
        let mut t2 = [0i16; 4];
        snow_horizontal_compose97i(&mut b2, 0, &mut t2, 4);
        assert_eq!(b1, b2);
        assert_eq!(t1, t2);
        // inner_add_yblock through the pointer == direct call.
        let obmc = [1u8; 64];
        let block_arr = [[2u8; 16]; 4];
        let block: [&[u8]; 4] = [&block_arr[0], &block_arr[1], &block_arr[2], &block_arr[3]];
        let offsets = [0usize, 16, 32, 48];
        let mut p1 = [0i16; 64];
        let mut d1 = [0u8; 64];
        (c.inner_add_yblock)(&obmc, 8, block, 4, 4, 0, 4, &mut p1, &offsets, 1, &mut d1);
        let mut p2 = [0i16; 64];
        let mut d2 = [0u8; 64];
        ff_snow_inner_add_yblock_c(&obmc, 8, block, 4, 4, 0, 4, &mut p2, &offsets, 1, &mut d2);
        assert_eq!(p1, p2);
        assert_eq!(d1, d2);
    }

    #[test]
    fn w53_w97_scoring_smoke() {
        let pix1 = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let pix2 = [15u8, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
        assert!(ff_w53_32_c(&pix1, &pix2, 8, 8) >= 0);
        assert!(ff_w97_32_c(&pix1, &pix2, 8, 8) >= 0);
        assert!(w53_8_c(&pix1, &pix2, 8, 8) >= 0);
        assert!(w97_8_c(&pix1, &pix2, 8, 8) >= 0);
        assert!(w53_16_c(&pix1, &pix2, 8, 8) >= 0);
        assert!(w97_16_c(&pix1, &pix2, 8, 8) >= 0);
        let mut ctx = MeCmpContext::default();
        ff_dsputil_init_dwt(&mut ctx);
        assert!(ctx.w53[0].is_some() && ctx.w53[1].is_some());
        assert!(ctx.w97[0].is_some() && ctx.w97[1].is_some());
        let f = ctx.w53[1].unwrap();
        assert!(f(&pix1, &pix2, 8, 8) >= 0);
    }

    #[test]
    fn inner_add_yblock_smoke() {
        // 4x4 block, obmc_stride 8, src_stride 4, src_x 0, 4 live lines.
        let obmc = [1u8; 64];
        let block_arr = [[2u8; 16]; 4];
        let block: [&[u8]; 4] = [&block_arr[0], &block_arr[1], &block_arr[2], &block_arr[3]];
        let offsets = [0usize, 16, 32, 48];
        let mut pool = [0i16; 64];
        let mut dst8 = [0u8; 64];
        ff_snow_inner_add_yblock_c(
            &obmc, 8, block, 4, 4, 0, 4, &mut pool, &offsets, 1, &mut dst8,
        );
        // obmc=1, block=2 -> v = 8 >> 2 = 2; (2 + 8) >> 4 = 0.
        assert_eq!(dst8, [0u8; 64]);
        let mut pool2 = [100i16; 64];
        ff_snow_inner_add_yblock_c(
            &obmc, 8, block, 4, 4, 0, 4, &mut pool2, &offsets, 0, &mut dst8,
        );
        // add=0: dst -= 2 -> 98 at the touched (y*16 + x, x<4) positions,
        // 100 elsewhere.
        for (i, v) in pool2.iter().enumerate() {
            let expect = if i % 16 < 4 { 98 } else { 100 };
            assert_eq!(*v, expect, "pool2[{i}]");
        }
    }
}
