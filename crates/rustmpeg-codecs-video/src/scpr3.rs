//! ScreenPressor version 3 decoder — literal port of `libavcodec/scpr3.c`
//! (FFmpeg release/9.1), together with the model types from `scpr3.h` and
//! the `RangeCoder` / `decode_run_i` / `decode_run_p` helpers from
//! `scpr.h` (upstream, `scpr.c` `#include`s `scpr3.c`).
//!
//! # Self-contained mapping
//!
//! * `GetByteContext` is the crate's
//!   [`rustmpeg_bitstream::bytestream::GetByteContext`] (re-exported
//!   below). Its checked `bytestream2_get_*` semantics match upstream
//!   exactly: overread returns 0 and clamps the cursor; the `*u`
//!   ("unchecked") variants are only ever issued by this codec while
//!   `bytestream2_get_bytes_left() > 0`, so the safe clamping is never
//!   observable.
//! * `SCPRContext` becomes [`Scpr3Context`]. The bytestream is passed
//!   explicitly (`&mut GetByteContext`) instead of living in the context
//!   (Rust borrow rules), and the pixel planes are caller-provided
//!   `&mut [u32]` / `&[u32]` slices instead of `AVFrame *` (the C
//!   `av_frame_copy(current, last)` becomes a row-by-row
//!   `width`-pixel copy, exactly like `av_image_copy` for a 4-byte
//!   packed format).
//! * `AV_QSORT(p, num, uint8_t, cmpbytes)` (libavutil/qsort.h) is ported
//!   literally as [`av_qsort_u8`] — the upstream quicksort is *not*
//!   stable, so a generic `sort_unstable` is not a substitute.
//! * `FF_ARRAY_ELEMS(n.dectab)` is the constant [`DECTAB_LEN`].
//!
//! # Integer semantics
//!
//! All integer math is bit-exact: C unsigned wraparound is
//! `wrapping_*`; the `int rccode` parameter of `decode_adaptive45` is
//! modelled with `i32` arithmetic-shift plus `as u32` conversions at the
//! comparison/shift sites (gcc `-fwrapv` two's-complement behaviour).
//! `u16` model fields wrap exactly like the C `uint16_t` arithmetic.
//! Bounds checks that upstream lacks are added only where malformed
//! input could drive a *pixel* index out of range; they return
//! `AVERROR_INVALIDDATA` instead of panicking and never trigger on the
//! oracle-verified paths (the C code is memory-safe for
//! `linesize >= width`).

pub use rustmpeg_bitstream::bytestream::GetByteContext;

use rustmpeg_util::AVERROR_INVALIDDATA;

/// `FF_ARRAY_ELEMS(n.dectab)` — decision-table size in `scpr3.h`.
const DECTAB_LEN: usize = 32;

// ---------------------------------------------------------------------------
// AV_QSORT (libavutil/qsort.h) — literal port for uint8_t
// ---------------------------------------------------------------------------

/// `cmpbytes()` comparator: `FFDIFFSIGN(left, right)` on two `uint8_t`.
fn cmpbytes(v: &[u8], a: usize, b: usize) -> i32 {
    i32::from(v[a] > v[b]) - i32::from(v[a] < v[b])
}

/// `FFSWAP(uint8_t, a, b)`.
fn swap_u8(v: &mut [u8], a: usize, b: usize) {
    let t = v[a];
    v[a] = v[b];
    v[b] = t;
}

/// `AV_QSORT(p, num, uint8_t, cmpbytes)` — literal port of the
/// `libavutil/qsort.h` macro (in-place quicksort, not stable).
pub fn av_qsort_u8(v: &mut [u8]) {
    let n = v.len();
    if n < 2 {
        return;
    }
    let mut stack = [(0usize, 0usize); 64];
    let mut sp = 1usize;
    stack[0] = (0, n - 1);
    while sp > 0 {
        sp -= 1;
        let (mut start, mut end) = stack[sp];
        while start < end {
            if start < end - 1 {
                let mut checksort = false;
                let mut right = end - 2;
                let mut left = start + 1;
                let mut mid = start + ((end - start) >> 1);
                if cmpbytes(v, start, end) > 0 {
                    if cmpbytes(v, end, mid) > 0 {
                        swap_u8(v, start, mid);
                    } else {
                        swap_u8(v, start, end);
                    }
                } else {
                    if cmpbytes(v, start, mid) > 0 {
                        swap_u8(v, start, mid);
                    } else {
                        checksort = true;
                    }
                }
                if cmpbytes(v, mid, end) > 0 {
                    swap_u8(v, mid, end);
                    checksort = false;
                }
                if start == end - 2 {
                    break;
                }
                swap_u8(v, end - 1, mid);
                while left <= right {
                    while left <= right && cmpbytes(v, left, end - 1) < 0 {
                        left += 1;
                    }
                    while left <= right && cmpbytes(v, right, end - 1) > 0 {
                        right -= 1;
                    }
                    if left <= right {
                        swap_u8(v, left, right);
                        left += 1;
                        right -= 1;
                    }
                }
                swap_u8(v, end - 1, left);
                if checksort && (mid == left - 1 || mid == left) {
                    mid = start;
                    while mid < end && cmpbytes(v, mid, mid + 1) <= 0 {
                        mid += 1;
                    }
                    if mid == end {
                        break;
                    }
                }
                if end - left < left - start {
                    stack[sp] = (start, right);
                    sp += 1;
                    start = left + 1;
                } else {
                    stack[sp] = (left + 1, end);
                    sp += 1;
                    end = right;
                }
            } else {
                if cmpbytes(v, start, end) > 0 {
                    swap_u8(v, start, end);
                }
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// scpr3.h model types
// ---------------------------------------------------------------------------

/// `PixelModel3` (scpr3.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelModel3 {
    pub type_: u8,
    pub length: u8,
    pub maxpos: u8,
    pub fshift: u8,
    pub size: u16,
    pub cntsum: u32,
    pub symbols: [u8; 256],
    pub freqs: [u16; 256],
    pub freqs1: [u16; 256],
    pub cnts: [u16; 256],
    pub dectab: [u8; DECTAB_LEN],
}

impl Default for PixelModel3 {
    fn default() -> Self {
        Self {
            type_: 0,
            length: 0,
            maxpos: 0,
            fshift: 0,
            size: 0,
            cntsum: 0,
            symbols: [0; 256],
            freqs: [0; 256],
            freqs1: [0; 256],
            cnts: [0; 256],
            dectab: [0; DECTAB_LEN],
        }
    }
}

macro_rules! model3 {
    ($name:ident, $n:expr) => {
        /// A `scpr3.h` run/range/count/fill/sxy/mv/op model.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name {
            pub cntsum: u32,
            pub freqs: [[u16; $n]; 2],
            pub cnts: [u16; $n],
            pub dectab: [u8; DECTAB_LEN],
        }

        impl Default for $name {
            fn default() -> Self {
                Self {
                    cntsum: 0,
                    freqs: [[0; $n]; 2],
                    cnts: [0; $n],
                    dectab: [0; DECTAB_LEN],
                }
            }
        }
    };
}

model3!(FillModel3, 5);
model3!(OpModel3, 6);
model3!(RunModel3, 256);
model3!(SxyModel3, 16);
model3!(MVModel3, 512);

/// `RangeCoder` (scpr.h) — the scpr range coder, *not* the CABAC one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RangeCoder {
    pub code: u32,
    pub range: u32,
    pub code1: u32,
}

/// `SCPRContext` (scpr.h) — the persistent v3 decoder state.
///
/// The C struct also carries the v1/v2 `PixelModel` tables and the
/// `AVFrame *last_frame` / `*current_frame`; the v3 port keeps only the
/// v3 models plus the plane geometry, and the pixel planes themselves are
/// passed to [`decompress_i3`] / [`decompress_p3`] as slices.
pub struct Scpr3Context {
    pub width: i32,
    pub height: i32,
    /// Line size in 32-bit pixels (C `linesize[0] / 4`).
    pub linesize: i32,
    pub bits_per_coded_sample: i32,
    pub nbx: u32,
    pub nby: u32,
    pub nbcount: u32,
    pub blocks: Vec<u32>,
    pub rc: RangeCoder,
    /// `pixel_model3[3][4096]`, flattened.
    pub pixel_model3: Box<[PixelModel3]>,
    pub run_model3: [RunModel3; 6],
    pub range_model3: RunModel3,
    pub count_model3: RunModel3,
    pub fill_model3: FillModel3,
    pub sxy_model3: [SxyModel3; 4],
    pub mv_model3: [MVModel3; 2],
    pub op_model3: [OpModel3; 6],
}

impl Scpr3Context {
    /// `decode_init()`-style constructor: geometry + zeroed models.
    #[must_use]
    pub fn new(width: i32, height: i32, linesize: i32, bits_per_coded_sample: i32) -> Self {
        let nbx = (width as u32 + 15) / 16;
        let nby = (height as u32 + 15) / 16;
        let nbcount = nbx * nby;
        Self {
            width,
            height,
            linesize,
            bits_per_coded_sample,
            nbx,
            nby,
            nbcount,
            blocks: vec![0; nbcount as usize],
            rc: RangeCoder::default(),
            pixel_model3: vec![PixelModel3::default(); 3 * 4096].into_boxed_slice(),
            run_model3: std::array::from_fn(|_| RunModel3::default()),
            range_model3: RunModel3::default(),
            count_model3: RunModel3::default(),
            fill_model3: FillModel3::default(),
            sxy_model3: std::array::from_fn(|_| SxyModel3::default()),
            mv_model3: std::array::from_fn(|_| MVModel3::default()),
            op_model3: std::array::from_fn(|_| OpModel3::default()),
        }
    }

    /// `s->pixel_model3[comp][idx]` (flattened).
    #[inline]
    pub fn pixel_model3(&mut self, comp: usize, idx: usize) -> &mut PixelModel3 {
        &mut self.pixel_model3[comp * 4096 + idx]
    }
}

// ---------------------------------------------------------------------------
// scpr3.c — table renewal
// ---------------------------------------------------------------------------

/// `renew_table3()`.
pub fn renew_table3<const N: usize>(
    nsym: u32,
    cntsum: &mut u32,
    freqs: &mut [[u16; N]; 2],
    cnts: &mut [u16],
    dectab: &mut [u8],
) {
    let mut a: u32 = 0;
    let b: u32 = 4096 / nsym;
    let c: u32 = b - (b >> 1);

    *cntsum = c * nsym;

    for d in 0..nsym as usize {
        freqs[0][d] = b as u16;
        freqs[1][d] = a as u16;
        cnts[d] = c as u16;
        let mut q = (a + 128 - 1) >> 7;
        let f = ((a + b - 1) >> 7) + 1;
        while q < f {
            // C writes dectab[q] unconditionally; the partition always
            // fits the 32-entry table for the nsym values used upstream.
            if (q as usize) < dectab.len() {
                dectab[q as usize] = d as u8;
            }
            q += 1;
        }

        a += b;
    }
}

/// `reinit_tables3()`.
pub fn reinit_tables3(s: &mut Scpr3Context) {
    for m in s.pixel_model3.iter_mut() {
        m.type_ = 0;
    }

    for m in s.run_model3.iter_mut() {
        renew_table3(256, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
    }

    renew_table3(
        256,
        &mut s.range_model3.cntsum,
        &mut s.range_model3.freqs,
        &mut s.range_model3.cnts,
        &mut s.range_model3.dectab,
    );

    renew_table3(
        5,
        &mut s.fill_model3.cntsum,
        &mut s.fill_model3.freqs,
        &mut s.fill_model3.cnts,
        &mut s.fill_model3.dectab,
    );

    renew_table3(
        256,
        &mut s.count_model3.cntsum,
        &mut s.count_model3.freqs,
        &mut s.count_model3.cnts,
        &mut s.count_model3.dectab,
    );

    for m in s.sxy_model3.iter_mut() {
        renew_table3(16, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
    }

    for m in s.mv_model3.iter_mut() {
        renew_table3(512, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
    }

    for m in s.op_model3.iter_mut() {
        renew_table3(6, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
    }
}

// ---------------------------------------------------------------------------
// scpr3.c — range coder
// ---------------------------------------------------------------------------

/// `decode3()`.
pub fn decode3(gb: &mut GetByteContext, rc: &mut RangeCoder, a: u32, b: u32) {
    let mut code = a
        .wrapping_mul(rc.code >> 12)
        .wrapping_add(rc.code & 0xFFF)
        .wrapping_sub(b);

    while code < 0x800000 && gb.bytes_left() > 0 {
        code = gb.get_byteu() | (code << 8);
    }
    rc.code = code;
}

/// `sync_code3()`.
pub fn sync_code3(gb: &mut GetByteContext, rc: &mut RangeCoder) {
    rc.code1 = rc.code1.wrapping_add(1);
    if rc.code1 == 0x20000 {
        rc.code = gb.get_le32();
        rc.code1 = 0;
    }
}

/// `init_rangecoder3()`.
pub fn init_rangecoder3(rc: &mut RangeCoder, gb: &mut GetByteContext) {
    rc.code = gb.get_le32();
    rc.code1 = 0;
}

// ---------------------------------------------------------------------------
// scpr3.c — adaptive model 4/5 (types 4 and 5)
// ---------------------------------------------------------------------------

/// `rescale()`.
pub fn rescale(m: &mut PixelModel3, totfr: &mut u32) {
    let mut a: u32 = 256 - u32::from(m.size);
    for b in 0..m.size as usize {
        m.freqs[b] -= m.freqs[b] >> 1;
        a += u32::from(m.freqs[b]);
    }

    *totfr = a;
}

/// `add_symbol()`.
pub fn add_symbol(
    m: &mut PixelModel3,
    index: usize,
    symbol: u32,
    totfr: &mut u32,
    max: usize,
) -> i32 {
    if m.size as usize == max {
        return 0;
    }

    let size = m.size as usize;
    let mut c = size;
    while c > index {
        m.symbols[c] = m.symbols[c - 1];
        m.freqs[c] = m.freqs[c - 1];
        c -= 1;
    }

    m.symbols[index] = symbol as u8;
    m.freqs[index] = 50;
    m.size += 1;

    if m.maxpos as usize >= index {
        m.maxpos = m.maxpos.wrapping_add(1);
    }

    *totfr += 50;
    if *totfr + 50 > 4096 {
        rescale(m, totfr);
    }

    1
}

/// `decode_adaptive45()`.
///
/// `rccode` is the C `int rccode` parameter: the arithmetic right shift
/// and the `int`/`uint32_t` comparison conversions are reproduced
/// exactly (gcc `-fwrapv`).
#[allow(clippy::too_many_arguments)]
pub fn decode_adaptive45(
    m: &mut PixelModel3,
    rccode: u32,
    value: &mut u32,
    a: &mut u16,
    b: &mut u16,
    c: &mut u32,
    max: usize,
) -> i32 {
    let mut e = *c;
    let mut totfr = *c;
    let mut d: u32 = 0;

    while e <= 2048 {
        e <<= 1;
        d += 1;
    }
    let maxpos = m.maxpos as usize;
    let rccode = (rccode as i32) >> d;
    *c = u32::from(m.freqs[maxpos]);
    m.freqs[maxpos] = m.freqs[maxpos].wrapping_add(((4096 - e) >> d) as u16);

    let mut g: u32 = 0;
    let mut e2: u32 = 0;
    let mut q: usize = 0;
    while q < m.size as usize {
        let f = u32::from(m.symbols[q]);
        let p = e2.wrapping_add(f).wrapping_sub(g);
        let k = u32::from(m.freqs[q]);

        if (rccode as u32) < p {
            *value = (rccode as u32).wrapping_sub(e2).wrapping_add(g);
            *b = ((rccode as u32) << d) as u16;
            *a = (1 << d) as u16;
            m.freqs[maxpos] = *c as u16;
            let ret = add_symbol(m, q, *value, &mut totfr, max);
            *c = totfr;
            return ret;
        }

        if p.wrapping_add(k) > (rccode as u32) {
            *value = f;
            e2 = e2.wrapping_add(*value).wrapping_sub(g);
            *b = (e2 << d) as u16;
            *a = (k << d) as u16;
            m.freqs[maxpos] = *c as u16;
            m.freqs[q] = m.freqs[q].wrapping_add(50);
            totfr += 50;
            if q != maxpos && m.freqs[q] > m.freqs[maxpos] {
                m.maxpos = q as u8;
            }
            if totfr + 50 > 4096 {
                rescale(m, &mut totfr);
            }
            *c = totfr;
            return 1;
        }

        e2 = e2.wrapping_add(f).wrapping_sub(g).wrapping_add(k);
        g = f + 1;
        q += 1;
    }

    m.freqs[maxpos] = *c as u16;
    *value = g.wrapping_add(rccode as u32).wrapping_sub(e2);
    *b = ((rccode as u32) << d) as u16;
    *a = (1 << d) as u16;
    let ret = add_symbol(m, q, *value, &mut totfr, max);
    *c = totfr;
    ret
}

// ---------------------------------------------------------------------------
// scpr3.c — adaptive model 6/7 (types 6 and 7)
// ---------------------------------------------------------------------------

/// `update_model6_to_7()`.
pub fn update_model6_to_7(m: &mut PixelModel3) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 7;

    let length = m.length as usize;
    n.cntsum = u32::from(m.cnts[length]);
    for i in 0..length {
        if m.cnts[i] == 0 {
            continue;
        }
        let index = m.symbols[i] as usize;
        n.freqs[index] = m.freqs[2 * i];
        n.freqs1[index] = m.freqs[2 * i + 1];
        n.cnts[index] = m.cnts[i];
    }
    let c: u32 = 1 << m.fshift;
    let d = c - (c >> 1);
    let mut e: u32 = 0;
    for j in 0..256usize {
        let mut f = u32::from(n.freqs[j]);
        if f == 0 {
            f = c;
            n.freqs[j] = c as u16;
            n.freqs1[j] = e as u16;
            n.cnts[j] = d as u16;
        }
        let p = ((e + 127) >> 7) as usize;
        let k = (((f + e - 1) >> 7) + 1) as usize;
        if k > DECTAB_LEN {
            return AVERROR_INVALIDDATA;
        }
        for i in 0..k.saturating_sub(p) {
            n.dectab[p + i] = j as u8;
        }
        e += f;
    }

    *m = n;

    0
}

/// `calc_sum()`.
pub fn calc_sum(m: &mut PixelModel3) {
    let len = m.length as usize;
    let mut a: u32 =
        (256 - u32::from(m.size)) << if m.fshift > 0 { m.fshift - 1 } else { 0 };
    for c in 0..len {
        a += u32::from(m.cnts[c]);
    }
    m.cnts[len] = a as u16;
}

/// `rescale_dec()`.
pub fn rescale_dec(m: &mut PixelModel3) {
    let mut cnts = [0u16; 256];
    let mut freqs = [0u16; 512];
    let mut a: u32;

    a = 1 << if 0 < m.fshift { m.fshift - 1 } else { 0 };
    for bb in 0..256usize {
        cnts[bb] = a as u16;
    }

    let b = m.size as usize;
    for aa in 0..b {
        cnts[m.symbols[aa] as usize] = m.cnts[aa];
    }

    a = 0;
    for bb in 0..256usize {
        freqs[2 * bb] = cnts[bb];
        freqs[2 * bb + 1] = a as u16;
        a += u32::from(cnts[bb]);
    }

    if m.fshift > 0 {
        m.fshift -= 1;
    }

    a = (256 - u32::from(m.size)) << if 0 < m.fshift { m.fshift - 1 } else { 0 };
    let c = m.size as usize;
    for bb in 0..c {
        m.cnts[bb] -= m.cnts[bb] >> 1;
        a += u32::from(m.cnts[bb]);
        let e = m.symbols[bb] as usize;
        let g = freqs[2 * e + 1];
        m.freqs[2 * bb] = freqs[2 * e];
        m.freqs[2 * bb + 1] = g;
    }
    m.cnts[m.length as usize] = a as u16;
}

/// `update_model5_to_6()`.
///
/// The C parameter is `uint8_t value`: the argument is truncated mod 256
/// before any use (the caller passes a `uint32_t` that can exceed 255
/// when `decode_adaptive45` emits an out-of-range symbol on malformed
/// streams).
pub fn update_model5_to_6(m: &mut PixelModel3, value: u32) -> i32 {
    let value = u32::from(value as u8);
    let mut n = PixelModel3::default();
    n.type_ = 6;
    n.length = 32;

    let c = m.size as usize;
    let mut d: u32 = 256 - c as u32;
    for e in 0..c {
        d += u32::from(m.freqs[e]);
    }

    let mut e: u32 = 0;
    while d <= 2048 {
        d <<= 1;
        e += 1;
    }

    let mut q: u32 = 0;
    let mut g: usize = 0;
    let mut dd: u32 = 0;
    while g < c {
        let p = u32::from(m.symbols[g]);
        dd = dd.wrapping_add(p).wrapping_sub(q);
        q = u32::from(m.freqs[g]);
        let k = q << e;
        n.freqs[2 * g] = k as u16;
        n.freqs[2 * g + 1] = (dd << e) as u16;
        n.cnts[g] = (k - (k >> 1)) as u16;
        n.symbols[g] = p as u8;
        dd += q;
        q = p + 1;
        g += 1;
    }

    n.fshift = e as u8;
    e = 1 << n.fshift;
    d = 0;
    if value > 0 {
        let mut d2: i32 = -1;
        let mut f: u32 = 0;
        let mut gv: u32 = 0;
        for p in 0..c {
            let k = u32::from(n.symbols[p]);
            if k as i32 > d2 && k < value {
                d2 = k as i32;
                gv = u32::from(n.freqs[2 * p]);
                f = u32::from(n.freqs[2 * p + 1]);
            }
        }
        d = if 0 < gv {
            f.wrapping_add(gv)
                .wrapping_add(value.wrapping_sub(d2 as u32).wrapping_sub(1) << n.fshift)
        } else {
            value << n.fshift
        };
    }
    n.freqs[2 * c] = e as u16;
    n.freqs[2 * c + 1] = d as u16;
    n.cnts[c] = (e - (e >> 1)) as u16;
    n.symbols[c] = value as u8;
    n.size = c as u16 + 1;
    let e2 = 25 << n.fshift;
    n.cnts[c] = n.cnts[c].wrapping_add(e2 as u16);
    n.cnts[32] = n.cnts[32].wrapping_add(e2 as u16);
    if u32::from(n.cnts[32]) + e2 > 4096 {
        rescale_dec(&mut n);
    }

    calc_sum(&mut n);
    let size = n.size as usize;
    for cc in 0..size.saturating_sub(1) {
        for gg in cc + 1..size {
            let q = n.freqs[2 * gg];
            let k = n.freqs[2 * cc];
            if q > k {
                let l = n.freqs[2 * cc + 1];
                let h = n.freqs[2 * gg + 1];
                n.freqs[2 * cc] = q;
                n.freqs[2 * cc + 1] = h;
                n.freqs[2 * gg] = k;
                n.freqs[2 * gg + 1] = l;
                n.cnts.swap(cc, gg);
                n.symbols.swap(cc, gg);
            }
        }
    }

    *m = n;

    0
}

/// `grow_dec()`.
pub fn grow_dec(m: &mut PixelModel3) {
    let a = 2 * m.length as usize;
    m.cnts[2 * m.length as usize] = m.cnts[m.length as usize];
    m.length = a as u8;
}

/// `add_dec()`.
pub fn add_dec(m: &mut PixelModel3, sym: u32, f1: u32, f2: u32) -> i32 {
    if m.size >= 40 || m.size as usize >= m.length as usize {
        return -1;
    }

    let size = m.size as usize;
    m.symbols[size] = sym as u8;
    m.freqs[2 * size] = f1 as u16;
    m.freqs[2 * size + 1] = f2 as u16;
    m.cnts[size] = (f1 - (f1 >> 1)) as u16;
    m.size += 1;

    size as i32
}

/// `incr_cntdec()`.
pub fn incr_cntdec(m: &mut PixelModel3, a: usize) {
    let b: u32 = 25 << m.fshift;
    let len = m.length as usize;
    m.cnts[a] = m.cnts[a].wrapping_add(b as u16);
    m.cnts[len] = m.cnts[len].wrapping_add(b as u16);
    if a > 0 && m.cnts[a] > m.cnts[a - 1] {
        m.cnts.swap(a, a - 1);
        let d = m.freqs[2 * a];
        let e = m.freqs[2 * a + 1];
        let g = m.freqs[2 * (a - 1) + 1];
        m.freqs[2 * a] = m.freqs[2 * (a - 1)];
        m.freqs[2 * a + 1] = g;
        m.freqs[2 * (a - 1)] = d;
        m.freqs[2 * (a - 1) + 1] = e;
        m.symbols.swap(a, a - 1);
    }

    if u32::from(m.cnts[len]) + b > 4096 {
        rescale_dec(m);
    }
}

/// `decode_adaptive6()`.
pub fn decode_adaptive6(
    m: &mut PixelModel3,
    code: u32,
    value: &mut u32,
    a: &mut u16,
    b: &mut u16,
) -> i32 {
    let mut c: u32 = 0;
    let mut d: u32 = 0;
    let mut e: u32 = 0;
    let q = m.size as usize;

    let mut gi: usize = 0;
    while gi < q {
        let p = u32::from(m.freqs[2 * gi + 1]);

        if p <= code {
            let k = u32::from(m.freqs[2 * gi]);

            if p.wrapping_add(k) > code {
                *value = u32::from(m.symbols[gi]);
                *a = k as u16;
                *b = p as u16;
                incr_cntdec(m, gi);
                return 1;
            }

            if p >= d {
                c = k;
                d = p;
                e = u32::from(m.symbols[gi]);
            }
        }
        gi += 1;
    }

    let g2: u32 = 1 << m.fshift;
    let (mut f2, q2);

    if c > 0 {
        // C `int f, q` with -fwrapv: `q = f + e + 1` and
        // `f = d + c + (f << fshift)` wrap mod 2^32.
        f2 = code.wrapping_sub(d.wrapping_add(c)) >> m.fshift;
        q2 = f2.wrapping_add(e).wrapping_add(1);
        f2 = d.wrapping_add(c).wrapping_add(f2 << m.fshift);
    } else {
        q2 = code >> m.fshift;
        f2 = q2 << m.fshift;
    }

    *a = g2 as u16;
    *b = f2 as u16;
    *value = q2;

    let cl = add_dec(m, q2, g2, f2);
    let c2 = if cl < 0 {
        if m.length == 64 {
            return 0;
        }
        grow_dec(m);
        let c2 = add_dec(m, q2, g2, f2);
        if c2 < 0 {
            return AVERROR_INVALIDDATA;
        }
        c2
    } else {
        cl
    };

    incr_cntdec(m, c2 as usize);
    1
}

// ---------------------------------------------------------------------------
// scpr3.c — static model 1 (types 1..=3)
// ---------------------------------------------------------------------------

/// `update_model1_to_2()`.
pub fn update_model1_to_2(m: &mut PixelModel3, val: u32) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 2;
    n.size = m.size + 1;
    let b = m.size as usize;
    for i in 0..b {
        n.symbols[i] = m.symbols[i];
    }
    n.symbols[b] = val as u8;

    *m = n;

    0
}

/// `update_model1_to_4()`.
pub fn update_model1_to_4(m: &mut PixelModel3, val: u32) -> i32 {
    let size = m.size as usize;
    let mut n = PixelModel3::default();
    n.type_ = 4;
    n.size = size as u16;
    for i in 0..size {
        n.symbols[i] = m.symbols[i];
    }
    av_qsort_u8(&mut n.symbols[..size]);
    for i in 0..size {
        if val == u32::from(n.symbols[i]) {
            n.freqs[i] = 100;
            n.maxpos = i as u8;
        } else {
            n.freqs[i] = 50;
        }
    }

    *m = n;

    0
}

/// `update_model1_to_5()`.
pub fn update_model1_to_5(m: &mut PixelModel3, val: u32) -> i32 {
    update_model1_to_4(m, val);
    let size = m.size as usize;
    let mut a: u32 = 256 - size as u32;
    for i in 0..size {
        a += u32::from(m.freqs[i]);
    }
    m.type_ = 5;
    m.cntsum = a;

    0
}

/// `decode_static1()`.
pub fn decode_static1(m: &mut PixelModel3, val: u32) -> i32 {
    let size = m.size as usize;
    for i in 0..size {
        if val == u32::from(m.symbols[i]) {
            if size <= 4 {
                return update_model1_to_4(m, val);
            } else {
                return update_model1_to_5(m, val);
            }
        }
    }

    if size >= 14 {
        return update_model1_to_2(m, val);
    }

    m.symbols[size] = val as u8;
    m.size += 1;
    0
}

// ---------------------------------------------------------------------------
// scpr3.c — static model 2 (types 2..=3)
// ---------------------------------------------------------------------------

/// `update_model2_to_6()`.
///
/// The C parameter is `uint8_t value` (truncated mod 256, see
/// [`update_model5_to_6`]).
pub fn update_model2_to_6(m: &mut PixelModel3, value: u32, a4: usize) -> i32 {
    let value = u32::from(value as u8);
    let mut n = PixelModel3::default();
    n.type_ = 6;
    n.length = a4 as u8;

    for i in 0..a4 {
        n.symbols[i] = 1;
    }

    let c = m.size as usize;
    let mut d: u32 = 256 - c as u32 + (64 * c as u32 + 64);
    let mut e: u32 = 0;
    while d <= 2048 {
        d <<= 1;
        e += 1;
    }

    let mut g: u32 = 0;
    let mut q: u32 = 0;
    av_qsort_u8(&mut m.symbols[..c]);
    let mut dd: u32 = 0;
    for f in 0..c {
        let p = f;
        let k = u32::from(m.symbols[p]);
        g = g.wrapping_add(k).wrapping_sub(q);

        if k == value {
            dd = p as u32;
            q = 128;
        } else {
            q = 64;
        }
        let l = q << e;
        n.freqs[2 * p] = l as u16;
        n.freqs[2 * p + 1] = (g << e) as u16;
        n.symbols[p] = k as u8;
        n.cnts[p] = (l - (l >> 1)) as u16;
        g += q;
        q = k + 1;
    }
    n.size = c as u16;
    n.fshift = e as u8;
    calc_sum(&mut n);

    let dd = dd as usize;
    if dd > 0 {
        let c2 = n.freqs[0];
        let e2 = n.freqs[1];
        let g2 = n.freqs[2 * dd + 1];
        n.freqs[0] = n.freqs[2 * dd];
        n.freqs[1] = g2;
        n.freqs[2 * dd] = c2;
        n.freqs[2 * dd + 1] = e2;
        n.cnts.swap(0, dd);
        n.symbols.swap(0, dd);
    }

    *m = n;

    0
}

/// `update_model2_to_3()`.
pub fn update_model2_to_3(m: &mut PixelModel3, val: u32) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 3;
    n.size = m.size + 1;

    let size = m.size as usize;
    for i in 0..size {
        n.symbols[i] = m.symbols[i];
    }
    n.symbols[size] = val as u8;

    *m = n;

    0
}

/// `decode_static2()`.
pub fn decode_static2(m: &mut PixelModel3, val: u32) -> i32 {
    let size = m.size as usize;
    for i in 0..size {
        if val == u32::from(m.symbols[i]) {
            let a = if m.size <= 32 { 32 } else { 64 };
            return update_model2_to_6(m, val, a);
        }
    }

    if size >= 64 {
        return update_model2_to_3(m, val);
    }

    m.symbols[size] = val as u8;
    m.size += 1;

    0
}

// ---------------------------------------------------------------------------
// scpr3.c — static model 3 (type 7)
// ---------------------------------------------------------------------------

/// `update_model3_to_7()`.
///
/// The C parameter is `uint8_t value` (truncated mod 256, see
/// [`update_model5_to_6`]).
pub fn update_model3_to_7(m: &mut PixelModel3, value: u32) -> i32 {
    let value = u32::from(value as u8);
    let mut n = PixelModel3::default();
    n.type_ = 7;

    for c in 0..256usize {
        n.freqs[c] = 1;
        n.cnts[c] = 1;
    }

    let c = m.size as usize;
    let d: u32 = (4096 - (256 - c as u32)) / (c as u32 + 1);
    let e: u32 = d - (d >> 1);
    let mut g: usize = 0;
    while g < c {
        let q = g;
        g += 1;
        let q = m.symbols[q] as usize;
        n.freqs[q] = d as u16;
        n.cnts[q] = e as u16;
    }
    let vi = value as usize;
    n.freqs[vi] = n.freqs[vi].wrapping_add(d as u16);
    n.cnts[vi] = n.cnts[vi].wrapping_add(16);
    n.cntsum = 0;
    let mut csum: u32 = 0;
    for d2 in 0..256usize {
        n.cntsum = n.cntsum.wrapping_add(u32::from(n.cnts[d2]));
        n.freqs1[d2] = csum as u16;
        let g2 = u32::from(n.freqs[d2]);
        let f = ((csum + g2 - 1) >> 7) + 1;
        if f as usize > DECTAB_LEN {
            return AVERROR_INVALIDDATA;
        }
        let mut q = (csum + 128 - 1) >> 7;
        while q < f {
            if (q as usize) < n.dectab.len() {
                n.dectab[q as usize] = d2 as u8;
            }
            q += 1;
        }
        csum += g2;
    }

    *m = n;

    0
}

/// `decode_static3()`.
pub fn decode_static3(m: &mut PixelModel3, val: u32) -> i32 {
    let size = m.size as usize;

    for i in 0..size {
        if val == u32::from(m.symbols[i]) {
            return update_model3_to_7(m, val);
        }
    }

    if size >= 256 {
        return 0;
    }

    m.symbols[size] = val as u8;
    m.size += 1;
    0
}

// ---------------------------------------------------------------------------
// scpr3.c — decode_value3 / calc_sum5 / update_model4_to_5
// ---------------------------------------------------------------------------

/// `decode_value3()`.
///
/// `freqs1` is the C `freqs1` parameter (symbol widths, i.e. the model's
/// `freqs[0]` row) and `freqs2` the C `freqs2` parameter (cumulative
/// starts, i.e. `freqs[1]`).
#[allow(clippy::too_many_arguments)]
pub fn decode_value3(
    rc: &mut RangeCoder,
    gb: &mut GetByteContext,
    max: u32,
    cntsum: &mut u32,
    freqs1: &mut [u16],
    freqs2: &mut [u16],
    cnts: &mut [u16],
    dectable: &mut [u8],
    value: &mut u32,
) -> i32 {
    let mut r = u32::from(dectable[((rc.code & 0xFFF) >> 7) as usize]);
    if r < max {
        while u32::from(freqs2[r as usize + 1]) <= (rc.code & 0xFFF) {
            r += 1;
            if r >= max {
                break;
            }
        }
    }

    if r > max {
        return AVERROR_INVALIDDATA;
    }

    cnts[r as usize] = cnts[r as usize].wrapping_add(16);
    let a = u32::from(freqs1[r as usize]);
    let b = u32::from(freqs2[r as usize]);
    *cntsum = cntsum.wrapping_add(16);
    if *cntsum + 16 > 4096 {
        *cntsum = 0;
        // C declares `int c` and `uint32_t g, q`: `c` is signed, so
        // `q = ((c - 1) >> 7) + 1` uses an *arithmetic* right shift when
        // the running sum is still 0 (possible when cnts[0] == 0, e.g. a
        // freshly zeroed model). Modelled with i32 + wrapping ops.
        let mut c: i32 = 0;
        for i in 0..max as usize + 1 {
            let e = u32::from(cnts[i]);
            freqs2[i] = c as u16;
            freqs1[i] = e as u16;
            let g = ((c + 127) >> 7) as u32;
            c = c.wrapping_add(e as i32);
            let q = (c.wrapping_sub(1) >> 7).wrapping_add(1) as u32;
            if q > g {
                for j in 0..q - g {
                    let idx = (j + g) as usize;
                    if idx < dectable.len() {
                        dectable[idx] = i as u8;
                    }
                }
            }
            let y = e - (e >> 1);
            cnts[i] = y as u16;
            *cntsum += y;
        }
    }

    decode3(gb, rc, a, b);
    sync_code3(gb, rc);

    *value = r;

    0
}

/// `calc_sum5()`.
pub fn calc_sum5(m: &mut PixelModel3) {
    let mut a: u32 = 256 - u32::from(m.size);
    for b in 0..m.size as usize {
        a += u32::from(m.freqs[b]);
    }
    m.cntsum = a;
}

/// `update_model4_to_5()`.
pub fn update_model4_to_5(m: &mut PixelModel3, value: u32) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 5;

    let mut c = 0usize;
    let mut e: u32 = 0;
    while c < m.size as usize && u32::from(m.symbols[c]) < value {
        n.symbols[c] = m.symbols[c];
        let f = u32::from(m.freqs[c]);
        n.freqs[c] = f as u16;
        e += f;
        c += 1;
    }

    let mut g = c;
    n.symbols[g] = value as u8;
    n.freqs[g] = 50;
    e += 50;
    g += 1;
    while c < m.size as usize {
        n.symbols[g] = m.symbols[c];
        let f = u32::from(m.freqs[c]);
        n.freqs[g] = f as u16;
        e += f;
        g += 1;
        c += 1;
    }
    n.size = m.size + 1;
    if e > 4096 {
        let mut totfr = 0u32;
        rescale(&mut n, &mut totfr);
    }

    calc_sum5(&mut n);

    *m = n;

    0
}

/// `decode_unit3()`.
///
/// The C signature takes `SCPRContext *s` and uses `s->gb` / `s->rc`;
/// the Rust port passes them explicitly.
#[allow(clippy::too_many_arguments)]
pub fn decode_unit3(
    rc: &mut RangeCoder,
    gb: &mut GetByteContext,
    m: &mut PixelModel3,
    code: u32,
    value: &mut u32,
) -> i32 {
    let mut a: u16 = 0;
    let mut b: u16 = 0;
    let type_ = m.type_;
    match type_ {
        0 => {
            *value = gb.get_byte();
            m.type_ = 1;
            m.size = 1;
            m.symbols[0] = *value as u8;
            sync_code3(gb, rc);
        }
        1 => {
            *value = gb.get_byte();
            decode_static1(m, *value);
            sync_code3(gb, rc);
        }
        2 => {
            *value = gb.get_byte();
            decode_static2(m, *value);
            sync_code3(gb, rc);
        }
        3 => {
            *value = gb.get_byte();
            let ret = decode_static3(m, *value);
            if ret < 0 {
                return AVERROR_INVALIDDATA;
            }
            sync_code3(gb, rc);
        }
        4 => {
            let mut param = u32::from(m.freqs[0])
                + u32::from(m.freqs[1])
                + u32::from(m.freqs[2])
                + u32::from(m.freqs[3])
                + 256
                - u32::from(m.size);
            if decode_adaptive45(m, code, value, &mut a, &mut b, &mut param, 4) == 0 {
                update_model4_to_5(m, *value);
            }
            decode3(gb, rc, u32::from(a), u32::from(b));
            sync_code3(gb, rc);
        }
        5 => {
            // C passes `&m->cntsum` straight in; a model transition
            // replaces the whole struct (so the updated sum is only kept
            // when no transition happens).
            let mut cntsum = m.cntsum;
            let ret = decode_adaptive45(m, code, value, &mut a, &mut b, &mut cntsum, 16);
            m.cntsum = cntsum;
            if ret == 0 {
                update_model5_to_6(m, *value);
            }
            decode3(gb, rc, u32::from(a), u32::from(b));
            sync_code3(gb, rc);
        }
        6 => {
            let mut ret = decode_adaptive6(m, code, value, &mut a, &mut b);
            if ret == 0 {
                ret = update_model6_to_7(m);
            }
            if ret < 0 {
                return ret;
            }
            decode3(gb, rc, u32::from(a), u32::from(b));
            sync_code3(gb, rc);
        }
        _ => {
            // type 7: C passes m->freqs as freqs1 and m->freqs1 as freqs2.
            return decode_value3(
                rc,
                gb,
                255,
                &mut m.cntsum,
                &mut m.freqs,
                &mut m.freqs1,
                &mut m.cnts,
                &mut m.dectab,
                value,
            );
        }
    }

    if *value > 255 {
        return AVERROR_INVALIDDATA;
    }

    0
}

/// `decode_units3()`.
pub fn decode_units3(
    s: &mut Scpr3Context,
    gb: &mut GetByteContext,
    red: &mut u32,
    green: &mut u32,
    blue: &mut u32,
    cx: &mut i32,
    cx1: &mut i32,
) -> i32 {
    let code = s.rc.code & 0xFFF;
    let idx = (*cx + *cx1) as usize;
    let ret = decode_unit3(&mut s.rc, gb, &mut s.pixel_model3[idx], code, red);
    if ret < 0 {
        return ret;
    }

    *cx1 = (*cx << 6) & 0xFC0;
    *cx = (*red >> 2) as i32;

    let code = s.rc.code & 0xFFF;
    let idx = (*cx + *cx1) as usize;
    let ret = decode_unit3(&mut s.rc, gb, &mut s.pixel_model3[4096 + idx], code, green);
    if ret < 0 {
        return ret;
    }

    *cx1 = (*cx << 6) & 0xFC0;
    *cx = (*green >> 2) as i32;

    let code = s.rc.code & 0xFFF;
    let idx = (*cx + *cx1) as usize;
    let ret = decode_unit3(&mut s.rc, gb, &mut s.pixel_model3[8192 + idx], code, blue);
    if ret < 0 {
        return ret;
    }

    *cx1 = (*cx << 6) & 0xFC0;
    *cx = (*blue >> 2) as i32;

    0
}

macro_rules! model3_decode {
    ($ty:ty) => {
        impl $ty {
            /// `decode_value3()` over this model's tables.
            #[allow(clippy::too_many_arguments)]
            pub fn decode(
                &mut self,
                rc: &mut RangeCoder,
                gb: &mut GetByteContext,
                max: u32,
                value: &mut u32,
            ) -> i32 {
                let (freqs0, freqs1) = self.freqs.split_at_mut(1);
                decode_value3(
                    rc,
                    gb,
                    max,
                    &mut self.cntsum,
                    &mut freqs0[0],
                    &mut freqs1[0],
                    &mut self.cnts,
                    &mut self.dectab,
                    value,
                )
            }
        }
    };
}

model3_decode!(FillModel3);
model3_decode!(OpModel3);
model3_decode!(RunModel3);
model3_decode!(SxyModel3);
model3_decode!(MVModel3);

// ---------------------------------------------------------------------------
// scpr.h — decode_run_i / decode_run_p
// ---------------------------------------------------------------------------

/// `decode_run_i()` (scpr.h).
#[allow(clippy::too_many_arguments)]
pub fn decode_run_i(
    width: i32,
    height: i32,
    bits_per_coded_sample: i32,
    ptype: u32,
    mut run: i32,
    px: &mut i32,
    py: &mut i32,
    mut clr: u32,
    dst: &mut [u32],
    linesize: i32,
    plx: &mut u32,
    ply: &mut u32,
    backstep: u32,
    off: i32,
    cx: &mut i32,
    cx1: &mut i32,
) -> i32 {
    let mut x = *px;
    let mut y = *py;
    let mut lx = *plx;
    let mut ly = *ply;

    if y >= height {
        return AVERROR_INVALIDDATA;
    }

    let get = |buf: &[u32], idx: i64| -> Option<u32> {
        if idx < 0 {
            None
        } else {
            buf.get(idx as usize).copied()
        }
    };
    let put = |buf: &mut [u32], idx: i64, v: u32| -> bool {
        if idx < 0 {
            return false;
        }
        match buf.get_mut(idx as usize) {
            Some(p) => {
                *p = v;
                true
            }
            None => false,
        }
    };

    match ptype {
        0 => {
            while run > 0 {
                run -= 1;
                let idx = y as i64 * linesize as i64 + x as i64;
                if !put(dst, idx, clr) {
                    return AVERROR_INVALIDDATA;
                }
                lx = x as u32;
                ly = y as u32;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height && run > 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
        }
        1 => {
            while run > 0 {
                run -= 1;
                let src = ly as i64 * linesize as i64 + lx as i64;
                let idx = y as i64 * linesize as i64 + x as i64;
                let v = match get(dst, src) {
                    Some(v) => v,
                    None => return AVERROR_INVALIDDATA,
                };
                if !put(dst, idx, v) {
                    return AVERROR_INVALIDDATA;
                }
                lx = x as u32;
                ly = y as u32;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height && run > 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
            clr = match get(dst, ly as i64 * linesize as i64 + lx as i64) {
                Some(v) => v,
                None => return AVERROR_INVALIDDATA,
            };
        }
        2 => {
            if y < 1 {
                return AVERROR_INVALIDDATA;
            }
            while run > 0 {
                run -= 1;
                let src = (y as i64 * linesize as i64 + x as i64) + off as i64 + 1;
                let idx = y as i64 * linesize as i64 + x as i64;
                let v = match get(dst, src) {
                    Some(v) => v,
                    None => return AVERROR_INVALIDDATA,
                };
                clr = v;
                if !put(dst, idx, v) {
                    return AVERROR_INVALIDDATA;
                }
                lx = x as u32;
                ly = y as u32;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height && run > 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
        }
        4 => {
            if y < 1 || (y == 1 && x == 0) {
                return AVERROR_INVALIDDATA;
            }
            while run > 0 {
                run -= 1;
                let off1 = (ly as i64 * linesize as i64 + lx as i64) * 4;
                let off2 = (y as i64 * linesize as i64 + x as i64 + off as i64) * 4;
                let z: i64 = if x == 0 { i64::from(backstep) * 4 } else { 0 };
                let ob = |i: i64, c: i64| -> Option<i32> {
                    let byte = i + c;
                    if byte < 0 {
                        return None;
                    }
                    let w = dst.get(byte as usize / 4).copied().unwrap_or(0);
                    Some(((w >> (8 * ((byte as usize) % 4))) & 0xFF) as i32)
                };
                let r = match (ob(off1, 0), ob(off2, 4), ob(off2 - z, 0)) {
                    (Some(a), Some(b), Some(c)) => a + b - c,
                    _ => return AVERROR_INVALIDDATA,
                };
                let g = match (ob(off1, 1), ob(off2, 5), ob(off2 - z, 1)) {
                    (Some(a), Some(b), Some(c)) => a + b - c,
                    _ => return AVERROR_INVALIDDATA,
                };
                let b = match (ob(off1, 2), ob(off2, 6), ob(off2 - z, 2)) {
                    (Some(a), Some(b), Some(c)) => a + b - c,
                    _ => return AVERROR_INVALIDDATA,
                };
                clr = (((b & 0xFF) as u32) << 16)
                    + (((g & 0xFF) as u32) << 8)
                    + ((r & 0xFF) as u32);
                let idx = y as i64 * linesize as i64 + x as i64;
                if !put(dst, idx, clr) {
                    return AVERROR_INVALIDDATA;
                }
                lx = x as u32;
                ly = y as u32;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height && run > 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
        }
        5 => {
            if y < 1 || (y == 1 && x == 0) {
                return AVERROR_INVALIDDATA;
            }
            while run > 0 {
                run -= 1;
                let z: i64 = if x == 0 { i64::from(backstep) } else { 0 };
                let src = (y as i64 * linesize as i64 + x as i64) + off as i64 - z;
                let idx = y as i64 * linesize as i64 + x as i64;
                let v = match get(dst, src) {
                    Some(v) => v,
                    None => return AVERROR_INVALIDDATA,
                };
                clr = v;
                if !put(dst, idx, v) {
                    return AVERROR_INVALIDDATA;
                }
                lx = x as u32;
                ly = y as u32;
                x += 1;
                if x >= width {
                    x = 0;
                    y += 1;
                    if y >= height && run > 0 {
                        return AVERROR_INVALIDDATA;
                    }
                }
            }
        }
        _ => {}
    }

    *px = x;
    *py = y;
    *plx = lx;
    *ply = ly;

    if bits_per_coded_sample == 16 {
        *cx1 = ((clr & 0x3F00) >> 2) as i32;
        *cx = ((clr & 0x3FFFFF) >> 16) as i32;
    } else {
        *cx1 = ((clr & 0xFC00) >> 4) as i32;
        *cx = ((clr & 0xFFFFFF) >> 18) as i32;
    }

    0
}

/// `decode_run_p()` (scpr.h).
#[allow(clippy::too_many_arguments)]
pub fn decode_run_p(
    width: i32,
    height: i32,
    bits_per_coded_sample: i32,
    ptype: u32,
    mut run: i32,
    x: i32,
    _y: i32,
    mut clr: u32,
    dst: &mut [u32],
    prev: &[u32],
    linesize: i32,
    plinesize: i32,
    bx: &mut u32,
    by: &mut u32,
    backstep: u32,
    sx1: i32,
    sx2: i32,
    cx: &mut i32,
    cx1: &mut i32,
) -> i32 {
    let get = |buf: &[u32], idx: i64| -> Option<u32> {
        if idx < 0 {
            None
        } else {
            buf.get(idx as usize).copied()
        }
    };
    let put = |buf: &mut [u32], idx: i64, v: u32| -> bool {
        if idx < 0 {
            return false;
        }
        match buf.get_mut(idx as usize) {
            Some(p) => {
                *p = v;
                true
            }
            None => false,
        }
    };

    match ptype {
        0 => {
            while run > 0 {
                run -= 1;
                if *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let idx = *by as i64 * linesize as i64 + *bx as i64;
                if !put(dst, idx, clr) {
                    return AVERROR_INVALIDDATA;
                }
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        1 => {
            while run > 0 {
                run -= 1;
                let z: i64 = if *bx == 0 {
                    if *by < 1 {
                        return AVERROR_INVALIDDATA;
                    }
                    i64::from(backstep)
                } else {
                    0
                };
                if *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let src = (*by as i64 * linesize as i64 + *bx as i64) - 1 - z;
                let idx = *by as i64 * linesize as i64 + *bx as i64;
                let v = match get(dst, src) {
                    Some(v) => v,
                    None => return AVERROR_INVALIDDATA,
                };
                clr = v;
                if !put(dst, idx, v) {
                    return AVERROR_INVALIDDATA;
                }
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        2 => {
            while run > 0 {
                run -= 1;
                if *by < 1 || *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let src = (*by as i64 - 1) * linesize as i64 + *bx as i64;
                let idx = *by as i64 * linesize as i64 + *bx as i64;
                let v = match get(dst, src) {
                    Some(v) => v,
                    None => return AVERROR_INVALIDDATA,
                };
                clr = v;
                if !put(dst, idx, v) {
                    return AVERROR_INVALIDDATA;
                }
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        3 => {
            while run > 0 {
                run -= 1;
                if *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let src = *by as i64 * plinesize as i64 + *bx as i64;
                let idx = *by as i64 * linesize as i64 + *bx as i64;
                let v = match get(prev, src) {
                    Some(v) => v,
                    None => return AVERROR_INVALIDDATA,
                };
                clr = v;
                if !put(dst, idx, v) {
                    return AVERROR_INVALIDDATA;
                }
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        4 => {
            while run > 0 {
                run -= 1;
                if *by < 1 || *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let z: i64 = if *bx == 0 {
                    if *by < 2 {
                        return AVERROR_INVALIDDATA;
                    }
                    i64::from(backstep)
                } else {
                    0
                };
                let p0 = (*by as i64 - 1) * linesize as i64 + *bx as i64;
                let p1 = (*by as i64 * linesize as i64 + *bx as i64) - 1 - z;
                let p2 = ((*by as i64 - 1) * linesize as i64 + *bx as i64) - 1 - z;
                let ob = |i: i64, c: i64| -> Option<i32> {
                    let byte = i * 4 + c;
                    if byte < 0 {
                        return None;
                    }
                    let w = dst.get(byte as usize / 4).copied().unwrap_or(0);
                    Some(((w >> (8 * ((byte as usize) % 4))) & 0xFF) as i32)
                };
                let r = match (ob(p0, 0), ob(p1, 0), ob(p2, 0)) {
                    (Some(a), Some(b), Some(c)) => a + b - c,
                    _ => return AVERROR_INVALIDDATA,
                };
                let g = match (ob(p0, 1), ob(p1, 1), ob(p2, 1)) {
                    (Some(a), Some(b), Some(c)) => a + b - c,
                    _ => return AVERROR_INVALIDDATA,
                };
                let b = match (ob(p0, 2), ob(p1, 2), ob(p2, 2)) {
                    (Some(a), Some(b), Some(c)) => a + b - c,
                    _ => return AVERROR_INVALIDDATA,
                };
                clr = (((b & 0xFF) as u32) << 16)
                    + (((g & 0xFF) as u32) << 8)
                    + ((r & 0xFF) as u32);
                let idx = *by as i64 * linesize as i64 + *bx as i64;
                if !put(dst, idx, clr) {
                    return AVERROR_INVALIDDATA;
                }
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        5 => {
            while run > 0 {
                run -= 1;
                if *by < 1 || *by as i32 >= height {
                    return AVERROR_INVALIDDATA;
                }
                let z: i64 = if *bx == 0 {
                    if *by < 2 {
                        return AVERROR_INVALIDDATA;
                    }
                    i64::from(backstep)
                } else {
                    0
                };
                let src = (*by as i64 - 1) * linesize as i64 + *bx as i64 - 1 - z;
                let idx = *by as i64 * linesize as i64 + *bx as i64;
                let v = match get(dst, src) {
                    Some(v) => v,
                    None => return AVERROR_INVALIDDATA,
                };
                clr = v;
                if !put(dst, idx, v) {
                    return AVERROR_INVALIDDATA;
                }
                *bx += 1;
                if *bx as i32 >= x * 16 + sx2 || *bx as i32 >= width {
                    *bx = (x * 16 + sx1) as u32;
                    *by += 1;
                }
            }
        }
        _ => {}
    }

    if bits_per_coded_sample == 16 {
        *cx1 = ((clr & 0x3F00) >> 2) as i32;
        *cx = ((clr & 0x3FFFFF) >> 16) as i32;
    } else {
        *cx1 = ((clr & 0xFC00) >> 4) as i32;
        *cx = ((clr & 0xFFFFFF) >> 18) as i32;
    }

    0
}

// ---------------------------------------------------------------------------
// scpr3.c — decompress_i3 / decompress_p3
// ---------------------------------------------------------------------------

/// `decompress_i3()`.
///
/// `gb` is the packet bytestream (C `s->gb`, already positioned at the
/// frame data — the C `decode_frame` peeks the type byte, this function
/// skips it). `dst` is the current frame plane (`linesize * height`
/// 32-bit pixels, caller-initialized — the C code leaves untouched
/// pixels as-is on error paths); `linesize` is in pixels.
pub fn decompress_i3(
    s: &mut Scpr3Context,
    gb: &mut GetByteContext,
    dst: &mut [u32],
    linesize: i32,
) -> i32 {
    let width = s.width;
    let height = s.height;
    let backstep = linesize.wrapping_sub(width) as u32;
    let mut cx = 0i32;
    let mut cx1 = 0i32;
    let mut k = 0i32;
    let mut y = 0i32;
    let mut x = 0i32;
    let mut clr = 0u32;
    let mut lx = 0u32;
    let mut ly = 0u32;

    // bytestream2_skip(gb, 1)
    gb.skip(1);
    init_rangecoder3(&mut s.rc, gb);
    reinit_tables3(s);

    while k < width + 1 {
        let mut r = 0u32;
        let mut g = 0u32;
        let mut b = 0u32;
        let ret = decode_units3(s, gb, &mut r, &mut g, &mut b, &mut cx, &mut cx1);
        if ret < 0 {
            return ret;
        }
        let mut run = 0u32;
        let ret = s.run_model3[0].decode(&mut s.rc, gb, 255, &mut run);
        if ret < 0 {
            return ret;
        }
        if run == 0 {
            return AVERROR_INVALIDDATA;
        }

        clr = (b << 16) + (g << 8) + r;
        k += run as i32;
        while run > 0 {
            run -= 1;
            if y >= height {
                return AVERROR_INVALIDDATA;
            }
            let idx = y as i64 * linesize as i64 + x as i64;
            match dst.get_mut(idx as usize) {
                Some(p) => *p = clr,
                None => return AVERROR_INVALIDDATA,
            }
            lx = x as u32;
            ly = y as u32;
            x += 1;
            if x >= width {
                x = 0;
                y += 1;
            }
        }
    }
    let off = -linesize - 1;
    let mut ptype = 0u32;

    while x < width && y < height {
        let ret = s.op_model3[ptype as usize].decode(&mut s.rc, gb, 5, &mut ptype);
        if ret < 0 {
            return ret;
        }
        if ptype == 0 {
            let mut r = 0u32;
            let mut g = 0u32;
            let mut b = 0u32;
            let ret = decode_units3(s, gb, &mut r, &mut g, &mut b, &mut cx, &mut cx1);
            if ret < 0 {
                return ret;
            }
            clr = (b << 16) + (g << 8) + r;
        }
        if ptype > 5 {
            return AVERROR_INVALIDDATA;
        }
        let mut run = 0u32;
        let ret = s.run_model3[ptype as usize].decode(&mut s.rc, gb, 255, &mut run);
        if ret < 0 {
            return ret;
        }
        if run == 0 {
            return AVERROR_INVALIDDATA;
        }

        let bpc = s.bits_per_coded_sample;
        let ret = decode_run_i(
            width,
            height,
            bpc,
            ptype,
            run as i32,
            &mut x,
            &mut y,
            clr,
            dst,
            linesize,
            &mut lx,
            &mut ly,
            backstep,
            off,
            &mut cx,
            &mut cx1,
        );
        if ret < 0 {
            return ret;
        }
    }

    0
}

/// `decompress_p3()`.
///
/// `dst` / `prev` are the current / last frame planes. The C
/// `av_frame_copy(s->current_frame, s->last_frame)` is reproduced as a
/// row-by-row `width`-pixel copy (what `av_image_copy` does for a 4-byte
/// packed format); padding pixels between `width` and `linesize` are
/// *not* copied, exactly like upstream.
pub fn decompress_p3(
    s: &mut Scpr3Context,
    gb: &mut GetByteContext,
    dst: &mut [u32],
    linesize: i32,
    prev: &[u32],
    plinesize: i32,
) -> i32 {
    let width = s.width;
    let height = s.height;
    let backstep = linesize - width;
    let mut cx = 0i32;
    let mut cx1 = 0i32;
    let mut mvx = 0i32;
    let mut mvy = 0i32;

    if gb.get_byte() == 0 {
        return 1;
    }
    init_rangecoder3(&mut s.rc, gb);

    let mut min = 0u32;
    let mut max = 0u32;
    let mut temp = 0u32;
    let mut ret = s.range_model3.decode(&mut s.rc, gb, 255, &mut min);
    ret |= s.range_model3.decode(&mut s.rc, gb, 255, &mut temp);
    if ret < 0 {
        return ret;
    }

    min += temp << 8;
    ret = s.range_model3.decode(&mut s.rc, gb, 255, &mut max);
    ret |= s.range_model3.decode(&mut s.rc, gb, 255, &mut temp);
    if ret < 0 {
        return ret;
    }

    max += temp << 8;
    if min > max || min >= s.nbcount {
        return AVERROR_INVALIDDATA;
    }

    s.blocks.iter_mut().for_each(|b| *b = 0);

    while min <= max {
        let mut fill = 0u32;
        let mut count = 0u32;

        let mut ret = s.fill_model3.decode(&mut s.rc, gb, 4, &mut fill);
        ret |= s.count_model3.decode(&mut s.rc, gb, 255, &mut count);
        if ret < 0 {
            return ret;
        }
        if count == 0 {
            return AVERROR_INVALIDDATA;
        }

        while min < s.nbcount && count > 0 {
            s.blocks[min as usize] = fill;
            min += 1;
            count -= 1;
        }
    }

    // av_frame_copy(s->current_frame, s->last_frame)
    for y in 0..height as usize {
        let src = y * plinesize as usize;
        let d = y * linesize as usize;
        let w = width as usize;
        if src + w > prev.len() || d + w > dst.len() {
            return AVERROR_INVALIDDATA;
        }
        dst[d..d + w].copy_from_slice(&prev[src..src + w]);
    }

    for y in 0..s.nby as i32 {
        for x in 0..s.nbx as i32 {
            let mut sy1 = 0i32;
            let mut sy2 = 16i32;
            let mut sx1 = 0i32;
            let mut sx2 = 16i32;

            let blk = s.blocks[y as usize * s.nbx as usize + x as usize];
            if blk == 0 {
                continue;
            }

            if (blk.wrapping_add(1) & 1) > 0 {
                let (mut vx1, mut vy1, mut vx2, mut vy2) = (0u32, 0u32, 0u32, 0u32);
                let mut ret = s.sxy_model3[0].decode(&mut s.rc, gb, 15, &mut vx1);
                ret |= s.sxy_model3[1].decode(&mut s.rc, gb, 15, &mut vy1);
                ret |= s.sxy_model3[2].decode(&mut s.rc, gb, 15, &mut vx2);
                ret |= s.sxy_model3[3].decode(&mut s.rc, gb, 15, &mut vy2);
                if ret < 0 {
                    return ret;
                }
                sx1 = vx1 as i32;
                sy1 = vy1 as i32;
                sx2 = vx2 as i32;
                sy2 = vy2 as i32;

                sx2 += 1;
                sy2 += 1;
            }
            if (blk.wrapping_add(3) & 2) > 0 {
                let by = y * 16;
                let bx = x * 16;

                let a = s.rc.code & 0xFFF;
                let mut c = 1;
                if a < 0x800 {
                    c = 0;
                }
                let b = if c == 0 { 0 } else { 2048 };

                let mut code = a
                    .wrapping_add((s.rc.code >> 1) & 0xFFFFF800)
                    .wrapping_sub(b);
                while code < 0x800000 && gb.bytes_left() > 0 {
                    code = gb.get_byteu() | (code << 8);
                }
                s.rc.code = code;

                sync_code3(gb, &mut s.rc);

                if c == 0 {
                    let mut ux = 0u32;
                    let mut uy = 0u32;
                    let mut ret = s.mv_model3[0].decode(&mut s.rc, gb, 511, &mut ux);
                    ret |= s.mv_model3[1].decode(&mut s.rc, gb, 511, &mut uy);
                    if ret < 0 {
                        return ret;
                    }
                    mvx = ux as i32 - 256;
                    mvy = uy as i32 - 256;
                }

                if by + mvy + sy1 < 0
                    || bx + mvx + sx1 < 0
                    || by + mvy + sy1 >= height
                    || bx + mvx + sx1 >= width
                {
                    return AVERROR_INVALIDDATA;
                }

                let mut i = 0i32;
                while i < sy2 - sy1
                    && (by + sy1 + i) < height
                    && (by + mvy + sy1 + i) < height
                {
                    let mut j = 0i32;
                    while j < sx2 - sx1
                        && (bx + sx1 + j) < width
                        && (bx + mvx + sx1 + j) < width
                    {
                        let di = (by + i + sy1) as i64 * linesize as i64
                            + (bx + sx1 + j) as i64;
                        let si = (by + mvy + sy1 + i) as i64 * plinesize as i64
                            + (bx + sx1 + mvx + j) as i64;
                        let v = if si < 0 {
                            0
                        } else {
                            prev.get(si as usize).copied().unwrap_or(0)
                        };
                        if di < 0 || dst.get_mut(di as usize).is_none() {
                            return AVERROR_INVALIDDATA;
                        }
                        dst[di as usize] = v;
                        j += 1;
                    }
                    i += 1;
                }
            } else {
                let mut bx = (x * 16 + sx1) as u32;
                let mut by = (y * 16 + sy1) as u32;
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;
                let mut clr = 0u32;
                let mut ptype = 0u32;

                if bx as i32 >= width {
                    return AVERROR_INVALIDDATA;
                }

                while (by as i32) < y * 16 + sy2 && (by as i32) < height {
                    let ret = s.op_model3[ptype as usize].decode(&mut s.rc, gb, 5, &mut ptype);
                    if ret < 0 {
                        return ret;
                    }
                    if ptype == 0 {
                        let ret = decode_units3(s, gb, &mut r, &mut g, &mut b, &mut cx, &mut cx1);
                        if ret < 0 {
                            return ret;
                        }
                        clr = (b << 16) + (g << 8) + r;
                    }
                    if ptype > 5 {
                        return AVERROR_INVALIDDATA;
                    }
                    let mut run = 0u32;
                    let ret = s.run_model3[ptype as usize].decode(&mut s.rc, gb, 255, &mut run);
                    if ret < 0 {
                        return ret;
                    }
                    if run == 0 {
                        return AVERROR_INVALIDDATA;
                    }

                    let bpc = s.bits_per_coded_sample;
                    let ret = decode_run_p(
                        width,
                        height,
                        bpc,
                        ptype,
                        run as i32,
                        x,
                        y,
                        clr,
                        dst,
                        prev,
                        linesize,
                        plinesize,
                        &mut bx,
                        &mut by,
                        backstep as u32,
                        sx1,
                        sx2,
                        &mut cx,
                        &mut cx1,
                    );
                    if ret < 0 {
                        return ret;
                    }
                }
            }
        }
    }

    0
}

// ---------------------------------------------------------------------------
// unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The initial tables partition the 12-bit code space exactly: widths
    /// sum to 4096, `freqs[1]` is their prefix sum and every decision-table
    /// slot points at the symbol owning that 128-code bucket.
    #[test]
    fn renew_table3_builds_partition() {
        let mut m = RunModel3::default();
        renew_table3(256, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
        assert_eq!(
            m.freqs[0].iter().map(|&f| u32::from(f)).sum::<u32>(),
            4096
        );
        let mut acc = 0u32;
        for i in 0..256 {
            assert_eq!(u32::from(m.freqs[1][i]), acc);
            acc += u32::from(m.freqs[0][i]);
        }
        for (bucket, &sym) in m.dectab.iter().enumerate() {
            let lo = (bucket as u32) << 7;
            let sym = sym as usize;
            assert!(u32::from(m.freqs[1][sym]) <= lo);
            assert!(lo < u32::from(m.freqs[1][sym]) + u32::from(m.freqs[0][sym]));
        }
    }

    /// `renew_table3` for every nsym used upstream: widths sum to 4096 and
    /// the `decode_value3` search (dectab seed + linear fix-up) resolves
    /// every 128-code bucket to the symbol owning its start.
    ///
    /// Trap: `dectab` is `uint8_t[32]`, so for nsym=512 the symbol index
    /// is *truncated* (`d as u8`); the fix-up loop in `decode_value3`
    /// compensates. The test replays that exact search.
    #[test]
    fn renew_table3_all_nsym() {
        fn check<const N: usize>(
            nsym: u32,
            cntsum: u32,
            freqs: &[[u16; N]; 2],
            cnts: &[u16],
            dectab: &[u8],
        ) {
            assert_eq!(cntsum, (4096 / nsym - (4096 / nsym) / 2) * nsym);
            let mut acc = 0u32;
            for i in 0..nsym as usize {
                assert_eq!(u32::from(freqs[1][i]), acc);
                acc += u32::from(freqs[0][i]);
            }
            assert_eq!(acc, nsym * (4096 / nsym));
            // decode_value3 is called with max = nsym - 1 for these models.
            let max = nsym - 1;
            for (bucket, &seed) in dectab.iter().enumerate() {
                let lo = (bucket as u32) << 7;
                // decode_value3's search, replayed literally.
                let mut r = u32::from(seed);
                if r < max {
                    while u32::from(freqs[1][r as usize + 1]) <= lo {
                        r += 1;
                        if r >= max {
                            break;
                        }
                    }
                }
                assert!(r <= max, "nsym={nsym} bucket={bucket}");
                let sym = r as usize;
                assert!(u32::from(freqs[1][sym]) <= lo, "nsym={nsym} bucket={bucket}");
                assert!(
                    lo < u32::from(freqs[1][sym]) + u32::from(freqs[0][sym]),
                    "nsym={nsym} bucket={bucket}"
                );
                assert_eq!(u32::from(cnts[sym]), 4096 / nsym - (4096 / nsym) / 2);
            }
        }
        let mut m = RunModel3::default();
        renew_table3(256, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
        check(256, m.cntsum, &m.freqs, &m.cnts, &m.dectab);
        let mut m = FillModel3::default();
        renew_table3(5, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
        check(5, m.cntsum, &m.freqs, &m.cnts, &m.dectab);
        let mut m = SxyModel3::default();
        renew_table3(16, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
        check(16, m.cntsum, &m.freqs, &m.cnts, &m.dectab);
        let mut m = MVModel3::default();
        renew_table3(512, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
        check(512, m.cntsum, &m.freqs, &m.cnts, &m.dectab);
        let mut m = OpModel3::default();
        renew_table3(6, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
        check(6, m.cntsum, &m.freqs, &m.cnts, &m.dectab);
    }

    /// A type-7 pixel model keeps `cntsum`, the cumulative table and the
    /// bucket table mutually consistent.
    #[test]
    fn pixel_model_type7_partition() {
        let mut m = PixelModel3::default();
        // First occurrence appends the symbol; the second promotes to type 7.
        assert_eq!(decode_static3(&mut m, 42), 0);
        assert_eq!(decode_static3(&mut m, 42), 0);
        assert_eq!(m.type_, 7);
        assert_eq!(
            m.cnts.iter().map(|&c| u32::from(c)).sum::<u32>(),
            m.cntsum
        );
        let mut acc = 0u32;
        for i in 0..256 {
            assert_eq!(u32::from(m.freqs1[i]), acc);
            acc += u32::from(m.freqs[i]);
        }
        for (bucket, &sym) in m.dectab.iter().enumerate() {
            let lo = (bucket as u32) << 7;
            let sym = sym as usize;
            assert!(u32::from(m.freqs1[sym]) <= lo);
            assert!(lo < u32::from(m.freqs1[sym]) + u32::from(m.freqs[sym]));
        }
    }

    /// Uniform-model symbol search resolves the code to the right bucket.
    #[test]
    fn decode_value3_uniform_search() {
        for (probe, want) in [(0u32, 0u32), (0x7FF, 127), (0x800, 128), (0xFFF, 255)] {
            let mut m = RunModel3::default();
            renew_table3(256, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
            let mut rc = RangeCoder::default();
            let mut gb = GetByteContext::init(&[0u8; 16]);
            rc.code = probe;
            let mut v = 0;
            assert_eq!(m.decode(&mut rc, &mut gb, 255, &mut v), 0, "probe {probe:#x}");
            assert_eq!(v, want, "probe {probe:#x}");
        }
    }

    /// `av_qsort_u8` sorts exactly like the C `AV_QSORT` (verified against
    /// the gcc oracle transcript) and is a valid sort for all lengths.
    #[test]
    fn av_qsort_u8_sorts() {
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            state
        };
        for n in 0..300usize {
            for _ in 0..8 {
                let mut v: Vec<u8> = (0..n).map(|_| next() as u8).collect();
                let mut want = v.clone();
                want.sort_unstable();
                av_qsort_u8(&mut v);
                assert_eq!(v, want, "n={n}");
            }
        }
        // exhaustive-ish small alphabets (exercises equal-element paths)
        for n in 0..9usize {
            let mut v = vec![0u8; n];
            loop {
                let mut want = v.clone();
                want.sort_unstable();
                av_qsort_u8(&mut v);
                assert_eq!(v, want, "n={n} v={v:?}");
                // advance odometer base 3
                let mut i = 0;
                loop {
                    if i >= n {
                        break;
                    }
                    v[i] += 1;
                    if v[i] < 3 {
                        break;
                    }
                    v[i] = 0;
                    i += 1;
                }
                if i >= n {
                    break;
                }
            }
        }
    }

    /// `decode_run_i` type 0 writes a run of `clr` left-to-right,
    /// top-to-bottom, wrapping at `width`.
    #[test]
    fn decode_run_i_type0() {
        let width = 3;
        let height = 3;
        let linesize = 3;
        let mut dst = vec![0u32; (linesize * height) as usize];
        let mut x = 0i32;
        let mut y = 0i32;
        let mut lx = 0u32;
        let mut ly = 0u32;
        let mut cx = 0i32;
        let mut cx1 = 0i32;
        let clr = 0x00_11_22u32;
        let ret = decode_run_i(
            width, height, 24, 0, 5, &mut x, &mut y, clr, &mut dst, linesize,
            &mut lx, &mut ly, 0, -linesize - 1, &mut cx, &mut cx1,
        );
        assert_eq!(ret, 0);
        assert_eq!(dst, vec![clr, clr, clr, clr, clr, 0, 0, 0, 0]);
        assert_eq!((x, y), (2, 1));
        assert_eq!((lx, ly), (1, 1));
        // cx/cx1 from clr: (clr & 0xFC00) >> 4 , (clr & 0xFFFFFF) >> 18
        assert_eq!(cx1, ((clr & 0xFC00) >> 4) as i32);
        assert_eq!(cx, ((clr & 0xFFFFFF) >> 18) as i32);
    }

    /// `decode_run_i` type 1 copies the previous pixel; type 2 copies the
    /// pixel above.
    #[test]
    fn decode_run_i_types12() {
        let width = 4;
        let height = 3;
        let linesize = 4;
        let mut dst = vec![0u32; (linesize * height) as usize];
        dst[0] = 0xA;
        dst[1] = 0xB;
        dst[4] = 0xC;
        let mut x = 2i32;
        let mut y = 1i32;
        let mut lx = 1u32;
        let mut ly = 0u32;
        let mut cx = 0i32;
        let mut cx1 = 0i32;
        // type 1 from (2,1), lx=1, ly=0: first copy reads dst[1] = 0xB and
        // writes dst[6]; second copy reads the just-written dst[6].
        let ret = decode_run_i(
            width, height, 24, 1, 2, &mut x, &mut y, 0, &mut dst, linesize,
            &mut lx, &mut ly, 0, -linesize - 1, &mut cx, &mut cx1,
        );
        assert_eq!(ret, 0);
        assert_eq!(dst[6], 0xB);
        assert_eq!(dst[7], 0xB);
        assert_eq!((x, y), (0, 2));
        assert_eq!((lx, ly), (3, 1));
        // type 2 from (0,2): copies dst[(2*4+0) - 4 - 1 + 1] = dst[4] = 0xC
        let mut x = 0i32;
        let mut y = 2i32;
        let ret = decode_run_i(
            width, height, 24, 2, 1, &mut x, &mut y, 0, &mut dst, linesize,
            &mut lx, &mut ly, 0, -linesize - 1, &mut cx, &mut cx1,
        );
        assert_eq!(ret, 0);
        assert_eq!(dst[8], 0xC);
    }

    /// `decode_run_i` type 5 (left + above predictor) and the 16bpp
    /// context derivation.
    #[test]
    fn decode_run_i_type5_bpc16() {
        let width = 4;
        let height = 3;
        let linesize = 4;
        let mut dst = vec![0u32; (linesize * height) as usize];
        dst[0] = 0x0000_1111;
        dst[4] = 0x0000_2222;
        let mut x = 1i32;
        let mut y = 1i32;
        let mut lx = 0u32;
        let mut ly = 0u32;
        let mut cx = 0i32;
        let mut cx1 = 0i32;
        // type 5 at (1,1): dst[(1*4+1) - 4 - 1] = dst[0] = 0x1111
        let ret = decode_run_i(
            width, height, 16, 5, 1, &mut x, &mut y, 0, &mut dst, linesize,
            &mut lx, &mut ly, 0, -linesize - 1, &mut cx, &mut cx1,
        );
        assert_eq!(ret, 0);
        assert_eq!(dst[5], 0x0000_1111);
        let clr = 0x0000_1111;
        assert_eq!(cx1, ((clr & 0x3F00) >> 2) as i32);
        assert_eq!(cx, ((clr & 0x3FFFFF) >> 16) as i32);
    }

    /// `decode_run_p` type 3 copies from the previous frame plane and
    /// wraps at the block edge.
    #[test]
    fn decode_run_p_type3() {
        let width = 4;
        let height = 3;
        let linesize = 4;
        let mut dst = vec![0u32; (linesize * height) as usize];
        let prev = vec![0xDEAD_BEEFu32; (linesize * height) as usize];
        let mut bx = 1u32;
        let mut by = 1u32;
        let mut cx = 0i32;
        let mut cx1 = 0i32;
        let ret = decode_run_p(
            width, height, 24, 3, 4, 0, 0, 0, &mut dst, &prev, linesize,
            linesize, &mut bx, &mut by, 0, 0, 4, &mut cx, &mut cx1,
        );
        assert_eq!(ret, 0);
        assert_eq!(dst[5], 0xDEAD_BEEF);
        assert_eq!(dst[6], 0xDEAD_BEEF);
        assert_eq!(dst[7], 0xDEAD_BEEF);
        assert_eq!(dst[8], 0xDEAD_BEEF);
        // wrapped to the next row start (x*16+sx2 = 4 >= width)
        assert_eq!((bx, by), (1, 2));
    }

    /// `decompress_i3` on truncated / degenerate packets must not panic.
    #[test]
    fn decompress_i3_error_paths() {
        // Empty packet: skip(1) clamps, init_rangecoder3 reads 0, the first
        // unit decode reads byte 0 -> run model decodes something; must not panic.
        let mut s = Scpr3Context::new(4, 4, 4, 24);
        let mut dst = vec![0u32; 16];
        let pkt: [u8; 0] = [];
        let mut gb = GetByteContext::init(&pkt);
        let _ = decompress_i3(&mut s, &mut gb, &mut dst, 4);
        // type byte 0x22 + 4 bytes + zeros
        let pkt = [0x22u8, 0, 0, 0, 0, 0, 0, 0];
        let mut s = Scpr3Context::new(4, 4, 4, 24);
        let mut dst = vec![0u32; 16];
        let mut gb = GetByteContext::init(&pkt);
        let _ = decompress_i3(&mut s, &mut gb, &mut dst, 4);
        // 1x1 frame with a single zero byte: run decodes 0 -> INVALIDDATA.
        let mut s = Scpr3Context::new(1, 1, 1, 24);
        let mut dst = vec![0u32; 1];
        let pkt = [0x22u8, 0];
        let mut gb = GetByteContext::init(&pkt);
        let _ = decompress_i3(&mut s, &mut gb, &mut dst, 1);
    }

    /// `decompress_p3` returns 1 (skip) when the first byte is zero.
    #[test]
    fn decompress_p3_skip() {
        let mut s = Scpr3Context::new(4, 4, 4, 24);
        let mut dst = vec![0u32; 16];
        let prev = vec![0u32; 16];
        let pkt = [0u8; 8];
        let mut gb = GetByteContext::init(&pkt);
        let ret = decompress_p3(&mut s, &mut gb, &mut dst, 4, &prev, 4);
        assert_eq!(ret, 1);
    }

    /// `decompress_p3` on a truncated non-skip packet must not panic.
    #[test]
    fn decompress_p3_error_paths() {
        let mut s = Scpr3Context::new(4, 4, 4, 24);
        let mut dst = vec![0u32; 16];
        let prev = vec![0u32; 16];
        let pkt = [1u8, 0, 0, 0, 0];
        let mut gb = GetByteContext::init(&pkt);
        let _ = decompress_p3(&mut s, &mut gb, &mut dst, 4, &prev, 4);
        let pkt = [1u8];
        let mut s = Scpr3Context::new(4, 4, 4, 24);
        let mut gb = GetByteContext::init(&pkt);
        let _ = decompress_p3(&mut s, &mut gb, &mut dst, 4, &prev, 4);
    }
}
