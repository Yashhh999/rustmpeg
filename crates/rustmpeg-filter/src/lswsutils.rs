//! `libavfilter/lswsutils.c` (FFmpeg release/9.1) — miscellaneous
//! utilities which make use of libswscale.
//!
//! Upstream the file carries a single function, [`ff_scale_image`], which
//! allocates a destination image with `av_image_alloc(..., 16)` and
//! scales/converts into it with `sws_getContext(..., flags = 0, ...)` +
//! `sws_scale()`.  It is the workhorse behind e.g. `vf_removelogo`'s mask
//! loader (any format -> GRAY8) and `avf_showcqt`'s axis images.
//!
//! # Rust model
//!
//! * The C out-params `dst_data[4]`/`dst_linesize[4]` become the returned
//!   [`ImageBuf`]: one owned `Vec<u8>` per plane (empty for unused planes)
//!   plus the aligned linesizes.  [`av_image_alloc`] is ported alongside
//!   (public, since the allocation layout is part of the contract): one
//!   block of `align + sum(plane sizes)`, planes consecutive, every
//!   linesize `FFALIGN`ed to `align`, and a 256*4-byte palette plane right
//!   after plane 0 for `PAL*` formats.
//! * `sws_getContext(src_w, src_h, src_fmt, dst_w, dst_h, dst_fmt, 0,
//!   NULL, NULL, NULL)` maps to [`Sws::init`] with `flags = 0` and
//!   `param = [SWS_PARAM_DEFAULT; 2]` — the AVOption defaults the C
//!   context carries (`param == NULL` leaves `scaler_params` at the
//!   `SWS_PARAM_DEFAULT` sentinel; flags 0 selects SWS_BICUBIC).
//! * `sws_scale()`'s return value is ignored upstream, so a failed
//!   conversion leaves the destination as allocated (zeroed here; C leaves
//!   it uninitialized).  The `check_image_pointers()` guard is ported
//!   verbatim: NULL plane pointers, zero linesizes or
//!   `|linesize| * height > INT_MAX` skip the conversion entirely.
//! * `void *log_ctx` becomes `Option<&OptObject>` and is only used for the
//!   single `av_log` on the sws-context creation failure path.
//!
//! # Deviations / limits
//!
//! * `AV_PIX_FMT_NONE` (or any format without a descriptor): upstream 9.1
//!   *aborts* inside `sws_getContext` (`sws_setColorspaceDetails` ->
//!   `isYUV` -> `av_assert0(desc)`); it does not return NULL.  The Rust
//!   port returns `AVERROR(EINVAL)` (-22) instead — the value the C error
//!   path expects — rather than panicking.
//! * Negative linesizes (vertically flipped sources) are normalized: the
//!   caller passes the whole plane buffer in memory order and row `y` is
//!   read from offset `(plane_height - 1 - y) * |linesize|`; the port
//!   copies the rows into a tight positive-stride buffer before handing
//!   them to the scaler (the `AVFrame` model cannot address rows
//!   backwards).
//! * [`av_image_alloc`]'s C return value (sum of the plane sizes) is
//!   derivable as `sum(data[p].len())` and is not stored.
//! * The destination row padding (linesize > visible width) is zeroed
//!   here; upstream leaves it uninitialized (it is never part of the
//!   pixel data).
//! * `av_malloc` failure (ENOMEM) is not modeled: allocations are
//!   infallible `Vec`s.
//!
//! # Oracle
//!
//! `tests/oracle_filter_lswsutils.rs` replays a gcc-compiled
//! (`-O2 -fwrapv`) harness that compiles the **verbatim** release/9.1
//! `lswsutils.c` against the static FFmpeg 9.1 build
//! (`/home/vscode/ffmpeg9-inst`) and drives `ff_scale_image()` over 353
//! deterministic cases (format matrix, up/down/odd/tiny scaling, seven
//! fill patterns including a float-friendly one, negative-stride sources,
//! error paths), comparing `ret`, the destination linesizes and every
//! visible destination byte.

use rustmpeg_swscale::scale::SWS_PARAM_DEFAULT;
use rustmpeg_swscale::sws::Sws;
use rustmpeg_util::imgutils::{self, ffalign};
use rustmpeg_util::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use rustmpeg_util::pixfmt::{
    av_pix_fmt_name, AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_GRAY8,
    AV_PIX_FMT_NONE,
};
use rustmpeg_util::{av_log, OptObject, AVBuffer, AVFrame, AV_LOG_ERROR};

/// `AV_PIX_FMT_RGB8` (20) — no `pub const` in `rustmpeg_util::pixfmt`.
const AV_PIX_FMT_RGB8: i32 = 20;
/// `AV_PIX_FMT_BGR8` (17).
const AV_PIX_FMT_BGR8: i32 = 17;
/// `AV_PIX_FMT_RGB4_BYTE` (22).
const AV_PIX_FMT_RGB4_BYTE: i32 = 22;
/// `AV_PIX_FMT_BGR4_BYTE` (19).
const AV_PIX_FMT_BGR4_BYTE: i32 = 19;

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = -22;

/// `av_image_alloc()` / `ff_scale_image()` destination image: the C
/// `dst_data[4]` / `dst_linesize[4]` out-params.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageBuf {
    /// Per-plane bytes.  Plane `p` holds the C usable plane size
    /// (`linesize[p] * plane_height`); unused planes are empty (the C
    /// `dst_data[p] == NULL`).
    pub data: [Vec<u8>; 4],
    /// Per-plane linesizes, `FFALIGN`ed to the allocation alignment (16
    /// for [`ff_scale_image`]); 0 for unused planes.
    pub linesize: [i32; 4],
}

impl ImageBuf {
    /// Sum of the per-plane sizes — `av_image_alloc()`'s C return value.
    #[must_use]
    pub fn total_size(&self) -> i32 {
        self.data.iter().map(|p| p.len() as i32).sum()
    }
}

/// `AV_CEIL_RSHIFT(a, sh)` = `(a + (1<<sh) - 1) >> sh`.
#[inline]
fn ceil_rshift(a: i64, sh: i32) -> i64 {
    if sh == 0 {
        a
    } else {
        (a + (1i64 << sh) - 1) >> sh
    }
}

/// `av_image_check_size2()` (imgutils.c) with `max_pixels = INT64_MAX` and
/// `pix_fmt = AV_PIX_FMT_NONE`, i.e. `av_image_check_size()`.  The C builds
/// an `ImgUtils` log context; the crate's `av_log` does not walk parent
/// contexts, so the message is logged without it.
fn av_image_check_size(w: u32, h: u32) -> i32 {
    let mut stride: i64 = match imgutils::av_image_get_linesize(AV_PIX_FMT_NONE, w as i32, 0) {
        Ok(s) => i64::from(s),
        Err(_) => 0,
    };
    if stride <= 0 {
        stride = 8 * i64::from(w);
    }
    stride += 128 * 8;

    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i64::from(i32::MAX)
        || stride * (i64::from(h) + 128) >= i64::from(i32::MAX)
    {
        av_log(None, AV_LOG_ERROR, &format!("Picture size {w}x{h} is invalid\n"));
        return EINVAL;
    }
    0
}

/// `av_image_fill_plane_sizes()` (imgutils.c) — literal port using the
/// component -> plane map (`desc->comp[i].plane`), not the `max_step`
/// approximation.  Returns the four plane sizes in bytes.
fn av_image_fill_plane_sizes(
    pix_fmt: i32,
    height: i32,
    linesizes: &[i32; 4],
) -> Result<[i64; 4], i32> {
    let desc = av_pix_fmt_desc_get(pix_fmt).ok_or(EINVAL)?;
    if desc.flags & AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return Err(EINVAL);
    }
    if height <= 0 {
        // C divides by `height` here; unreachable via av_image_alloc()
        // (av_image_check_size() rejects h == 0 first).
        return Err(EINVAL);
    }
    let mut sizes = [0i64; 4];
    if i64::from(linesizes[0]) > i64::MAX / i64::from(height) {
        return Err(EINVAL);
    }
    sizes[0] = i64::from(linesizes[0]) * i64::from(height);

    if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
        sizes[1] = 256 * 4; /* palette is stored here as 256 32 bits words */
        return Ok(sizes);
    }

    let mut has_plane = [false; 4];
    for i in 0..4 {
        has_plane[desc.comp[i].plane as usize] = true;
    }
    for i in 1..4 {
        if !has_plane[i] {
            break;
        }
        let s = if i == 1 || i == 2 { desc.log2_chroma_h } else { 0 };
        let h = ceil_rshift(i64::from(height), s);
        if i64::from(linesizes[i]) > i64::MAX / h {
            return Err(EINVAL);
        }
        sizes[i] = h * i64::from(linesizes[i]);
    }
    Ok(sizes)
}

/// `av_image_fill_pointers()` (imgutils.c): plane offsets into one block.
/// Returns the per-plane offsets plus the C return value (sum of the plane
/// sizes, checked against `INT_MAX`).
fn av_image_fill_pointers(
    pix_fmt: i32,
    height: i32,
    linesizes: &[i32; 4],
) -> Result<([usize; 4], i32), i32> {
    let sizes = av_image_fill_plane_sizes(pix_fmt, height, linesizes)?;
    let mut ret: i32 = 0;
    for &s in sizes.iter() {
        if s > i64::from(i32::MAX) - i64::from(ret) {
            return Err(EINVAL);
        }
        ret += s as i32;
    }
    let mut offsets = [0usize; 4];
    for i in 1..4 {
        if sizes[i] == 0 {
            break;
        }
        offsets[i] = offsets[i - 1] + sizes[i - 1] as usize;
    }
    Ok((offsets, ret))
}

/// `avpriv_set_systematic_pal2()` (imgutils.c): fill 256 native-endian
/// RGBA words for the pseudo-paletted formats.
fn avpriv_set_systematic_pal2(pal: &mut [u8], pix_fmt: i32) -> i32 {
    for i in 0..256usize {
        let (r, g, b);
        if pix_fmt == AV_PIX_FMT_RGB8 {
            r = (i >> 5) * 36;
            g = ((i >> 2) & 7) * 36;
            b = (i & 3) * 85;
        } else if pix_fmt == AV_PIX_FMT_BGR8 {
            b = (i >> 6) * 85;
            g = ((i >> 3) & 7) * 36;
            r = (i & 7) * 36;
        } else if pix_fmt == AV_PIX_FMT_RGB4_BYTE {
            r = (i >> 3) * 255;
            g = ((i >> 1) & 3) * 85;
            b = (i & 1) * 255;
        } else if pix_fmt == AV_PIX_FMT_BGR4_BYTE {
            b = (i >> 3) * 255;
            g = ((i >> 1) & 3) * 85;
            r = (i & 1) * 255;
        } else if pix_fmt == AV_PIX_FMT_GRAY8 {
            r = i;
            g = i;
            b = i;
        } else {
            return EINVAL;
        }
        let word: u32 =
            b as u32 + ((g as u32) << 8) + ((r as u32) << 16) + (0xFFu32 << 24);
        pal[i * 4..i * 4 + 4].copy_from_slice(&word.to_ne_bytes());
    }
    0
}

/// `av_image_alloc()` (imgutils.c): allocate an image with per-plane
/// linesizes aligned to `align` (one block upstream; split per plane here).
///
/// The layout is bit-exact with C: linesizes are computed for
/// `FFALIGN(w, 8)` when `align > 7`, then each is `FFALIGN`ed to `align`;
/// plane sizes follow `av_image_fill_plane_sizes()`; `PAL*` formats get a
/// 256*4-byte palette plane after plane 0 (systematic palette for the
/// pseudo-paletted formats, zero padding before it).
pub fn av_image_alloc(w: i32, h: i32, pix_fmt: i32, align: i32) -> Result<ImageBuf, i32> {
    let desc = av_pix_fmt_desc_get(pix_fmt).ok_or(EINVAL)?;

    if av_image_check_size(w as u32, h as u32) < 0 {
        return Err(EINVAL);
    }
    let mut linesizes = imgutils::av_image_fill_linesizes(
        pix_fmt,
        if align > 7 { ffalign(i64::from(w), 8) as i32 } else { w },
    )
    .map_err(|e| e.0)?;

    for ls in linesizes.iter_mut() {
        *ls = ffalign(i64::from(*ls), i64::from(align)) as i32;
    }

    let sizes = av_image_fill_plane_sizes(pix_fmt, h, &linesizes)?;
    let mut total_size: u64 = align as u64;
    for &s in sizes.iter() {
        if total_size > u64::MAX - s as u64 {
            return Err(EINVAL);
        }
        total_size += s as u64;
    }
    // av_malloc(total_size): one block, plane p at offsets[p].  The `align`
    // slack sits past the last plane; the per-plane Vecs below hold the
    // usable sizes only.
    let mut buf = vec![0u8; total_size as usize];
    let (offsets, _) = av_image_fill_pointers(pix_fmt, h, &linesizes)?;

    if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
        avpriv_set_systematic_pal2(&mut buf[offsets[1]..offsets[1] + 256 * 4], pix_fmt);
        if align < 4 {
            av_log(
                None,
                AV_LOG_ERROR,
                "Formats with a palette require a minimum alignment of 4\n",
            );
            return Err(EINVAL);
        }
    }
    if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 && offsets[1] > 0 {
        // zero-initialize the padding before the palette (dead branch
        // upstream: offsets[1] == linesizes[0] * h exactly; ported as-is)
        let plane0_end = i64::from(linesizes[0]) * i64::from(h);
        if offsets[1] as i64 > plane0_end {
            buf[plane0_end as usize..offsets[1]].fill(0);
        }
    }

    let mut data: [Vec<u8>; 4] = Default::default();
    for p in 0..4 {
        if sizes[p] > 0 {
            let start = offsets[p];
            let end = start + sizes[p] as usize;
            data[p] = buf[start..end].to_vec();
        }
    }
    Ok(ImageBuf {
        data,
        linesize: linesizes,
    })
}

/// `check_image_pointers()` (swscale.c): the source-plane guard
/// `sws_scale()` runs before touching the destination.
fn check_image_pointers(
    data: [&[u8]; 4],
    linesizes: [i32; 4],
    pix_fmt: i32,
    h: i32,
) -> bool {
    let desc = match av_pix_fmt_desc_get(pix_fmt) {
        Some(d) => d,
        None => return false, // av_assert2(desc)
    };
    for i in 0..4 {
        let plane = desc.comp[i].plane as usize;
        if data[plane].is_empty()
            || linesizes[plane] == 0
            || i64::from(linesizes[plane]).abs() * i64::from(h) > i64::from(i32::MAX)
        {
            return false;
        }
    }
    true
}

/// Plane height for the `av_image_fill_plane_sizes()` chroma rule: planes
/// 1/2 are vertically subsampled, everything else is full height.
fn plane_height(desc: Option<&PixDesc>, h: i32, p: usize) -> usize {
    let desc = match desc {
        Some(d) => d,
        None => return h.max(0) as usize,
    };
    let s = if p == 1 || p == 2 { desc.log2_chroma_h } else { 0 };
    ceil_rshift(i64::from(h), s) as usize
}

/// Visible bytes per row of plane `p` (`av_image_get_linesize`).
fn plane_row_bytes(pix_fmt: i32, w: i32, p: usize) -> usize {
    imgutils::av_image_get_linesize(pix_fmt, w, p)
        .map(|r| r.max(0) as usize)
        .unwrap_or(0)
}

/// Build the source `AVFrame` for [`Sws::convert`] from the C-style
/// plane arrays.  Positive linesizes are wrapped with one
/// `AVBuffer::from_bytes` copy per plane; negative linesizes are
/// normalized to a tight positive-stride buffer (see the module docs).
fn source_frame(
    src_data: [&[u8]; 4],
    src_linesize: [i32; 4],
    src_w: i32,
    src_h: i32,
    src_pix_fmt: i32,
) -> AVFrame {
    let desc = av_pix_fmt_desc_get(src_pix_fmt);
    let mut frame = AVFrame::new();
    frame.width = src_w;
    frame.height = src_h;
    frame.format = src_pix_fmt;
    for p in 0..4 {
        // PAL* formats: plane 1 is the 256-entry palette blob.  Its C
        // linesize is 0 (av_image_fill_linesizes gives max_step 0 for it)
        // but the bytes must still reach the scaler, which reads the
        // palette through data[1] directly.
        let is_palette =
            p == 1 && desc.is_some_and(|d| d.flags & AV_PIX_FMT_FLAG_PALETTE != 0);
        if src_data[p].is_empty() {
            continue;
        }
        if is_palette {
            frame.buf[p] = Some(AVBuffer::from_bytes(src_data[p]));
            frame.linesize[p] = src_linesize[p];
            continue;
        }
        let ls = src_linesize[p];
        if ls == 0 {
            continue;
        }
        if ls > 0 {
            frame.buf[p] = Some(AVBuffer::from_bytes(src_data[p]));
            frame.linesize[p] = ls;
        } else {
            // C: data[p] points at row 0 and row y lives at
            // data[p] + y * linesize[p]; with a negative linesize the rows
            // run backwards through memory, so the caller's slice covers
            // the whole plane and row y is at (ph - 1 - y) * |linesize|.
            let ph = plane_height(desc, src_h, p);
            let row = plane_row_bytes(src_pix_fmt, src_w, p);
            let abs_ls = ls.unsigned_abs() as usize;
            let mut norm = vec![0u8; abs_ls * ph];
            for y in 0..ph {
                let s = (ph - 1 - y) * abs_ls;
                let e = s + row;
                if e > src_data[p].len() {
                    break;
                }
                norm[y * abs_ls..y * abs_ls + row].copy_from_slice(&src_data[p][s..e]);
            }
            frame.buf[p] = Some(AVBuffer::from_bytes(&norm));
            frame.linesize[p] = abs_ls as i32;
        }
    }
    frame
}

/// Copy the visible pixels of the scaler's tight-stride output frame into
/// the aligned destination planes.  Row padding is left zeroed.
fn repack_destination(dst_fmt: i32, dst_w: i32, dst_h: i32, out: &AVFrame, dst: &mut ImageBuf) {
    let desc = av_pix_fmt_desc_get(dst_fmt);
    for p in 0..4 {
        if dst.data[p].is_empty() {
            continue;
        }
        let src_plane = out.plane(p);
        let row = plane_row_bytes(dst_fmt, dst_w, p);
        if row == 0 {
            // palette plane (PAL*): one blob, no row structure
            let n = dst.data[p].len().min(src_plane.len());
            dst.data[p][..n].copy_from_slice(&src_plane[..n]);
            continue;
        }
        let ph = plane_height(desc, dst_h, p);
        let src_stride = out.linesize[p].max(0) as usize;
        let dst_stride = dst.linesize[p] as usize;
        for y in 0..ph {
            let s = y * src_stride;
            let e = s + row;
            if e > src_plane.len() {
                break;
            }
            let d = y * dst_stride;
            dst.data[p][d..d + row].copy_from_slice(&src_plane[s..e]);
        }
    }
}

/// `ff_scale_image()` (lswsutils.c): scale/convert `src` into a freshly
/// allocated destination image.
///
/// Mirrors the C control flow exactly:
/// 1. `sws_getContext(..., 0, NULL, NULL, NULL)`; on failure log
///    `"Impossible to create scale context ..."` and return
///    `AVERROR(EINVAL)`.
/// 2. `av_image_alloc(dst_data, dst_linesize, dst_w, dst_h, dst_pix_fmt,
///    16)`; on failure return its error.
/// 3. `sws_scale(...)` (return value ignored upstream) and return 0.
///
/// # Arguments
///
/// * `dst_w`, `dst_h`, `dst_pix_fmt` — destination geometry/format.
/// * `src_data` — per-plane source bytes; an empty slice is the C NULL
///   plane pointer.  With a negative `src_linesize[p]` the slice must be
///   the whole plane buffer in memory order (row `y` at
///   `(plane_height - 1 - y) * |linesize|`).
/// * `src_linesize` — per-plane source linesizes.
/// * `src_w`, `src_h`, `src_pix_fmt` — source geometry/format.
/// * `log_ctx` — C `void *log_ctx`, used only for the failure log.
pub fn ff_scale_image(
    dst_w: i32,
    dst_h: i32,
    dst_pix_fmt: i32,
    src_data: [&[u8]; 4],
    src_linesize: [i32; 4],
    src_w: i32,
    src_h: i32,
    src_pix_fmt: i32,
    log_ctx: Option<&OptObject>,
) -> Result<ImageBuf, i32> {
    // sws_getContext(src_w, src_h, src_pix_fmt, dst_w, dst_h, dst_pix_fmt,
    //                0, NULL, NULL, NULL)
    let sws = match Sws::init(
        src_w,
        src_h,
        src_pix_fmt,
        dst_w,
        dst_h,
        dst_pix_fmt,
        0,
        [f64::from(SWS_PARAM_DEFAULT); 2],
    ) {
        Ok(s) => s,
        Err(_) => {
            av_log(
                log_ctx,
                AV_LOG_ERROR,
                &format!(
                    "Impossible to create scale context for the conversion \
                     fmt:{} s:{}x{} -> fmt:{} s:{}x{}\n",
                    av_pix_fmt_name(src_pix_fmt).unwrap_or("(null)"),
                    src_w,
                    src_h,
                    av_pix_fmt_name(dst_pix_fmt).unwrap_or("(null)"),
                    dst_w,
                    dst_h
                ),
            );
            return Err(EINVAL);
        }
    };

    // av_image_alloc(dst_data, dst_linesize, dst_w, dst_h, dst_pix_fmt, 16)
    let mut dst = av_image_alloc(dst_w, dst_h, dst_pix_fmt, 16)?;

    // sws_scale(sws_ctx, src_data, src_linesize, 0, src_h, dst_data,
    //           dst_linesize) — return value ignored upstream.
    if check_image_pointers(src_data, src_linesize, src_pix_fmt, src_h) {
        let src = source_frame(src_data, src_linesize, src_w, src_h, src_pix_fmt);
        if let Ok(out) = sws.convert(&src) {
            repack_destination(dst_pix_fmt, dst_w, dst_h, &out, &mut dst);
        }
    }

    Ok(dst)
}
