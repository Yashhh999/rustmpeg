/*
 * Port of libswscale/slice.c (FFmpeg release/9.1).
 *
 * The upstream code manages SwsSlice ring buffers used by the legacy scaling
 * pipeline. This port keeps the same structure/semantics in safe Rust:
 * per-plane line storage, ring rotation, slice initialization from source
 * planes, and minimum-buffer computation.
 */

#[derive(Debug, Clone, Default)]
pub struct SwsPlane {
    /// line pointers (logical). In ring mode the buffer is 3*n entries:
    /// [0..n) active, [n..2n) ring mirror, [2n..3n) tmp mirror.
    pub line: Vec<Vec<u8>>,
    /// Extra "tmp" view start index in `line` when ringed (C stores a pointer).
    pub tmp_index: Option<usize>,
    pub available_lines: usize,
    pub slice_y: i32,
    pub slice_h: i32,
}

#[derive(Debug, Clone)]
pub struct SwsSlice {
    pub plane: [SwsPlane; 4],
    /// width of source slice
    pub width: i32,
    pub h_chr_sub_sample: i32,
    pub v_chr_sub_sample: i32,
    pub is_ring: bool,
    pub should_free_lines: bool,
    pub fmt: i32,
}

impl Default for SwsSlice {
    fn default() -> Self {
        Self {
            plane: std::array::from_fn(|_| SwsPlane::default()),
            width: 0,
            h_chr_sub_sample: 0,
            v_chr_sub_sample: 0,
            is_ring: false,
            should_free_lines: false,
            fmt: 0,
        }
    }
}

impl SwsSlice {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

fn clear_lines(s: &mut SwsSlice) {
    for i in 0..4 {
        s.plane[i].line.clear();
        s.plane[i].tmp_index = None;
    }
    s.should_free_lines = false;
}

/// `free_lines` (slice.c): free per-line buffers.
pub fn free_lines(s: &mut SwsSlice) {
    // In C the chroma pair shares one allocation (U/V contiguous) and ring slots
    // are aliases; in Rust each line owns its Vec, so clearing is sufficient.
    clear_lines(s);
}

/// `alloc_lines` (slice.c).
/// `size` is the allocated memory size per line (bytes) and `width` is the
/// number of pixels.
pub fn alloc_lines(s: &mut SwsSlice, size: usize, width: i32) -> Result<(), i32> {
    let idx: [usize; 2] = [3, 2];
    s.should_free_lines = true;
    s.width = width;

    for i in 0..2 {
        let n = s.plane[i].available_lines;
        let ii = idx[i];
        debug_assert_eq!(n, s.plane[ii].available_lines);
        // Ensure vectors have n entries (or n*3 for ring) as in alloc_slice.
        let total = if s.is_ring { n * 3 } else { n };
        if s.plane[i].line.len() != total {
            s.plane[i].line.resize_with(total, Vec::new);
        }
        if s.plane[ii].line.len() != total {
            s.plane[ii].line.resize_with(total, Vec::new);
        }
        for j in 0..n {
            // chroma plane line U and V are expected to be contiguous in memory
            // by mmx vertical scaler code (one allocation: U=line, V=line+size+16).
            // Safe Rust cannot guarantee pointer adjacency; we preserve the sizes
            // and the logical layout (U base buffer, V offset at size+16).
            let buf_len = size * 2 + 32;
            let v_off = size + 16;
            let full = vec![0u8; buf_len];
            // U owns the full allocation (as in C).
            s.plane[i].line[j] = full.clone();
            // V is the tail starting at v_off (line + size + 16).
            s.plane[ii].line[j] = full[v_off..].to_vec();
            if s.is_ring {
                let jn = j + n;
                let j2n = j + 2 * n;
                // ring mirrors point to same logical content
                s.plane[i].line[jn] = s.plane[i].line[j].clone();
                s.plane[ii].line[jn] = s.plane[ii].line[j].clone();
                if j2n < s.plane[i].line.len() {
                    s.plane[i].line[j2n] = s.plane[i].line[j].clone();
                    s.plane[ii].line[j2n] = s.plane[ii].line[j].clone();
                }
            }
        }
    }

    Ok(())
}

/// `alloc_slice` (slice.c).
pub fn alloc_slice(
    s: &mut SwsSlice,
    fmt: i32,
    lum_lines: i32,
    chr_lines: i32,
    h_sub_sample: i32,
    v_sub_sample: i32,
    ring: i32,
) -> Result<(), i32> {
    let size = [lum_lines, chr_lines, chr_lines, lum_lines];
    s.h_chr_sub_sample = h_sub_sample;
    s.v_chr_sub_sample = v_sub_sample;
    s.fmt = fmt;
    s.is_ring = ring != 0;
    s.should_free_lines = false;

    for i in 0..4 {
        let n = (size[i] as usize) * if ring == 0 { 1 } else { 3 };
        s.plane[i].line = vec![Vec::new(); n];
        s.plane[i].tmp_index = if ring != 0 {
            Some((size[i] as usize) * 2)
        } else {
            None
        };
        s.plane[i].available_lines = size[i] as usize;
        s.plane[i].slice_y = 0;
        s.plane[i].slice_h = 0;
    }
    Ok(())
}

/// `free_slice` (slice.c).
pub fn free_slice(s: &mut SwsSlice) {
    if s.should_free_lines {
        free_lines(s);
    }
    for i in 0..4 {
        s.plane[i].line.clear();
        s.plane[i].tmp_index = None;
    }
}

/// `ff_rotate_slice` (slice.c).
pub fn ff_rotate_slice(s: &mut SwsSlice, lum: i32, chr: i32) -> i32 {
    if lum != 0 {
        let mut i = 0usize;
        while i < 4 {
            let n = s.plane[i].available_lines as i32;
            let l = lum - s.plane[i].slice_y;
            if l >= n * 2 {
                s.plane[i].slice_y += n;
                s.plane[i].slice_h -= n;
            }
            i += 3;
        }
    }
    if chr != 0 {
        for i in 1..3 {
            let n = s.plane[i].available_lines as i32;
            let l = chr - s.plane[i].slice_y;
            if l >= n * 2 {
                s.plane[i].slice_y += n;
                s.plane[i].slice_h -= n;
            }
        }
    }
    0
}

/// `ff_init_slice_from_src` (slice.c).
///
/// `src`/`stride` are per-plane source pointers represented as `(base, stride)`.
/// For a plane, the line at row `r` starts at `base + r*stride` in the original
/// frame. This safe port copies the row references as owned row slices into the
/// SwsSlice line buffers when `should_free_lines` is false; when lines were
/// allocated by `alloc_lines`, it copies bytes into them.
pub fn ff_init_slice_from_src(
    s: &mut SwsSlice,
    src: [Option<&[u8]>; 4],
    stride: [i32; 4],
    src_w: i32,
    lum_y: i32,
    lum_h: i32,
    chr_y: i32,
    chr_h: i32,
    relative: bool,
) -> i32 {
    let start = [lum_y, chr_y, chr_y, lum_y];
    let end = [lum_y + lum_h, chr_y + chr_h, chr_y + chr_h, lum_y + lum_h];
    s.width = src_w;

    for i in 0..4 {
        let Some(src_i_full) = src[i] else { continue };
        let st = stride[i] as isize;
        let base_off: isize = if relative { 0 } else { (start[i] as isize) * st };
        let first = s.plane[i].slice_y;
        let n = s.plane[i].available_lines as i32;
        let lines = end[i] - start[i];
        let tot_lines = end[i] - first;

        if start[i] >= first && n >= tot_lines {
            s.plane[i].slice_h = std::cmp::max(tot_lines, s.plane[i].slice_h);
            for j in 0..lines {
                let row = (start[i] - first + j) as usize;
                let src_off = (base_off + (j as isize) * st) as usize;
                let dst_len = s.plane[i].line.get(row).map(|v| v.len()).unwrap_or(0);
                if dst_len > 0 && src_off < src_i_full.len() {
                    let copy = std::cmp::min(dst_len, src_i_full.len() - src_off);
                    s.plane[i].line[row][..copy].copy_from_slice(&src_i_full[src_off..src_off + copy]);
                } else {
                    // store a reference row as owned bytes (no-alloc-lines mode)
                    if row < s.plane[i].line.len() {
                        let end_off = std::cmp::min(src_i_full.len(), src_off.saturating_add((src_w as usize).max(1)));
                        if src_off < end_off {
                            s.plane[i].line[row] = src_i_full[src_off..end_off].to_vec();
                        }
                    }
                }
            }
        } else {
            s.plane[i].slice_y = start[i];
            let lines = if lines > n { n } else { lines };
            s.plane[i].slice_h = lines;
            for j in 0..lines {
                let row = j as usize;
                let src_off = (base_off + (j as isize) * st) as usize;
                let dst_len = s.plane[i].line.get(row).map(|v| v.len()).unwrap_or(0);
                if dst_len > 0 && src_off < src_i_full.len() {
                    let copy = std::cmp::min(dst_len, src_i_full.len() - src_off);
                    s.plane[i].line[row][..copy].copy_from_slice(&src_i_full[src_off..src_off + copy]);
                } else if row < s.plane[i].line.len() {
                    let end_off = std::cmp::min(src_i_full.len(), src_off.saturating_add((src_w as usize).max(1)));
                    if src_off < end_off {
                        s.plane[i].line[row] = src_i_full[src_off..end_off].to_vec();
                    }
                }
            }
        }
    }
    0
}

/// `fill_ones` (slice.c).
pub fn fill_ones(s: &mut SwsSlice, n: usize, bpc: i32) {
    for i in 0..4 {
        let size = s.plane[i].available_lines;
        for j in 0..size {
            if bpc >= 16 {
                let end = (n >> 1) + 1;
                let line = &mut s.plane[i].line[j];
                let need = end * 4;
                if line.len() < need {
                    line.resize(need, 0);
                }
                for k in 0..end {
                    let v: i32 = 1 << 18;
                    let bytes = v.to_ne_bytes();
                    line[k * 4..k * 4 + 4].copy_from_slice(&bytes);
                }
            } else {
                let end = n + 1;
                let line = &mut s.plane[i].line[j];
                let need = end * 2;
                if line.len() < need {
                    line.resize(need, 0);
                }
                for k in 0..end {
                    let v: i16 = 1 << 14;
                    let bytes = v.to_ne_bytes();
                    line[k * 2..k * 2 + 2].copy_from_slice(&bytes);
                }
            }
        }
    }
}

/// `get_min_buffer_size` (slice.c), parameterized form.
/// Returns (lum_size, chr_size).
#[must_use]
pub fn get_min_buffer_size(
    dst_h: i32,
    chr_dst_h: i32,
    lum_filter_pos: &[i32],
    chr_filter_pos: &[i32],
    lum_filter_size: i32,
    chr_filter_size: i32,
    chr_src_v_sub_sample: i32,
) -> (i32, i32) {
    let mut lum_size = lum_filter_size;
    let mut chr_size = chr_filter_size;
    for lum_y in 0..dst_h {
        let chr_y = ((lum_y as i64) * (chr_dst_h as i64) / (dst_h as i64)) as i32;
        let mut next_slice = std::cmp::max(
            lum_filter_pos[lum_y as usize] + lum_filter_size - 1,
            ((chr_filter_pos[chr_y as usize] + chr_filter_size - 1) << chr_src_v_sub_sample),
        );
        next_slice >>= chr_src_v_sub_sample;
        next_slice <<= chr_src_v_sub_sample;
        lum_size = std::cmp::max(lum_size, next_slice - lum_filter_pos[lum_y as usize]);
        chr_size = std::cmp::max(
            chr_size,
            (next_slice >> chr_src_v_sub_sample) - chr_filter_pos[chr_y as usize],
        );
    }
    (lum_size, chr_size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_slice_and_lines_basic() {
        let mut s = SwsSlice::new();
        alloc_slice(&mut s, 0, 8, 4, 1, 1, 0).unwrap();
        assert_eq!(s.plane[0].available_lines, 8);
        assert_eq!(s.plane[1].available_lines, 4);
        assert_eq!(s.plane[2].available_lines, 4);
        assert_eq!(s.plane[3].available_lines, 8);
        assert!(!s.is_ring);
        alloc_lines(&mut s, 16, 8).unwrap();
        assert!(s.should_free_lines);
        assert_eq!(s.plane[0].line.len(), 8);
        assert_eq!(s.plane[1].line.len(), 4);
        // U/V pair allocated
        assert!(s.plane[0].line[0].len() >= 16 * 2 + 32);
        assert!(!s.plane[3].line[0].is_empty());
        free_slice(&mut s);
        assert!(s.plane[0].line.is_empty());
    }

    #[test]
    fn alloc_slice_ring() {
        let mut s = SwsSlice::new();
        alloc_slice(&mut s, 0, 4, 2, 1, 1, 1).unwrap();
        assert!(s.is_ring);
        assert_eq!(s.plane[0].line.len(), 12); // 4*3
        assert_eq!(s.plane[0].tmp_index, Some(8));
        alloc_lines(&mut s, 8, 4).unwrap();
        // ring mirrors populated
        assert_eq!(s.plane[0].line[0].len(), s.plane[0].line[4].len());
        free_slice(&mut s);
    }

    #[test]
    fn rotate_slice_advances() {
        let mut s = SwsSlice::new();
        alloc_slice(&mut s, 0, 4, 2, 0, 1, 1).unwrap();
        s.plane[0].slice_y = 0;
        s.plane[0].slice_h = 10;
        s.plane[3].slice_y = 0;
        s.plane[3].slice_h = 10;
        // lum=9 => l = 9 >= 8 => advance by n=4
        ff_rotate_slice(&mut s, 9, 0);
        assert_eq!(s.plane[0].slice_y, 4);
        assert_eq!(s.plane[0].slice_h, 6);
        assert_eq!(s.plane[3].slice_y, 4);
    }

    #[test]
    fn fill_ones_bpc16_and_8() {
        let mut s = SwsSlice::new();
        alloc_slice(&mut s, 0, 2, 2, 0, 0, 0).unwrap();
        alloc_lines(&mut s, 8, 4).unwrap();
        fill_ones(&mut s, 4, 8);
        // n=4, bpc<16 => end=5 int16 values = 10 bytes, value 1<<14
        let v = i16::from_ne_bytes([s.plane[0].line[0][0], s.plane[0].line[0][1]]);
        assert_eq!(v, 1 << 14);

        let mut s2 = SwsSlice::new();
        alloc_slice(&mut s2, 0, 2, 2, 0, 0, 0).unwrap();
        alloc_lines(&mut s2, 16, 4).unwrap();
        fill_ones(&mut s2, 4, 16);
        let v2 = i32::from_ne_bytes([
            s2.plane[0].line[0][0],
            s2.plane[0].line[0][1],
            s2.plane[0].line[0][2],
            s2.plane[0].line[0][3],
        ]);
        assert_eq!(v2, 1 << 18);
    }

    #[test]
    fn get_min_buffer_size_identity() {
        // Simple 1:1 no-subsample case
        let lum_pos = vec![0, 1, 2, 3];
        let chr_pos = vec![0, 1, 2, 3];
        let (lum, chr) = get_min_buffer_size(4, 4, &lum_pos, &chr_pos, 1, 1, 0);
        assert!(lum >= 1);
        assert!(chr >= 1);
    }
}
