//! `libavformat/rmsipr.c` -- SIPR audio descrambling for RealMedia
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `ff_sipr_subpk_size` as [`FF_SIPR_SUBPK_SIZE`]
//! - `sipr_swaps` as the private [`SIPR_SWAPS`] table
//! - `ff_rm_reorder_sipr_data` as [`ff_rm_reorder_sipr_data`]
//!
//! # Rust model
//!
//! The C code indexes `buf` unchecked. The caller guarantees
//! `buf.len() * 2 >= sub_packet_h * framesize * 2` and a non-negative
//! `sub_packet_h * framesize * 2 / 96`; otherwise the C code is undefined
//! (negative indices, out-of-bounds access). The port keeps the `int`
//! arithmetic and indexes a slice, so a caller violating that contract panics
//! instead of touching unrelated memory.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

/// `ff_sipr_subpk_size[4]` (rmsipr.c): SIPR subpacket sizes per frame size
/// code.
pub const FF_SIPR_SUBPK_SIZE: [u8; 4] = [29, 19, 37, 20];

/// `sipr_swaps[38][2]` (rmsipr.c, static): nibble-block index pairs.
const SIPR_SWAPS: [[u8; 2]; 38] = [
    [0, 63],
    [1, 22],
    [2, 44],
    [3, 90],
    [5, 81],
    [7, 31],
    [8, 86],
    [9, 58],
    [10, 36],
    [12, 68],
    [13, 39],
    [14, 73],
    [15, 53],
    [16, 69],
    [17, 57],
    [19, 88],
    [20, 34],
    [21, 71],
    [24, 46],
    [25, 94],
    [26, 54],
    [28, 75],
    [29, 50],
    [32, 70],
    [33, 92],
    [35, 74],
    [38, 85],
    [40, 56],
    [42, 87],
    [43, 65],
    [45, 59],
    [48, 79],
    [49, 93],
    [51, 89],
    [55, 95],
    [61, 76],
    [67, 83],
    [77, 80],
];

/// `ff_rm_reorder_sipr_data()`: swap 38 pairs of nibble blocks.
///
/// `bs = sub_packet_h * framesize * 2 / 96` is the number of nibbles per
/// block; block `n` of the first element of each swap pair is exchanged with
/// block `n` of the second element, nibble by nibble.
pub fn ff_rm_reorder_sipr_data(buf: &mut [u8], sub_packet_h: i32, framesize: i32) {
    // int bs = sub_packet_h * framesize * 2 / 96; // nibbles per subpacket
    let bs = sub_packet_h.wrapping_mul(framesize).wrapping_mul(2) / 96;

    for swaps in SIPR_SWAPS {
        let mut i = bs.wrapping_mul(i32::from(swaps[0]));
        let mut o = bs.wrapping_mul(i32::from(swaps[1]));

        // swap 4bit-nibbles of block 'i' with 'o'
        for _ in 0..bs {
            let x = (i32::from(buf[(i >> 1) as usize]) >> (4 * (i & 1))) & 0xF;
            let y = (i32::from(buf[(o >> 1) as usize]) >> (4 * (o & 1))) & 0xF;

            buf[(o >> 1) as usize] = ((x << (4 * (o & 1)))
                | (i32::from(buf[(o >> 1) as usize]) & (0xF << (4 * i32::from(o & 1 == 0)))))
                as u8;
            buf[(i >> 1) as usize] = ((y << (4 * (i & 1)))
                | (i32::from(buf[(i >> 1) as usize]) & (0xF << (4 * i32::from(i & 1 == 0)))))
                as u8;
            i += 1;
            o += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subpk_size_matches_c() {
        assert_eq!(FF_SIPR_SUBPK_SIZE, [29, 19, 37, 20]);
    }

    #[test]
    fn single_nibble_blocks_swap_exact_pairs() {
        // bs == 1 requires sub_packet_h * framesize * 2 / 96 == 1, e.g.
        // 48 * 1 * 2 / 96. 96 nibbles live in 48 bytes.
        let mut buf = [0u8; 48];
        for (byte_idx, b) in buf.iter_mut().enumerate() {
            *b = ((byte_idx * 2) & 0xF) as u8 | ((((byte_idx * 2 + 1) & 0xF) as u8) << 4);
        }
        let before = buf;
        ff_rm_reorder_sipr_data(&mut buf, 48, 1);

        // Each swap pair exchanges single nibbles.
        let nibble = |b: &[u8; 48], idx: usize| (b[idx >> 1] >> (4 * (idx & 1))) & 0xF;
        for [a, b] in SIPR_SWAPS {
            assert_eq!(
                nibble(&buf, usize::from(a)),
                nibble(&before, usize::from(b)),
                "nibble {a} should hold old {b}"
            );
            assert_eq!(
                nibble(&buf, usize::from(b)),
                nibble(&before, usize::from(a)),
                "nibble {b} should hold old {a}"
            );
        }
        // The swap set is a permutation: a second pass restores the input.
        let mut again = buf;
        ff_rm_reorder_sipr_data(&mut again, 48, 1);
        assert_eq!(again, before);
    }

    #[test]
    fn multi_nibble_blocks_swap_pairwise() {
        // bs == 2: 96 * 1 * 2 / 96. 192 nibbles = 96 bytes.
        let mut buf = [0u8; 96];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let before = buf;
        ff_rm_reorder_sipr_data(&mut buf, 96, 1);

        let nibble = |b: &[u8; 96], idx: usize| (b[idx >> 1] >> (4 * (idx & 1))) & 0xF;
        for [a, b] in SIPR_SWAPS {
            for k in 0..2 {
                let ai = usize::from(a) * 2 + k;
                let bi = usize::from(b) * 2 + k;
                assert_eq!(nibble(&buf, ai), nibble(&before, bi));
                assert_eq!(nibble(&buf, bi), nibble(&before, ai));
            }
        }
        let mut again = buf;
        ff_rm_reorder_sipr_data(&mut again, 96, 1);
        assert_eq!(again, before);
    }

    #[test]
    fn zero_blocks_is_a_noop() {
        // sub_packet_h * framesize * 2 < 96 -> bs == 0 (the C loop bodies
        // never run).
        let mut buf = [0xABu8; 8];
        ff_rm_reorder_sipr_data(&mut buf, 1, 1);
        assert_eq!(buf, [0xABu8; 8]);
    }
}
