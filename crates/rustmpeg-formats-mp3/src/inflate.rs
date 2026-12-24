//! DEFLATE (RFC 1951) inflate for zlib-compressed ID3v2 frames.
//!
//! `libavformat/id3v2.c` (FFmpeg release/9.1) decompresses compressed ID3v2
//! frames with zlib's `uncompress(uncompressed_buffer, &dlen, buffer, tlen)`.
//! This crate has no zlib dependency, so this module provides the same
//! semantics as a self-contained inflate implementation, ported locally from
//! the workspace's existing inflate port in
//! `crates/rustmpeg-formats-matroska/src/inflate.rs`:
//!
//! * RFC 1951 stored, fixed-Huffman and dynamic-Huffman blocks with a 32 KiB
//!   sliding window (LSB-first bit reader, as DEFLATE requires),
//! * the RFC 1950 zlib wrapper of `uncompress()`: 2-byte header validation
//!   (CMF/FLG check bits, method 8, window <= 32 KiB, no preset dictionary)
//!   and the big-endian Adler-32 trailer verification,
//! * `uncompress()`'s destination-size contract: the output may not exceed
//!   the size supplied by the caller (zlib returns `Z_BUF_ERROR`), which the
//!   ID3v2 code takes from the frame's data-length indicator.
//!
//! `id3v2.c` treats every non-`Z_OK` result the same way (logs an error and
//! skips the frame), so all failures map to [`INFLATE_ERROR`]
//! (`AVERROR_INVALIDDATA`).

use rustmpeg_util::hashes::av_adler32_update;

/// Inflate error (invalid data, mirroring a non-`Z_OK` result).
pub const INFLATE_ERROR: i32 = rustmpeg_util::AVERROR_INVALIDDATA;

const WINDOW: usize = 1 << 15;

/// LSB-first bit reader over a byte slice; reads past the end return zero
/// bits (the C buffer padding semantics).
struct BitReaderLe<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReaderLe<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    fn get(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            let b = self.bit + i as usize;
            let byte = self.data.get(b >> 3).copied().unwrap_or(0);
            v |= u32::from((byte >> (b & 7)) & 1) << i;
        }
        self.bit += n as usize;
        v
    }

    /// `align_get_bits()`.
    fn align(&mut self) {
        self.bit = (self.bit + 7) & !7;
    }
}

#[derive(Clone)]
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, i32> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err(INFLATE_ERROR);
            }
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        // Reject oversubscribed codes (incomplete codes are allowed, like C).
        let mut left: i32 = 1;
        for len in 1..16 {
            left <<= 1;
            left -= i32::from(counts[len]);
            if left < 0 {
                return Err(INFLATE_ERROR);
            }
        }
        let mut offs = [0u16; 16];
        for len in 1..15 {
            offs[len + 1] = offs[len] + counts[len];
        }
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                let idx = &mut offs[l as usize];
                symbols[*idx as usize] = sym as u16;
                *idx += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, gb: &mut BitReaderLe) -> Result<u16, i32> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..16 {
            code |= gb.get(1) as i32;
            let count = i32::from(self.counts[len]);
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(INFLATE_ERROR)
    }
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CLCL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

struct Inflater<'a> {
    gb: BitReaderLe<'a>,
    window: Vec<u8>,
    wpos: usize,
    total_out: usize,
    /// Maximum number of output bytes (`avail_out` of zlib's `uncompress`).
    limit: usize,
}

impl Inflater<'_> {
    fn emit(&mut self, out: &mut Vec<u8>, b: u8) -> Result<(), i32> {
        if out.len() >= self.limit {
            return Err(INFLATE_ERROR);
        }
        self.window[self.wpos] = b;
        self.wpos = (self.wpos + 1) % WINDOW;
        self.total_out += 1;
        out.push(b);
        Ok(())
    }

    fn back_byte(&self, dist: usize) -> Result<u8, i32> {
        if dist == 0 || dist > WINDOW || dist > self.total_out {
            return Err(INFLATE_ERROR);
        }
        Ok(self.window[(self.wpos + WINDOW - dist) % WINDOW])
    }

    fn stored_block(&mut self, out: &mut Vec<u8>) -> Result<(), i32> {
        self.gb.align();
        let mut hdr = [0u8; 4];
        for h in &mut hdr {
            *h = self.gb.get(8) as u8;
        }
        let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
        let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
        if len != (!nlen & 0xFFFF) {
            return Err(INFLATE_ERROR);
        }
        for _ in 0..len {
            let b = self.gb.get(8) as u8;
            self.emit(out, b)?;
        }
        Ok(())
    }

    fn compressed_block(
        &mut self,
        out: &mut Vec<u8>,
        lit_huff: &Huffman,
        dist_huff: &Huffman,
    ) -> Result<(), i32> {
        loop {
            let sym = lit_huff.decode(&mut self.gb)? as usize;
            if sym < 256 {
                self.emit(out, sym as u8)?;
            } else if sym == 256 {
                return Ok(());
            } else if sym <= 285 {
                let li = sym - 257;
                let mut length = LENGTH_BASE[li] as usize;
                let extra = LENGTH_EXTRA[li];
                if extra > 0 {
                    length += self.gb.get(extra) as usize;
                }
                let dsym = dist_huff.decode(&mut self.gb)? as usize;
                if dsym >= 30 {
                    return Err(INFLATE_ERROR);
                }
                let mut dist = DIST_BASE[dsym] as usize;
                let dextra = DIST_EXTRA[dsym];
                if dextra > 0 {
                    dist += self.gb.get(dextra) as usize;
                }
                for _ in 0..length {
                    let b = self.back_byte(dist)?;
                    self.emit(out, b)?;
                }
            } else {
                return Err(INFLATE_ERROR);
            }
        }
    }
}

fn inflate_raw_bounded(data: &[u8], limit: usize) -> Result<Vec<u8>, i32> {
    let mut inf = Inflater {
        gb: BitReaderLe::new(data),
        window: vec![0u8; WINDOW],
        wpos: 0,
        total_out: 0,
        limit,
    };
    let mut out = Vec::new();
    loop {
        let bfinal = inf.gb.get(1);
        let btype = inf.gb.get(2);
        match btype {
            0 => inf.stored_block(&mut out)?,
            1 => {
                // Fixed Huffman code lengths (RFC 1951 section 3.2.6).
                let mut lit_len = [8u8; 288];
                lit_len[144..256].fill(9);
                lit_len[256..280].fill(7);
                let lit = Huffman::new(&lit_len)?;
                let dist = Huffman::new(&[5u8; 30])?;
                inf.compressed_block(&mut out, &lit, &dist)?;
            }
            2 => {
                let hlit = inf.gb.get(5) as usize + 257;
                let hdist = inf.gb.get(5) as usize + 1;
                let hclen = inf.gb.get(4) as usize + 4;
                if hlit > 288 || hdist > 30 {
                    return Err(INFLATE_ERROR);
                }
                let mut cl_len = [0u8; 19];
                for i in 0..hclen {
                    cl_len[CLCL_ORDER[i]] = inf.gb.get(3) as u8;
                }
                let cl_huff = Huffman::new(&cl_len)?;
                let mut lengths = vec![0u8; hlit + hdist];
                let mut idx = 0usize;
                while idx < hlit + hdist {
                    let sym = cl_huff.decode(&mut inf.gb)? as usize;
                    match sym {
                        0..=15 => {
                            lengths[idx] = sym as u8;
                            idx += 1;
                        }
                        16 => {
                            if idx == 0 {
                                return Err(INFLATE_ERROR);
                            }
                            let prev = lengths[idx - 1];
                            let rep = 3 + inf.gb.get(2) as usize;
                            for _ in 0..rep {
                                if idx >= lengths.len() {
                                    return Err(INFLATE_ERROR);
                                }
                                lengths[idx] = prev;
                                idx += 1;
                            }
                        }
                        17 => {
                            let rep = 3 + inf.gb.get(3) as usize;
                            for _ in 0..rep {
                                if idx >= lengths.len() {
                                    return Err(INFLATE_ERROR);
                                }
                                lengths[idx] = 0;
                                idx += 1;
                            }
                        }
                        18 => {
                            let rep = 11 + inf.gb.get(7) as usize;
                            for _ in 0..rep {
                                if idx >= lengths.len() {
                                    return Err(INFLATE_ERROR);
                                }
                                lengths[idx] = 0;
                                idx += 1;
                            }
                        }
                        _ => return Err(INFLATE_ERROR),
                    }
                }
                let lit = Huffman::new(&lengths[..hlit])?;
                let dist = Huffman::new(&lengths[hlit..])?;
                inf.compressed_block(&mut out, &lit, &dist)?;
            }
            _ => return Err(INFLATE_ERROR),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

/// Inflate a raw DEFLATE stream (no zlib wrapper), up to `limit` output bytes.
pub fn inflate_raw_limited(data: &[u8], limit: usize) -> Result<Vec<u8>, i32> {
    inflate_raw_bounded(data, limit)
}

/// Inflate a raw DEFLATE stream (no zlib wrapper).
pub fn inflate_raw(data: &[u8]) -> Result<Vec<u8>, i32> {
    inflate_raw_bounded(data, usize::MAX)
}

/// Inflate a zlib-wrapped stream (RFC 1950) with a maximum output size.
///
/// Mirrors zlib's `uncompress(dest, &destLen, source, sourceLen)`: the header
/// must carry CM=8, CINFO<=7, no preset dictionary and valid FCHECK bits; the
/// decompressed data may not exceed `max_out` bytes; and the big-endian
/// Adler-32 trailer must match the output.
pub fn inflate_zlib_limited(data: &[u8], max_out: usize) -> Result<Vec<u8>, i32> {
    if data.len() < 6 {
        return Err(INFLATE_ERROR);
    }
    let cmf = data[0];
    let flg = data[1];
    if (u16::from(cmf) * 256 + u16::from(flg)) % 31 != 0 {
        return Err(INFLATE_ERROR);
    }
    if cmf & 0x0F != 8 {
        return Err(INFLATE_ERROR);
    }
    if (cmf >> 4) > 7 {
        return Err(INFLATE_ERROR);
    }
    // FDICT: zlib's uncompress() returns Z_NEED_DICT (no dictionary supplied).
    if flg & 0x20 != 0 {
        return Err(INFLATE_ERROR);
    }
    let out = inflate_raw_bounded(&data[2..data.len() - 4], max_out)?;
    // RFC 1950 trailer: big-endian Adler-32 of the uncompressed data.
    let stored = u32::from_be_bytes([
        data[data.len() - 4],
        data[data.len() - 3],
        data[data.len() - 2],
        data[data.len() - 1],
    ]);
    if av_adler32_update(1, &out) != stored {
        return Err(INFLATE_ERROR);
    }
    Ok(out)
}

/// `uncompress(dest, &destLen, source, sourceLen)`: inflate a zlib stream
/// whose output must fit in `max_out` bytes.
pub fn uncompress(data: &[u8], max_out: usize) -> Result<Vec<u8>, i32> {
    inflate_zlib_limited(data, max_out)
}

/// Inflate a zlib-wrapped stream (RFC 1950 header and Adler-32 validated).
pub fn inflate_zlib(data: &[u8]) -> Result<Vec<u8>, i32> {
    inflate_zlib_limited(data, usize::MAX)
}

/// Stored-block zlib encoder (level 0 equivalent), used by tests.
#[must_use]
pub fn deflate_zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78u8, 0x01u8];
    let mut chunks = data.chunks(65535).peekable();
    if data.is_empty() {
        out.extend_from_slice(&[1u8, 0, 0, 0xFF, 0xFF]);
    }
    while let Some(chunk) = chunks.next() {
        let last = chunks.peek().is_none();
        out.push(u8::from(last));
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    let a = av_adler32_update(1, data);
    out.extend_from_slice(&a.to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_roundtrip() {
        let data = b"hello deflate world";
        assert_eq!(
            inflate_zlib(&deflate_zlib_stored(data)).unwrap(),
            data.to_vec()
        );
        let empty: &[u8] = b"";
        assert_eq!(
            inflate_zlib(&deflate_zlib_stored(empty)).unwrap(),
            Vec::<u8>::new()
        );
    }

    #[test]
    fn invalid_streams_error() {
        assert_eq!(inflate_zlib(&[0u8; 3]), Err(INFLATE_ERROR));
        assert_eq!(inflate_raw(&[0xFF, 0xFF]), Err(INFLATE_ERROR));
        // Bad zlib header check bits.
        assert_eq!(inflate_zlib(&[0x78, 0x00, 0, 0, 0, 0]), Err(INFLATE_ERROR));
        // Bad Adler-32 trailer.
        let mut bad = deflate_zlib_stored(b"abc");
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert_eq!(inflate_zlib(&bad), Err(INFLATE_ERROR));
    }

    #[test]
    fn output_limit_is_enforced() {
        let z = deflate_zlib_stored(b"hello world");
        assert_eq!(uncompress(&z, 11).unwrap(), b"hello world");
        assert_eq!(uncompress(&z, 10), Err(INFLATE_ERROR));
        assert_eq!(uncompress(&z, 0), Err(INFLATE_ERROR));
    }

    /// zlib stream of `(0..4096).map(|i| b'a' + (i % 26) as u8)` (a dynamic
    /// Huffman block), produced with .NET `DeflateStream` plus a zlib
    /// wrapper.
    const DYNAMIC: &[u8] = &[
        0x78, 0x9C, 0xED, 0xC9, 0xC7, 0x11, 0x80, 0x20, 0x00, 0x00, 0xC1, 0x5A, 0x49, 0x22, 0x02,
        0x8A, 0x04, 0x09, 0xD5, 0xD3, 0x87, 0x73, 0xFB, 0x5D, 0x21, 0x95, 0x36, 0x87, 0x3D, 0xDD,
        0xE5, 0x43, 0xBC, 0x9F, 0xF4, 0xE6, 0x52, 0xDB, 0xD7, 0xC7, 0x5C, 0x82, 0x61, 0x18, 0x86,
        0x61, 0x18, 0x86, 0x61, 0x18, 0x86, 0x61, 0x98, 0x9F, 0xCC, 0x06, 0x2D, 0x27, 0xD8, 0x07,
    ];

    #[test]
    fn dynamic_huffman_block() {
        let expected: Vec<u8> = (0..4096u32).map(|i| b'a' + (i % 26) as u8).collect();
        assert_eq!(inflate_zlib(DYNAMIC).unwrap(), expected);
    }
}
