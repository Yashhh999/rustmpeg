//! LZO 1x decompression (`libavutil/lzo.c`), ported literally.
//!
//! `matroska_decode_buffer()` decodes `MATROSKA_TRACK_ENCODING_COMP_LZO`
//! with `av_lzo1x_decode()`. The FFmpeg decoder has fixed input/output
//! padding (`AV_LZO_INPUT_PADDING` / `AV_LZO_OUTPUT_PADDING` plus the
//! generic `AV_INPUT_BUFFER_PADDING_SIZE` zero padding); safe Rust indexes
//! the slices and treats reads past the input as zero bytes, matching the
//! padded C buffers.

use rustmpeg_util::mem::av_memcpy_backptr;

/// End of the input buffer reached before decoding finished.
pub const AV_LZO_INPUT_DEPLETED: i32 = 1;
/// Decoded data did not fit into the output buffer.
pub const AV_LZO_OUTPUT_FULL: i32 = 2;
/// A reference to previously decoded data was wrong.
pub const AV_LZO_INVALID_BACKPTR: i32 = 4;
/// A non-specific error in the compressed bitstream.
pub const AV_LZO_ERROR: i32 = 8;

/// `AV_LZO_INPUT_PADDING` (libavutil/lzo.h).
pub const AV_LZO_INPUT_PADDING: usize = 8;
/// `AV_LZO_OUTPUT_PADDING` (libavutil/lzo.h).
pub const AV_LZO_OUTPUT_PADDING: usize = 12;

struct LzoContext<'a> {
    input: &'a [u8],
    in_pos: usize,
    in_end: usize,
    out: &'a mut [u8],
    out_pos: usize,
    out_end: usize,
    error: i32,
}

impl LzoContext<'_> {
    /// Reads one byte from the input buffer, avoiding an overrun
    /// (`get_byte()` in lzo.c).
    fn get_byte(&mut self) -> i32 {
        if self.in_pos < self.in_end {
            let b = self.input.get(self.in_pos).copied().unwrap_or(0);
            self.in_pos += 1;
            b as i32
        } else {
            self.error |= AV_LZO_INPUT_DEPLETED;
            1
        }
    }

    /// `GETB(c)`: raw read (the C caller guarantees padded input, so bytes
    /// past the logical input are zero).
    fn getb(&mut self) -> i32 {
        let b = self.input.get(self.in_pos).copied().unwrap_or(0);
        self.in_pos += 1;
        b as i32
    }

    /// `get_len()`: decodes a length value in the coding used by lzo.
    fn get_len(&mut self, x: i32, mask: i32) -> i32 {
        let mut cnt = x & mask;
        if cnt == 0 {
            let mut v;
            loop {
                v = self.get_byte();
                if v != 0 {
                    break;
                }
                if cnt >= i32::MAX - 1000 {
                    self.error |= AV_LZO_ERROR;
                    break;
                }
                cnt += 255;
            }
            cnt += mask + v;
        }
        cnt
    }

    /// `copy()`: copies `cnt` bytes from input to output with checking.
    fn copy(&mut self, mut cnt: i32) {
        let src = self.in_pos as i64;
        let in_avail = self.in_end as i64 - src;
        if i64::from(cnt) > in_avail {
            cnt = in_avail.max(0) as i32;
            self.error |= AV_LZO_INPUT_DEPLETED;
        }
        let dst = self.out_pos as i64;
        let out_avail = self.out_end as i64 - dst;
        if i64::from(cnt) > out_avail {
            cnt = out_avail.max(0) as i32;
            self.error |= AV_LZO_OUTPUT_FULL;
        }
        if cnt > 0 {
            let n = cnt as usize;
            let src = self.in_pos;
            let dst = self.out_pos;
            for i in 0..n {
                let b = self.input.get(src + i).copied().unwrap_or(0);
                self.out[dst + i] = b;
            }
            self.in_pos += n;
            self.out_pos += n;
        }
    }

    /// `copy_backptr()`: copies previously decoded bytes to the current
    /// position.
    fn copy_backptr(&mut self, back: i32, mut cnt: i32) {
        let dst = self.out_pos;
        if (dst as i64) < i64::from(back) {
            self.error |= AV_LZO_INVALID_BACKPTR;
            return;
        }
        let avail = self.out_end as i64 - dst as i64;
        if i64::from(cnt) > avail {
            cnt = avail.max(0) as i32;
            self.error |= AV_LZO_OUTPUT_FULL;
        }
        if cnt > 0 {
            av_memcpy_backptr(self.out, dst, back as usize, cnt as usize);
        }
        self.out_pos = dst + cnt.max(0) as usize;
    }
}

/// `av_lzo1x_decode()` (libavutil/lzo.c).
///
/// Decodes LZO 1x compressed data. `*outlen` is the capacity of `out` on
/// entry and the number of bytes left in the output buffer on return;
/// `*inlen` is the size of `input` on entry and the number of bytes left in
/// the input buffer on return. Returns 0 on success, otherwise a combination
/// of the `AV_LZO_*` error flags.
pub fn av_lzo1x_decode(
    out: &mut [u8],
    outlen: &mut i32,
    input: &[u8],
    inlen: &mut i32,
) -> i32 {
    if *outlen <= 0 || *inlen <= 0 {
        let mut res = 0;
        if *outlen <= 0 {
            res |= AV_LZO_OUTPUT_FULL;
        }
        if *inlen <= 0 {
            res |= AV_LZO_INPUT_DEPLETED;
        }
        return res;
    }

    let out_end = (*outlen as usize).min(out.len());
    let in_end = *inlen as usize;
    let mut c = LzoContext {
        input,
        in_pos: 0,
        in_end,
        out,
        out_pos: 0,
        out_end,
        error: 0,
    };

    let mut state: i32 = 0;
    let mut x = c.getb();
    if x > 17 {
        c.copy(x - 17);
        x = c.getb();
        if x < 16 {
            c.error |= AV_LZO_ERROR;
        }
    }
    if c.in_pos > c.in_end {
        c.error |= AV_LZO_INPUT_DEPLETED;
    }
    while c.error == 0 {
        let mut cnt: i32;
        let back: i32;
        if x > 15 {
            if x > 63 {
                cnt = (x >> 5) - 1;
                back = (c.getb() << 3) + ((x >> 2) & 7) + 1;
            } else if x > 31 {
                cnt = c.get_len(x, 31);
                x = c.getb();
                back = (c.getb() << 6) + (x >> 2) + 1;
            } else {
                cnt = c.get_len(x, 7);
                let mut b = (1 << 14) + ((x & 8) << 11);
                x = c.getb();
                b += (c.getb() << 6) + (x >> 2);
                back = b;
                if back == (1 << 14) {
                    if cnt != 1 {
                        c.error |= AV_LZO_ERROR;
                    }
                    break;
                }
            }
        } else if state == 0 {
            cnt = c.get_len(x, 15);
            c.copy(cnt + 3);
            x = c.getb();
            if x > 15 {
                continue;
            }
            cnt = 1;
            back = (1 << 11) + (c.getb() << 2) + (x >> 2) + 1;
        } else {
            cnt = 0;
            back = (c.getb() << 2) + (x >> 2) + 1;
        }
        c.copy_backptr(back, cnt + 2);
        state = cnt;
        cnt = x & 3;
        c.copy(cnt);
        x = c.getb();
    }
    *inlen = if c.in_pos > c.in_end {
        0
    } else {
        (c.in_end - c.in_pos) as i32
    };
    *outlen = (c.out_end - c.out_pos) as i32;
    c.error
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(stream: &[u8], cap: usize) -> (i32, Vec<u8>, i32, i32) {
        let mut out = vec![0u8; cap + AV_LZO_OUTPUT_PADDING];
        let mut outlen = cap as i32;
        let mut inlen = stream.len() as i32;
        let res = av_lzo1x_decode(&mut out, &mut outlen, stream, &mut inlen);
        let produced = cap - outlen as usize;
        (res, out[..produced].to_vec(), outlen, inlen)
    }

    #[test]
    fn literal_run_and_end_marker() {
        // First byte 17 + n copies n literals, then the 0x11 00 00 end marker.
        let data = b"hello matroska";
        let mut stream = vec![17 + data.len() as u8];
        stream.extend_from_slice(data);
        stream.extend_from_slice(&[0x11, 0x00, 0x00]);
        let (res, out, outlen, inlen) = decode(&stream, 64);
        assert_eq!(res, 0);
        assert_eq!(out, data);
        assert_eq!(outlen, 64 - data.len() as i32);
        assert_eq!(inlen, 0);
    }

    #[test]
    fn backptr_repeats_previous_bytes() {
        // 3 literals "ABC", then a match: x=0xA8 => cnt=(0xA8>>5)-1=4,
        // back=(0<<3)+((0xA8>>2)&7)+1=3, so cnt+2=6 bytes copied from 3 back.
        let stream = [20, b'A', b'B', b'C', 0xA8, 0x00, 0x11, 0x00, 0x00];
        let (res, out, _outlen, _inlen) = decode(&stream, 64);
        assert_eq!(res, 0);
        assert_eq!(out, b"ABCABCABC");
    }

    fn encode_long_literal(data: &[u8]) -> Vec<u8> {
        // Literal-only stream using the x=0 long-run token.
        let cnt = data.len() - 3;
        let mut s = Vec::new();
        if cnt <= 15 {
            s.push(cnt as u8);
        } else {
            let mut r = cnt - 15;
            s.push(0);
            while r > 255 {
                s.push(0);
                r -= 255;
            }
            s.push(r as u8);
        }
        s.extend_from_slice(data);
        s.extend_from_slice(&[0x11, 0x00, 0x00]);
        s
    }

    #[test]
    fn long_literal_run() {
        let data: Vec<u8> = (0..60u8).map(|i| i.wrapping_mul(7)).collect();
        let stream = encode_long_literal(&data);
        let (res, out, _, _) = decode(&stream, 128);
        assert_eq!(res, 0);
        assert_eq!(out, data);
    }

    #[test]
    fn output_full_is_reported_and_can_be_retried() {
        let data: Vec<u8> = (0..40u8).collect();
        let mut stream = vec![17 + 40u8];
        stream.extend_from_slice(&data);
        stream.extend_from_slice(&[0x11, 0x00, 0x00]);
        let (res, out, outlen, _inlen) = decode(&stream, 8);
        assert_ne!(res & AV_LZO_OUTPUT_FULL, 0);
        assert_eq!(out, data[..8]);
        assert_eq!(outlen, 0);
        let (res, out, _, _) = decode(&stream, 64);
        assert_eq!(res, 0);
        assert_eq!(out, data);
    }

    #[test]
    fn invalid_backptr_and_depleted_input() {
        // Match referencing before the output start.
        let stream = [20, b'A', b'B', b'C', 0xA8, 0x00, 0x11, 0x00, 0x00];
        let mut out = vec![0u8; 16];
        let mut outlen = 4i32;
        let mut inlen = stream.len() as i32;
        let res = av_lzo1x_decode(&mut out, &mut outlen, &stream, &mut inlen);
        assert_eq!(res, AV_LZO_OUTPUT_FULL);

        // Truncated stream: the get_byte() path flags AV_LZO_INPUT_DEPLETED.
        let mut out = vec![0u8; 16];
        let mut outlen = 16i32;
        let mut inlen = 1i32;
        let res = av_lzo1x_decode(&mut out, &mut outlen, &[0x00], &mut inlen);
        assert_eq!(res & AV_LZO_INPUT_DEPLETED, AV_LZO_INPUT_DEPLETED);

        // Zero output length returns the early-out flag combination.
        let mut out = vec![0u8; 4];
        let mut outlen = 0i32;
        let mut inlen = 3i32;
        let res = av_lzo1x_decode(&mut out, &mut outlen, &[0x11, 0, 0], &mut inlen);
        assert_eq!(res, AV_LZO_OUTPUT_FULL);
        let mut outlen = 3i32;
        let mut inlen = 0i32;
        let res = av_lzo1x_decode(&mut out, &mut outlen, &[0x11, 0, 0], &mut inlen);
        assert_eq!(res, AV_LZO_INPUT_DEPLETED);
        let mut outlen = 0i32;
        let mut inlen = 0i32;
        let res = av_lzo1x_decode(&mut out, &mut outlen, &[0x11, 0, 0], &mut inlen);
        assert_eq!(res, AV_LZO_OUTPUT_FULL | AV_LZO_INPUT_DEPLETED);
    }
}
