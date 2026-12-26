/*
 * New BitstreamContext reader API - port of libavcodec/bitstream.h and
 * libavcodec/bitstream_template.h (FFmpeg release/9.1).
 *
 * This is the newer `bits_*` API (BitstreamContext) distinct from the
 * legacy GetBitContext/get_bits.h API already ported in `reader.rs`.
 *
 * Checked mode is the default (safe): refills past the end return an
 * error/zero-fill behavior matching `!UNCHECKED_BITSTREAM_READER`.
 * No unsafe code is used; buffer reads are bounds-checked.
 */

use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::mathops::sign_extend;

macro_rules! impl_bitstream_context {
    ($name:ident, $le:expr) => {
        #[derive(Clone, Debug)]
        pub struct $name<'a> {
            bits: u64,
            buffer: &'a [u8],
            /// Read cursor in bytes from `buffer` start.
            ptr: usize,
            /// One past the last readable byte (buffer_size).
            buffer_end: usize,
            bits_valid: u32,
            size_in_bits: u32,
        }

        impl<'a> $name<'a> {
            /// `bits_init` / `bits_init8` core.
            pub fn init(buffer: &'a [u8], bit_size: u32) -> Result<Self, i32> {
                if bit_size > (i32::MAX as u32 - 7) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let buffer_size = ((bit_size + 7) >> 3) as usize;
                if buffer_size > buffer.len() {
                    // C assumes padding exists; we require the buffer to
                    // be at least buffer_size bytes long.
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut bc = Self {
                    bits: 0,
                    buffer,
                    ptr: 0,
                    buffer_end: buffer_size,
                    bits_valid: 0,
                    size_in_bits: bit_size,
                };
                bc.priv_refill_64();
                Ok(bc)
            }

            /// `bits_init8`.
            pub fn init8(buffer: &'a [u8], byte_size: u32) -> Result<Self, i32> {
                if byte_size > (i32::MAX as u32 / 8) {
                    return Err(AVERROR_INVALIDDATA);
                }
                Self::init(buffer, byte_size * 8)
            }

            #[inline]
            fn read_u64_at(&self, pos: usize) -> u64 {
                let mut b = [0u8; 8];
                if pos < self.buffer.len() {
                    let n = core::cmp::min(8, self.buffer.len() - pos);
                    b[..n].copy_from_slice(&self.buffer[pos..pos + n]);
                }
                if $le {
                    u64::from_le_bytes(b)
                } else {
                    u64::from_be_bytes(b)
                }
            }

            #[inline]
            fn read_u32_at(&self, pos: usize) -> u32 {
                let mut b = [0u8; 4];
                if pos < self.buffer.len() {
                    let n = core::cmp::min(4, self.buffer.len() - pos);
                    b[..n].copy_from_slice(&self.buffer[pos..pos + n]);
                }
                if $le {
                    u32::from_le_bytes(b)
                } else {
                    u32::from_be_bytes(b)
                }
            }

            /// `priv_refill_64`. Returns 0 on success, -1 when end is hit.
            #[inline]
            fn priv_refill_64(&mut self) -> i32 {
                if self.ptr >= self.buffer_end {
                    return -1;
                }
                self.bits = self.read_u64_at(self.ptr);
                self.ptr += 8;
                self.bits_valid = 64;
                0
            }

            /// `priv_refill_32`.
            #[inline]
            fn priv_refill_32(&mut self) -> i32 {
                if self.ptr >= self.buffer_end {
                    return -1;
                }
                let v = self.read_u32_at(self.ptr) as u64;
                if $le {
                    self.bits |= v << self.bits_valid;
                } else {
                    self.bits |= v << (32 - self.bits_valid);
                }
                self.ptr += 4;
                self.bits_valid += 32;
                0
            }

            /// `bits_tell`.
            #[inline]
            pub fn tell(&self) -> i32 {
                (self.ptr as i32 - 0) * 8 - self.bits_valid as i32
            }

            /// `bits_size`.
            #[inline]
            pub fn size(&self) -> i32 {
                self.size_in_bits as i32
            }

            /// `bits_bytesize`.
            #[inline]
            pub fn bytesize(&self, round_up: bool) -> i32 {
                ((self.size_in_bits + if round_up { 7 } else { 0 }) >> 3) as i32
            }

            /// `bits_left`.
            #[inline]
            pub fn left(&self) -> i32 {
                (0i32 - self.ptr as i32) * 8 + self.size_in_bits as i32 + self.bits_valid as i32
            }

            #[inline]
            fn priv_val_show(&self, n: u32) -> u64 {
                debug_assert!(n > 0 && n <= 64);
                if $le {
                    if n == 64 {
                        self.bits
                    } else {
                        self.bits & (u64::MAX >> (64 - n))
                    }
                } else if n == 64 {
                    self.bits
                } else {
                    self.bits >> (64 - n)
                }
            }

            #[inline]
            pub(crate) fn priv_skip_remaining(&mut self, n: u32) {
                if n == 0 {
                    return;
                }
                if $le {
                    self.bits = if n == 64 { 0 } else { self.bits >> n };
                } else {
                    self.bits = if n == 64 { 0 } else { self.bits << n };
                }
                self.bits_valid = self.bits_valid.saturating_sub(n);
            }

            #[inline]
            fn priv_val_get(&mut self, n: u32) -> u64 {
                debug_assert!(n > 0 && n <= 64);
                if n == 64 {
                    let ret = self.priv_val_show(64);
                    self.bits = 0;
                    self.bits_valid = 0;
                    return ret;
                }
                let ret = self.priv_val_show(n);
                self.priv_skip_remaining(n);
                ret
            }

            /// `bits_read_bit`.
            #[inline]
            pub fn read_bit(&mut self) -> u32 {
                if self.bits_valid == 0 && self.priv_refill_64() < 0 {
                    return 0;
                }
                self.priv_val_get(1) as u32
            }

            /// `bits_read_nz` (n in 1..=32).
            #[inline]
            pub fn read_nz(&mut self, n: u32) -> u32 {
                debug_assert!(n > 0 && n <= 32);
                if n > self.bits_valid {
                    if self.priv_refill_32() < 0 {
                        self.bits_valid = n;
                    }
                }
                self.priv_val_get(n) as u32
            }

            /// `bits_read` (n in 0..=32).
            #[inline]
            pub fn read(&mut self, n: u32) -> u32 {
                debug_assert!(n <= 32);
                if n == 0 {
                    return 0;
                }
                self.read_nz(n)
            }

            /// `bits_read_63` (n in 0..=63).
            pub fn read_63(&mut self, n: u32) -> u64 {
                debug_assert!(n <= 63);
                if n == 0 {
                    return 0;
                }
                let mut ret: u64 = 0;
                let mut left: u32 = 0;
                let mut n = n;
                if n > self.bits_valid {
                    left = self.bits_valid;
                    n -= left;
                    if left > 0 {
                        ret = self.priv_val_get(left);
                    }
                    if self.priv_refill_64() < 0 {
                        self.bits_valid = n;
                    }
                }
                if $le {
                    ret = (self.priv_val_get(n) << left) | ret;
                } else {
                    ret = self.priv_val_get(n) | (ret << n);
                }
                ret
            }

            /// `bits_read_64` (n in 0..=64).
            pub fn read_64(&mut self, n: u32) -> u64 {
                debug_assert!(n <= 64);
                if n == 64 {
                    let ret = self.read_63(63);
                    if $le {
                        return ret | ((self.read_bit() as u64) << 63);
                    } else {
                        return (ret << 1) | (self.read_bit() as u64);
                    }
                }
                self.read_63(n)
            }

            /// `bits_read_signed_nz`.
            #[inline]
            pub fn read_signed_nz(&mut self, n: u32) -> i32 {
                debug_assert!(n > 0 && n <= 32);
                sign_extend(self.read_nz(n) as i32, n)
            }

            /// `bits_read_signed`.
            #[inline]
            pub fn read_signed(&mut self, n: u32) -> i32 {
                debug_assert!(n <= 32);
                if n == 0 {
                    return 0;
                }
                self.read_signed_nz(n)
            }

            /// `bits_peek_nz`.
            #[inline]
            pub fn peek_nz(&mut self, n: u32) -> u32 {
                debug_assert!(n > 0 && n <= 32);
                if n > self.bits_valid {
                    self.priv_refill_32();
                }
                self.priv_val_show(n) as u32
            }

            /// `bits_peek`.
            #[inline]
            pub fn peek(&mut self, n: u32) -> u32 {
                debug_assert!(n <= 32);
                if n == 0 {
                    return 0;
                }
                self.peek_nz(n)
            }

            /// `bits_peek_signed_nz`.
            #[inline]
            pub fn peek_signed_nz(&mut self, n: u32) -> i32 {
                debug_assert!(n > 0 && n <= 32);
                sign_extend(self.peek_nz(n) as i32, n)
            }

            /// `bits_peek_signed`.
            #[inline]
            pub fn peek_signed(&mut self, n: u32) -> i32 {
                debug_assert!(n <= 32);
                if n == 0 {
                    return 0;
                }
                self.peek_signed_nz(n)
            }

            /// `bits_skip`.
            pub fn skip(&mut self, n: u32) {
                if n < self.bits_valid {
                    self.priv_skip_remaining(n);
                } else {
                    let mut n = n - self.bits_valid;
                    self.bits = 0;
                    self.bits_valid = 0;
                    if n >= 64 {
                        let skip = n / 8;
                        n -= skip * 8;
                        self.ptr += skip as usize;
                    }
                    self.priv_refill_64();
                    if n > 0 {
                        self.priv_skip_remaining(n);
                    }
                }
            }

            /// `bits_seek`.
            pub fn seek(&mut self, pos: u32) {
                self.ptr = 0;
                self.bits = 0;
                self.bits_valid = 0;
                self.skip(pos);
            }

            /// `bits_align`.
            pub fn align(&mut self) -> usize {
                let n = ((-(self.tell())) as u32) & 7;
                if n != 0 {
                    self.skip(n);
                }
                (self.tell() >> 3) as usize
            }

            /// `bits_read_xbits`.
            pub fn read_xbits(&mut self, n: u32) -> i32 {
                let cache = self.peek(32);
                let sign = ((!cache) >> 31) as i32;
                self.priv_skip_remaining(n);
                let v = ((((sign as u32) ^ cache) >> (32 - n)) ^ (sign as u32)) as i32;
                v - sign
            }

            /// `bits_decode012`.
            pub fn decode012(&mut self) -> i32 {
                if self.read_bit() == 0 {
                    0
                } else {
                    self.read_bit() as i32 + 1
                }
            }

            /// `bits_decode210`.
            pub fn decode210(&mut self) -> i32 {
                if self.read_bit() != 0 {
                    0
                } else {
                    2 - self.read_bit() as i32
                }
            }

            /// `bits_apply_sign`.
            #[inline]
            pub fn apply_sign(&mut self, val: i32) -> i32 {
                let sign = self.read_signed(1);
                (val ^ sign) - sign
            }

            /// `bits_skip_1stop_8data`.
            pub fn skip_1stop_8data(&mut self) -> Result<(), i32> {
                if self.left() <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                while self.read_bit() != 0 {
                    self.skip(8);
                    if self.left() <= 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                Ok(())
            }
        }
    };
}

impl_bitstream_context!(BitstreamContextLe, true);
impl_bitstream_context!(BitstreamContextBe, false);
