/// `GetByteContext` �?" byte-oriented read cursor over a borrowed buffer.
///
/// Ports `libavcodec/bytestream.h`'s `GetByteContext` and the
/// `bytestream2_get_*` / `bytestream2_peek_*` / seek/skip helpers.
/// Checked reads return 0 and clamp to end on overread (matching the C
/// checked variants, which set `buffer = buffer_end`). The `_u`
/// ("unchecked") variants behave identically in this safe port (no OOB
/// panic); callers that need C's unchecked UB contract must not rely on
/// it here.
#[derive(Debug, Clone, Copy)]
pub struct GetByteContext<'a> {
    buffer: &'a [u8],
    pos: usize,
}

impl<'a> GetByteContext<'a> {
    /// `bytestream2_init(g, buf, buf_size)`.
    #[inline]
    pub fn init(buffer: &'a [u8]) -> Self {
        Self { buffer, pos: 0 }
    }

    #[inline]
    pub fn buffer_start(&self) -> &'a [u8] {
        self.buffer
    }

    #[inline]
    pub fn buffer_end(&self) -> usize {
        self.buffer.len()
    }

    /// `bytestream2_get_bytes_left`.
    #[inline]
    pub fn bytes_left(&self) -> i32 {
        (self.buffer.len() - self.pos) as i32
    }

    /// `bytestream2_size`.
    #[inline]
    pub fn size(&self) -> i32 {
        self.buffer.len() as i32
    }

    /// `bytestream2_tell`.
    #[inline]
    pub fn tell(&self) -> i32 {
        self.pos as i32
    }

    /// Current cursor position as a byte index.
    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    fn read_le(&mut self, bytes: usize) -> u64 {
        if self.buffer.len() - self.pos < bytes {
            self.pos = self.buffer.len();
            return 0;
        }
        let mut v: u64 = 0;
        for i in 0..bytes {
            v |= (self.buffer[self.pos + i] as u64) << (8 * i);
        }
        self.pos += bytes;
        v
    }

    fn read_be(&mut self, bytes: usize) -> u64 {
        if self.buffer.len() - self.pos < bytes {
            self.pos = self.buffer.len();
            return 0;
        }
        let mut v: u64 = 0;
        for i in 0..bytes {
            v |= (self.buffer[self.pos + i] as u64) << (8 * (bytes - 1 - i));
        }
        self.pos += bytes;
        v
    }

    fn peek_le(&self, bytes: usize) -> u64 {
        if self.buffer.len() - self.pos < bytes {
            return 0;
        }
        let mut v: u64 = 0;
        for i in 0..bytes {
            v |= (self.buffer[self.pos + i] as u64) << (8 * i);
        }
        v
    }

    fn peek_be(&self, bytes: usize) -> u64 {
        if self.buffer.len() - self.pos < bytes {
            return 0;
        }
        let mut v: u64 = 0;
        for i in 0..bytes {
            v |= (self.buffer[self.pos + i] as u64) << (8 * (bytes - 1 - i));
        }
        v
    }

    // -- get (checked) --
    #[inline]
    pub fn get_le64(&mut self) -> u64 { self.read_le(8) }
    #[inline]
    pub fn get_le32(&mut self) -> u32 { self.read_le(4) as u32 }
    #[inline]
    pub fn get_le24(&mut self) -> u32 { self.read_le(3) as u32 }
    #[inline]
    pub fn get_le16(&mut self) -> u32 { self.read_le(2) as u32 }
    #[inline]
    pub fn get_be64(&mut self) -> u64 { self.read_be(8) }
    #[inline]
    pub fn get_be32(&mut self) -> u32 { self.read_be(4) as u32 }
    #[inline]
    pub fn get_be24(&mut self) -> u32 { self.read_be(3) as u32 }
    #[inline]
    pub fn get_be16(&mut self) -> u32 { self.read_be(2) as u32 }
    #[inline]
    pub fn get_byte(&mut self) -> u32 { self.read_be(1) as u32 }

    // -- get_u (unchecked in C; safe-clamped here) --
    #[inline]
    pub fn get_le64u(&mut self) -> u64 { self.get_le64() }
    #[inline]
    pub fn get_le32u(&mut self) -> u32 { self.get_le32() }
    #[inline]
    pub fn get_le24u(&mut self) -> u32 { self.get_le24() }
    #[inline]
    pub fn get_le16u(&mut self) -> u32 { self.get_le16() }
    #[inline]
    pub fn get_be64u(&mut self) -> u64 { self.get_be64() }
    #[inline]
    pub fn get_be32u(&mut self) -> u32 { self.get_be32() }
    #[inline]
    pub fn get_be24u(&mut self) -> u32 { self.get_be24() }
    #[inline]
    pub fn get_be16u(&mut self) -> u32 { self.get_be16() }
    #[inline]
    pub fn get_byteu(&mut self) -> u32 { self.get_byte() }

    // -- peek (no advance) --
    #[inline]
    pub fn peek_le64(&self) -> u64 { self.peek_le(8) }
    #[inline]
    pub fn peek_le32(&self) -> u32 { self.peek_le(4) as u32 }
    #[inline]
    pub fn peek_le24(&self) -> u32 { self.peek_le(3) as u32 }
    #[inline]
    pub fn peek_le16(&self) -> u32 { self.peek_le(2) as u32 }
    #[inline]
    pub fn peek_be64(&self) -> u64 { self.peek_be(8) }
    #[inline]
    pub fn peek_be32(&self) -> u32 { self.peek_be(4) as u32 }
    #[inline]
    pub fn peek_be24(&self) -> u32 { self.peek_be(3) as u32 }
    #[inline]
    pub fn peek_be16(&self) -> u32 { self.peek_be(2) as u32 }
    #[inline]
    pub fn peek_byte(&self) -> u32 { self.peek_be(1) as u32 }

    #[inline]
    pub fn peek_le64u(&self) -> u64 { self.peek_le64() }
    #[inline]
    pub fn peek_le32u(&self) -> u32 { self.peek_le32() }
    #[inline]
    pub fn peek_le24u(&self) -> u32 { self.peek_le24() }
    #[inline]
    pub fn peek_le16u(&self) -> u32 { self.peek_le16() }
    #[inline]
    pub fn peek_be64u(&self) -> u64 { self.peek_be64() }
    #[inline]
    pub fn peek_be32u(&self) -> u32 { self.peek_be32() }
    #[inline]
    pub fn peek_be24u(&self) -> u32 { self.peek_be24() }
    #[inline]
    pub fn peek_be16u(&self) -> u32 { self.peek_be16() }
    #[inline]
    pub fn peek_byteu(&self) -> u32 { self.peek_byte() }

    /// `bytestream2_skip(g, size)` �?" clamps to end.
    #[inline]
    pub fn skip(&mut self, size: u32) {
        let left = self.buffer.len() - self.pos;
        let n = (size as usize).min(left);
        self.pos += n;
    }

    /// `bytestream2_skipu(g, size)` �?" unchecked in C; safe-clamped here.
    #[inline]
    pub fn skipu(&mut self, size: u32) {
        // C advances unconditionally; in safe Rust clamp to end to avoid panic.
        let left = self.buffer.len() - self.pos;
        let n = (size as usize).min(left);
        self.pos += n;
    }

    /// `bytestream2_seek(g, offset, whence)`.
    /// whence: 0=SEEK_SET, 1=SEEK_CUR, 2=SEEK_END (C constants).
    pub fn seek(&mut self, offset: i32, whence: i32) -> i32 {
        const SEEK_SET: i32 = 0;
        const SEEK_CUR: i32 = 1;
        const SEEK_END: i32 = 2;
        match whence {
            SEEK_CUR => {
                let lo = -(self.pos as i32);
                let hi = (self.buffer.len() - self.pos) as i32;
                let off = offset.clamp(lo, hi);
                self.pos = (self.pos as i32 + off) as usize;
            }
            SEEK_END => {
                let lo = -(self.buffer.len() as i32);
                let off = offset.clamp(lo, 0);
                self.pos = (self.buffer.len() as i32 + off) as usize;
            }
            SEEK_SET => {
                let hi = self.buffer.len() as i32;
                let off = offset.clamp(0, hi);
                self.pos = off as usize;
            }
            _ => return -22, // AVERROR(EINVAL) typical; keep simple
        }
        self.tell()
    }

    /// `bytestream2_get_buffer` �?" returns bytes copied.
    pub fn get_buffer(&mut self, dst: &mut [u8]) -> u32 {
        let size2 = (self.buffer.len() - self.pos).min(dst.len());
        dst[..size2].copy_from_slice(&self.buffer[self.pos..self.pos + size2]);
        self.pos += size2;
        size2 as u32
    }

    /// `bytestream2_get_bufferu`.
    pub fn get_bufferu(&mut self, dst: &mut [u8]) -> u32 {
        let size = dst.len().min(self.buffer.len() - self.pos);
        dst[..size].copy_from_slice(&self.buffer[self.pos..self.pos + size]);
        self.pos += size;
        size as u32
    }
}

/// `PutByteContext` �?" byte-oriented write cursor over a mutable buffer.
///
/// Ports `libavcodec/bytestream.h`'s `PutByteContext` and the
/// `bytestream2_put_*` helpers. Checked puts set `eof` when space is
/// insufficient (matching C) and do not write partial data.
#[derive(Debug)]
pub struct PutByteContext<'a> {
    buffer: &'a mut [u8],
    pos: usize,
    eof: bool,
}

impl<'a> PutByteContext<'a> {
    /// `bytestream2_init_writer(p, buf, buf_size)`.
    #[inline]
    pub fn init(buffer: &'a mut [u8]) -> Self {
        Self { buffer, pos: 0, eof: false }
    }

    #[inline]
    pub fn bytes_left(&self) -> i32 {
        (self.buffer.len() - self.pos) as i32
    }

    #[inline]
    pub fn size(&self) -> i32 {
        self.buffer.len() as i32
    }

    #[inline]
    pub fn tell(&self) -> i32 {
        self.pos as i32
    }

    #[inline]
    pub fn eof(&self) -> bool {
        self.eof
    }

    /// `bytestream2_get_eof` (C name on PutByteContext).
    #[inline]
    pub fn get_eof(&self) -> u32 {
        self.eof as u32
    }

    fn put_le(&mut self, bytes: usize, value: u64) {
        if self.eof || self.buffer.len() - self.pos < bytes {
            self.eof = true;
            return;
        }
        for i in 0..bytes {
            self.buffer[self.pos + i] = ((value >> (8 * i)) & 0xff) as u8;
        }
        self.pos += bytes;
    }

    fn put_be(&mut self, bytes: usize, value: u64) {
        if self.eof || self.buffer.len() - self.pos < bytes {
            self.eof = true;
            return;
        }
        for i in 0..bytes {
            self.buffer[self.pos + i] = ((value >> (8 * (bytes - 1 - i))) & 0xff) as u8;
        }
        self.pos += bytes;
    }

    fn put_le_u(&mut self, bytes: usize, value: u64) {
        // unchecked in C; safe-clamped here
        if self.buffer.len() - self.pos < bytes {
            self.eof = true;
            return;
        }
        for i in 0..bytes {
            self.buffer[self.pos + i] = ((value >> (8 * i)) & 0xff) as u8;
        }
        self.pos += bytes;
    }

    fn put_be_u(&mut self, bytes: usize, value: u64) {
        if self.buffer.len() - self.pos < bytes {
            self.eof = true;
            return;
        }
        for i in 0..bytes {
            self.buffer[self.pos + i] = ((value >> (8 * (bytes - 1 - i))) & 0xff) as u8;
        }
        self.pos += bytes;
    }

    #[inline]
    pub fn put_le64(&mut self, value: u64) { self.put_le(8, value); }
    #[inline]
    pub fn put_le32(&mut self, value: u32) { self.put_le(4, value as u64); }
    #[inline]
    pub fn put_le24(&mut self, value: u32) { self.put_le(3, value as u64); }
    #[inline]
    pub fn put_le16(&mut self, value: u32) { self.put_le(2, value as u64); }
    #[inline]
    pub fn put_be64(&mut self, value: u64) { self.put_be(8, value); }
    #[inline]
    pub fn put_be32(&mut self, value: u32) { self.put_be(4, value as u64); }
    #[inline]
    pub fn put_be24(&mut self, value: u32) { self.put_be(3, value as u64); }
    #[inline]
    pub fn put_be16(&mut self, value: u32) { self.put_be(2, value as u64); }
    #[inline]
    pub fn put_byte(&mut self, value: u32) { self.put_be(1, value as u64); }

    #[inline]
    pub fn put_le64u(&mut self, value: u64) { self.put_le_u(8, value); }
    #[inline]
    pub fn put_le32u(&mut self, value: u32) { self.put_le_u(4, value as u64); }
    #[inline]
    pub fn put_le24u(&mut self, value: u32) { self.put_le_u(3, value as u64); }
    #[inline]
    pub fn put_le16u(&mut self, value: u32) { self.put_le_u(2, value as u64); }
    #[inline]
    pub fn put_be64u(&mut self, value: u64) { self.put_be_u(8, value); }
    #[inline]
    pub fn put_be32u(&mut self, value: u32) { self.put_be_u(4, value as u64); }
    #[inline]
    pub fn put_be24u(&mut self, value: u32) { self.put_be_u(3, value as u64); }
    #[inline]
    pub fn put_be16u(&mut self, value: u32) { self.put_be_u(2, value as u64); }
    #[inline]
    pub fn put_byteu(&mut self, value: u32) { self.put_be_u(1, value as u64); }

    /// `bytestream2_skip_p`.
    pub fn skip_p(&mut self, size: u32) {
        if self.eof {
            return;
        }
        let left = self.buffer.len() - self.pos;
        let size2 = (size as usize).min(left);
        if size2 != size as usize {
            self.eof = true;
        }
        self.pos += size2;
    }

    /// `bytestream2_seek_p(p, offset, whence)`.
    pub fn seek_p(&mut self, offset: i32, whence: i32) -> i32 {
        const SEEK_SET: i32 = 0;
        const SEEK_CUR: i32 = 1;
        const SEEK_END: i32 = 2;
        self.eof = false;
        match whence {
            SEEK_CUR => {
                let left = (self.buffer.len() - self.pos) as i32;
                if left < offset {
                    self.eof = true;
                }
                let lo = -(self.pos as i32);
                let hi = left;
                let off = offset.clamp(lo, hi);
                self.pos = (self.pos as i32 + off) as usize;
            }
            SEEK_END => {
                if offset > 0 {
                    self.eof = true;
                }
                let lo = -(self.buffer.len() as i32);
                let off = offset.clamp(lo, 0);
                self.pos = (self.buffer.len() as i32 + off) as usize;
            }
            SEEK_SET => {
                if (self.buffer.len() as i32) < offset {
                    self.eof = true;
                }
                let hi = self.buffer.len() as i32;
                let off = offset.clamp(0, hi);
                self.pos = off as usize;
            }
            _ => return -22,
        }
        self.tell()
    }

    /// `bytestream2_put_buffer`.
    pub fn put_buffer(&mut self, src: &[u8]) -> u32 {
        if self.eof {
            return 0;
        }
        let left = self.buffer.len() - self.pos;
        let size2 = left.min(src.len());
        if size2 != src.len() {
            self.eof = true;
        }
        self.buffer[self.pos..self.pos + size2].copy_from_slice(&src[..size2]);
        self.pos += size2;
        size2 as u32
    }

    /// `bytestream2_put_bufferu`.
    pub fn put_bufferu(&mut self, src: &[u8]) -> u32 {
        let size = src.len().min(self.buffer.len() - self.pos);
        self.buffer[self.pos..self.pos + size].copy_from_slice(&src[..size]);
        self.pos += size;
        size as u32
    }

    /// `bytestream2_set_buffer`.
    pub fn set_buffer(&mut self, c: u8, size: u32) {
        if self.eof {
            return;
        }
        let left = self.buffer.len() - self.pos;
        let size2 = left.min(size as usize);
        if size2 != size as usize {
            self.eof = true;
        }
        for b in &mut self.buffer[self.pos..self.pos + size2] {
            *b = c;
        }
        self.pos += size2;
    }

    /// `bytestream2_set_bufferu`.
    pub fn set_bufferu(&mut self, c: u8, size: u32) {
        let size2 = (size as usize).min(self.buffer.len() - self.pos);
        for b in &mut self.buffer[self.pos..self.pos + size2] {
            *b = c;
        }
        self.pos += size2;
    }
}
