//! Small little-endian reader over [`AvioRead`] that preserves the C
//! `avio_rl16/rl32/r8` + `avio_skip` + `pb->eof_reached` semantics the
//! upstream APE demuxer relies on (short reads zero-fill the remainder and
//! latch EOF instead of erroring out immediately).

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_util::AVERROR_EOF;

pub(crate) struct ByteReader<'a> {
    io: &'a mut dyn AvioRead,
    eof: bool,
}

impl<'a> ByteReader<'a> {
    pub(crate) fn new(io: &'a mut dyn AvioRead) -> Self {
        Self { io, eof: false }
    }

    pub(crate) fn eof(&self) -> bool {
        self.eof
    }

    /// `avio_read`-style fill: returns the number of bytes read; a short
    /// read latches EOF and zero-fills the rest of `buf`.
    pub(crate) fn read(&mut self, buf: &mut [u8]) -> usize {
        let mut total = 0usize;
        while total < buf.len() {
            match self.io.avio_read(&mut buf[total..]) {
                Ok(0) => break,
                Ok(n) => total += n,
                Err(_) => {
                    self.eof = true;
                    break;
                }
            }
        }
        if total < buf.len() {
            self.eof = true;
            for b in &mut buf[total..] {
                *b = 0;
            }
        }
        total
    }

    pub(crate) fn r8(&mut self) -> u8 {
        let mut b = [0u8; 1];
        self.read(&mut b);
        b[0]
    }

    /// `avio_read()`: fill `buf`, but return `AVERROR_EOF` when nothing was
    /// consumed and the stream is at its end. `aviobuf.c` checks
    /// `avio_feof()` even for a zero-size request, so this differs from
    /// [`Self::read`], which models the `avio_r8`-style calls that never
    /// report an error.
    pub(crate) fn read_avio(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let n = self.read(buf);
        if n == 0 && (self.eof || self.io.avio_eof()) {
            return Err(AVERROR_EOF);
        }
        Ok(n)
    }

    pub(crate) fn rl16(&mut self) -> u16 {
        let mut b = [0u8; 2];
        self.read(&mut b);
        u16::from_le_bytes(b)
    }

    pub(crate) fn rl32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.read(&mut b);
        u32::from_le_bytes(b)
    }

    pub(crate) fn tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    pub(crate) fn size(&self) -> i64 {
        self.io.avio_size()
    }

    /// Reborrow the underlying stream (used when handing the same IO to a
    /// sub-parser such as the APE tag reader).
    pub(crate) fn io(&mut self) -> &mut dyn AvioRead {
        &mut *self.io
    }

    pub(crate) fn seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let ret = self.io.avio_seek(offset, whence);
        if ret.is_ok() {
            // avio_seek() clears eof_reached on success.
            self.eof = false;
        }
        ret
    }

    /// Port of `avio_skip`: seek forward when possible, otherwise read and
    /// discard. Returns false when the stream ended or errored first.
    pub(crate) fn skip(&mut self, n: u32) -> bool {
        if n == 0 {
            return true;
        }
        let n = i64::from(n);
        if self.io.avio_seek(n, 1).is_ok() {
            return true;
        }
        let mut left = n as usize;
        let mut tmp = [0u8; 1024];
        while left > 0 {
            let chunk = left.min(tmp.len());
            let got = self.read(&mut tmp[..chunk]);
            left -= got;
            if got < chunk {
                return false;
            }
        }
        true
    }
}
