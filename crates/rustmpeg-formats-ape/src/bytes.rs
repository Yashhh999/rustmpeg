//! Small little-endian reader over [`AvioRead`] that preserves the C
//! `avio_rl16/rl32/r8` + `avio_skip` + `pb->eof_reached` semantics the
//! upstream APE demuxer relies on (short reads zero-fill the remainder and
//! latch EOF instead of erroring out immediately).

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_util::AVERROR_EOF;

pub(crate) struct ByteReader<'a> {
    io: &'a mut dyn AvioRead,
    eof: bool,
    error: i32,
}

impl<'a> ByteReader<'a> {
    pub(crate) fn new(io: &'a mut dyn AvioRead) -> Self {
        Self {
            io,
            eof: false,
            error: 0,
        }
    }

    pub(crate) fn eof(&self) -> bool {
        self.eof
    }

    /// Latched `AVIOContext.error` (first hard read error, 0 if none).
    /// `avio_seek()` clears `eof_reached` but not `error`, exactly like C.
    pub(crate) fn error(&self) -> i32 {
        self.error
    }

    /// `avio_read`-style fill: returns the number of bytes read; a short
    /// read latches EOF/error and zero-fills the rest of `buf`.
    ///
    /// Once EOF is latched, C's `fill_buffer()` returns immediately without
    /// calling the protocol read again; the same holds here. A hard error is
    /// latched in `error` (first error wins) and reported by [`Self::read_avio`]
    /// when no bytes could be consumed, mirroring `avio_read()`'s
    /// `if (s->error) return s->error; if (avio_feof(s)) return AVERROR_EOF;`.
    pub(crate) fn read(&mut self, buf: &mut [u8]) -> usize {
        if self.eof {
            buf.fill(0);
            return 0;
        }
        let mut total = 0usize;
        while total < buf.len() {
            match self.io.avio_read(&mut buf[total..]) {
                Ok(0) => break,
                Ok(n) => total += n,
                Err(e) => {
                    if self.error == 0 {
                        self.error = e;
                    }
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
        if n == 0 {
            let error = self.error();
            if error != 0 {
                return Err(error);
            }
            if self.eof || self.io.avio_eof() {
                return Err(AVERROR_EOF);
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Memory IO with a scripted hard error once the cursor reaches `fail_at`.
    struct FaultIo {
        data: Vec<u8>,
        pos: usize,
        fail_at: Option<usize>,
        error: i32,
        reads: std::rc::Rc<std::cell::Cell<usize>>,
    }

    impl FaultIo {
        fn new(data: &[u8]) -> Self {
            Self {
                data: data.to_vec(),
                pos: 0,
                fail_at: None,
                error: -5,
                reads: std::rc::Rc::new(std::cell::Cell::new(0)),
            }
        }

        fn fail_at(mut self, at: usize, error: i32) -> Self {
            self.fail_at = Some(at);
            self.error = error;
            self
        }
    }

    impl AvioRead for FaultIo {
        fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            self.reads.set(self.reads.get() + 1);
            if self.fail_at.is_some_and(|at| self.pos >= at) {
                return Err(self.error);
            }
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let mut n = buf.len().min(self.data.len() - self.pos);
            if let Some(at) = self.fail_at {
                n = n.min(at.saturating_sub(self.pos));
            }
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            self.avio_read(buf)
        }

        fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
            let base = match whence {
                0 => 0i64,
                1 => self.pos as i64,
                2 => self.data.len() as i64,
                _ => return Err(-22),
            };
            let target = base.checked_add(offset).ok_or(-22)?;
            if target < 0 {
                return Err(-22);
            }
            self.pos = target as usize;
            Ok(target)
        }

        fn avio_tell(&mut self) -> i64 {
            self.pos as i64
        }

        fn avio_size(&self) -> i64 {
            self.data.len() as i64
        }

        fn avio_eof(&self) -> bool {
            self.pos >= self.data.len()
        }
    }

    #[test]
    fn hard_error_is_latched_and_surfaced_by_read_avio() {
        let io = FaultIo::new(b"abcdef").fail_at(2, -5);
        let reads = io.reads.clone();
        let mut io = io;
        let mut r = ByteReader::new(&mut io);
        let mut b = [0xAAu8; 4];
        // Raw read (avio_r8/avio_rl32 style) zero-fills the short read and
        // latches the error without returning it.
        assert_eq!(r.read(&mut b), 2);
        assert_eq!(&b, &[b'a', b'b', 0, 0]);
        assert!(r.eof());
        assert_eq!(r.error(), -5);
        // avio_read() returns the latched error when nothing can be consumed,
        // without calling the protocol again while EOF/error is latched.
        let calls_before = reads.get();
        assert_eq!(r.read_avio(&mut [0u8; 1]), Err(-5));
        assert_eq!(r.read_avio(&mut []), Err(-5));
        assert_eq!(reads.get(), calls_before);

        // avio_seek() clears eof_reached but not error, exactly like C.
        r.seek(0, 0).unwrap();
        assert!(!r.eof());
        assert_eq!(r.error(), -5);
    }

    #[test]
    fn partial_read_returns_count_and_clean_eof_is_eof() {
        let mut io = FaultIo::new(b"abcdef");
        let mut r = ByteReader::new(&mut io);
        let mut b = [0u8; 4];
        assert_eq!(r.read_avio(&mut b), Ok(4));
        assert_eq!(&b, b"abcd");
        let mut b2 = [0u8; 4];
        assert_eq!(r.read_avio(&mut b2), Ok(2));
        assert_eq!(&b2[..2], b"ef");
        assert_eq!(r.read_avio(&mut [0u8; 1]), Err(AVERROR_EOF));
        assert_eq!(r.error(), 0);
    }

    #[test]
    fn first_error_wins_and_no_io_after_eof() {
        let io = FaultIo::new(b"ab").fail_at(0, -5);
        let reads = io.reads.clone();
        let mut io = io;
        let mut r = ByteReader::new(&mut io);
        assert_eq!(r.read_avio(&mut [0u8; 1]), Err(-5));
        let calls = reads.get();
        // Once eof is latched, raw reads do not call the protocol again.
        assert_eq!(r.read(&mut [0u8; 4]), 0);
        assert_eq!(reads.get(), calls);
        assert_eq!(r.error(), -5);
    }

    #[test]
    fn seek_clears_eof_and_allows_reading_again() {
        let mut io = FaultIo::new(b"abc");
        let mut r = ByteReader::new(&mut io);
        let mut b = [0u8; 8];
        assert_eq!(r.read(&mut b), 3);
        assert!(r.eof());
        r.seek(0, 0).unwrap();
        let mut b2 = [0u8; 2];
        assert_eq!(r.read_avio(&mut b2), Ok(2));
        assert_eq!(&b2, b"ab");
    }
}
