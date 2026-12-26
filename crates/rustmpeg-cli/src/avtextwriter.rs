/*
 * Literal port of fftools/textformat/avtextwriters.h,
 * tw_stdout.c, tw_buffer.c, tw_avio.c from FFmpeg release/9.1.
 *
 * Mapping onto this workspace:
 * * `AVTextWriter` vtable -> [`WriterKind`] enum dispatch (same operations,
 *   same concrete writer set).  The C code stores function pointers in the
 *   writer and a `priv` blob in the context; Rust cannot borrow the
 *   formatter-owned output buffer and the writer vtable at the same time in
 *   the same shape, so the sink is owned by the context variant.
 * * `AVBPrint` (buffer writer) -> [`String`].
 * * `AVIOContext` (avio writer) -> [`AvioWriterSink`] (a file or an in-memory
 *   writable buffer).  The file path uses `std::fs::File` (the upstream
 *   `avio_open`/`avio_closep`/`avio_write`/`avio_w8`/`avio_vprintf` surface).
 * * `va_list` vprintf -> `std::fmt::Arguments` (`writer_vprintf` takes a
 *   pre-formatted string; [`AvTextWriterContext::writer_printf`] formats).
 * * `av_log` on invalid filename / open failure -> the same error code
 *   (`AVERROR(EINVAL)` = -22, `AVERROR(EIO)` = -5) is returned; the message
 *   is not emitted through libavutil logging.
 */

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use rustmpeg_format_core::avio::{AvioWrite, MemoryIo};

/// `AVTextWriter.name` / `WRITER_NAME`.
pub const WRITER_NAME_STDOUT: &str = "stdoutwriter";
pub const WRITER_NAME_BUFFER: &str = "bufferwriter";
pub const WRITER_NAME_AVIO: &str = "aviowriter";

/// Sink owned by an avio writer (`AVIOContext *avio_context`).
pub enum AvioWriterSink {
    /// Backed by an open file (the `avio_open(..., AVIO_FLAG_WRITE)` case).
    File(File),
    /// Backed by an in-memory writable AVIO buffer.
    Memory(MemoryIo),
}

impl AvioWriterSink {
    fn write_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        match self {
            Self::File(f) => f.write_all(bytes),
            Self::Memory(m) => {
                m.avio_write(bytes)
                    .map(|_| ())
                    .map_err(|_| io::Error::other("avio memory write failed"))
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::File(f) => f.flush(),
            Self::Memory(_) => Ok(()),
        }
    }
}

/// Concrete writer identity, mirroring the three `AVTextWriter` instances.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriterKind {
    /// `avtextwriter_stdout`
    Stdout,
    /// `avtextwriter_buffer`
    Buffer,
    /// `avtextwriter_avio`
    Avio,
}

impl WriterKind {
    /// `AVTextWriter.name`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Stdout => WRITER_NAME_STDOUT,
            Self::Buffer => WRITER_NAME_BUFFER,
            Self::Avio => WRITER_NAME_AVIO,
        }
    }
}

/// `AVTextWriterContext` (writer + priv).
pub struct AvTextWriterContext {
    /// `AVTextWriterContext.name` (the selected writer's name).
    pub name: &'static str,
    kind: WriterKind,
    inner: WriterInner,
    /// `IOWriterContext.close_on_uninit` (only meaningful for Avio).
    close_on_uninit: bool,
}

enum WriterInner {
    Stdout,
    Buffer(String),
    Avio(AvioWriterSink),
}

impl AvTextWriterContext {
    fn new(kind: WriterKind, inner: WriterInner, close_on_uninit: bool) -> Self {
        Self {
            name: kind.name(),
            kind,
            inner,
            close_on_uninit,
        }
    }

    /// The writer vtable identity.
    #[must_use]
    pub const fn kind(&self) -> WriterKind {
        self.kind
    }

    /// `writer_put_str()`.
    pub fn writer_put_str(&mut self, s: &str) {
        match &mut self.inner {
            WriterInner::Stdout => {
                print!("{s}");
            }
            WriterInner::Buffer(buf) => buf.push_str(s),
            WriterInner::Avio(sink) => {
                // io_put_str: avio_write(ctx->avio_context, str, strlen(str))
                let _ = sink.write_bytes(s.as_bytes());
            }
        }
    }

    /// `writer_w8()`.
    pub fn writer_w8(&mut self, b: u8) {
        match &mut self.inner {
            WriterInner::Stdout => {
                // stdout_w8: printf("%c", b)
                let mut out = io::stdout().lock();
                let _ = out.write_all(&[b]);
            }
            WriterInner::Buffer(buf) => buf.push(char::from(b)),
            WriterInner::Avio(sink) => {
                // io_w8: avio_w8(ctx->avio_context, b)
                let _ = sink.write_bytes(&[b]);
            }
        }
    }

    /// `writer_vprintf()` / `writer_printf()` equivalent.
    /// C takes a va_list; Rust takes already-formatted arguments.
    pub fn writer_vprintf(&mut self, args: std::fmt::Arguments<'_>) {
        match &mut self.inner {
            WriterInner::Stdout => {
                // stdout_vprintf: vprintf(fmt, vl)
                print!("{args}");
            }
            WriterInner::Buffer(buf) => {
                // buffer_vprintf: av_vbprintf(ctx->buffer, fmt, vl)
                use std::fmt::Write as _;
                let _ = std::fmt::write(buf, args);
            }
            WriterInner::Avio(sink) => {
                // io_vprintf: avio_vprintf(ctx->avio_context, fmt, vl)
                let s = args.to_string();
                let _ = sink.write_bytes(s.as_bytes());
            }
        }
    }

    /// Convenience printf-style helper (the common call shape).
    pub fn writer_printf(&mut self, args: std::fmt::Arguments<'_>) {
        self.writer_vprintf(args);
    }

    /// Access the underlying buffer (buffer writer only), mirroring the
    /// caller-owned `AVBPrint *buffer` passed to `avtextwriter_create_buffer`.
    #[must_use]
    pub fn buffer(&self) -> Option<&str> {
        match &self.inner {
            WriterInner::Buffer(buf) => Some(buf),
            _ => None,
        }
    }

    /// Mutable access to the underlying buffer (buffer writer only).
    pub fn buffer_mut(&mut self) -> Option<&mut String> {
        match &mut self.inner {
            WriterInner::Buffer(buf) => Some(buf),
            _ => None,
        }
    }

    /// Consume the context and return the buffered output (buffer writer),
    /// or `None` for non-buffer writers.  Mirrors "the caller owns the
    /// AVBPrint" by handing the accumulated string back.
    #[must_use]
    pub fn into_buffer(mut self) -> Option<String> {
        // Disarm file-close-on-drop; buffer needs no flush.  `self` is
        // consumed so Drop will observe the disarmed state.
        self.close_on_uninit = false;
        let inner = std::mem::replace(&mut self.inner, WriterInner::Buffer(String::new()));
        match inner {
            WriterInner::Buffer(buf) => Some(buf),
            other => {
                self.inner = other;
                None
            }
        }
    }

    /// `avtextwriter_context_close()` / `iowriter_uninit()`:
    /// for an avio file writer with `close_on_uninit`, flush+close the file.
    /// Returns 0 on success or a negative AVERROR on close/flush failure.
    pub fn close(mut self) -> i32 {
        self.uninit()
    }

    fn uninit(&mut self) -> i32 {
        if self.kind == WriterKind::Avio && self.close_on_uninit {
            if let WriterInner::Avio(sink) = &mut self.inner {
                // iowriter_uninit: avio_closep(&ctx->avio_context)
                return match sink.flush() {
                    Ok(()) => 0,
                    Err(_) => -5, // AVERROR(EIO)
                };
            }
        }
        0
    }
}

impl Drop for AvTextWriterContext {
    fn drop(&mut self) {
        // Best-effort close (mirrors avio_closep in uninit). The explicit
        // `close()` returns the status; Drop cannot.
        let _ = self.uninit();
        // Prevent double-close: only the File variant matters and flush is
        // idempotent; mark as closed.
        self.close_on_uninit = false;
    }
}

/// `avtextwriter_context_open()` for the stdout writer.
#[must_use]
pub fn avtextwriter_context_open_stdout() -> AvTextWriterContext {
    AvTextWriterContext::new(WriterKind::Stdout, WriterInner::Stdout, false)
}

/// `avtextwriter_create_stdout()`.
#[must_use]
pub fn avtextwriter_create_stdout() -> AvTextWriterContext {
    // C: avtextwriter_context_open(pwctx, &avtextwriter_stdout); return ret;
    avtextwriter_context_open_stdout()
}

/// `avtextwriter_create_buffer()`.
///
/// The C API takes an external `AVBPrint*`; the Rust port owns the buffer and
/// exposes it via [`AvTextWriterContext::buffer`] / [`AvTextWriterContext::into_buffer`].
#[must_use]
pub fn avtextwriter_create_buffer() -> AvTextWriterContext {
    AvTextWriterContext::new(WriterKind::Buffer, WriterInner::Buffer(String::new()), false)
}

/// Create a buffer writer preloaded with existing content (convenience for the
/// "caller-owned AVBPrint" case).
#[must_use]
pub fn avtextwriter_create_buffer_with(buffer: String) -> AvTextWriterContext {
    AvTextWriterContext::new(WriterKind::Buffer, WriterInner::Buffer(buffer), false)
}

/// `avtextwriter_create_avio()`.
///
/// `close_on_uninit` mirrors the C flag: when true, the sink is flushed/closed
/// on uninit (like `avtextwriter_create_file`); when false, the caller keeps
/// ownership semantics (we still own the sink in Rust, but we do not flush on
/// close beyond normal Drop of the underlying object).
#[must_use]
pub fn avtextwriter_create_avio(sink: AvioWriterSink, close_on_uninit: bool) -> AvTextWriterContext {
    AvTextWriterContext::new(WriterKind::Avio, WriterInner::Avio(sink), close_on_uninit)
}

/// `avtextwriter_create_file()`.
///
/// Returns the context on success or a negative AVERROR on failure:
/// - `-22` (`AVERROR(EINVAL)`) for a NULL/empty filename
/// - negative `AVERROR(EIO)`/errno-style code for open failure
pub fn avtextwriter_create_file(output_filename: &str) -> Result<AvTextWriterContext, i32> {
    // if (!output_filename || !output_filename[0]) { av_log(...); return AVERROR(EINVAL); }
    if output_filename.is_empty() {
        return Err(-22); // AVERROR(EINVAL)
    }
    // avio_open(&ctx->avio_context, output_filename, AVIO_FLAG_WRITE)
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(Path::new(output_filename))
        .map_err(|_| -5)?; // AVERROR(EIO) (upstream propagates avio_open error)

    // ctx->close_on_uninit = 1;
    Ok(AvTextWriterContext::new(
        WriterKind::Avio,
        WriterInner::Avio(AvioWriterSink::File(file)),
        true,
    ))
}

/// Open a writer by name (`avtextwriter_context_open` dispatch helper).
/// Upstream picks a concrete `AVTextWriter`; this helper mirrors that
/// selection for the writers ported in this module.
pub fn avtextwriter_context_open(name: &str) -> Option<AvTextWriterContext> {
    match name {
        WRITER_NAME_STDOUT => Some(avtextwriter_create_stdout()),
        WRITER_NAME_BUFFER => Some(avtextwriter_create_buffer()),
        // avio requires an output target; no default-constructible form.
        _ => None,
    }
}