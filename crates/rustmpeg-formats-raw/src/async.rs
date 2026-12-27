//! `libavformat/async.c` — the `async` URL protocol (asynchronous data
//! filling wrapper for input streams), FFmpeg release/9.1.
//!
//! The protocol wraps a nested URL (`async:<URL>`) and fills a 4 MiB ring
//! buffer from a background thread, decoupling the demuxer's reads from the
//! underlying I/O. Reads are served from the ring; seeks inside the buffered
//! window (plus a 4 MiB read-back region and a 256 KiB short-seek threshold)
//! are served without touching the nested URL, everything else issues a seek
//! request that the background thread executes.
//!
//! Ported literally:
//! - `RingBuffer` -> [`RingBuffer`] (the `AVFifo` is re-implemented as the
//!   private [`AvFifo`], a byte-exact port of the `libavutil/fifo.c` subset
//!   used here: `av_fifo_alloc2`, `av_fifo_can_read`, `av_fifo_can_write`,
//!   `av_fifo_peek`, `av_fifo_write_from_cb`, `av_fifo_drain2`,
//!   `av_fifo_reset2`);
//! - `ring_init`/`ring_destroy`/`ring_reset`/`ring_size`/`ring_space`/
//!   `ring_read`/`ring_write`/`ring_size_of_read_back`/`ring_drain` ->
//!   same-named functions;
//! - `wrapped_url_read` -> [`wrapped_url_read`];
//! - `async_check_interrupt` -> [`async_check_interrupt`];
//! - `async_buffer_task` -> [`async_buffer_task`];
//! - `async_open`/`async_close`/`async_read_internal`/`async_read`/
//!   `async_seek` -> same-named functions plus [`AsyncContext`] methods;
//! - `async_context_class` -> [`async_context_class`] (empty option table,
//!   like the C `options[] = {{NULL}}`).
//!
//! # Rust model
//!
//! * The C `URLContext *h` is flattened. The fields the protocol reads
//!   through `h` (`protocol_whitelist`, `protocol_blacklist`,
//!   `interrupt_callback`) are explicit arguments of [`async_open`];
//!   `h->is_streamed` is modelled by [`AsyncContext::is_streamed`].
//! * The nested [`URLContext`] is created and owned by the background
//!   thread: `rustmpeg-format-core`'s `URLContext` is `!Send` (its
//!   `AVIOInterruptCB` holds a `Box<dyn FnMut()>`), so it cannot be moved
//!   across threads. The background thread therefore opens the nested URL
//!   itself and reports `logical_size`/`is_streamed` back through a
//!   channel; the protocol registry is copied into the thread as a
//!   `Vec<&'static URLProtocol>` (the registry is immutable).
//! * The C `pthread_mutex_t`/`pthread_cond_t` pair is a `Mutex<SharedState>`
//!   plus two `Condvar`s. `abort_request` is an `AtomicI32` (as in C).
//! * The interrupt callback type is [`AsyncInterruptFn`]
//!   (`Box<dyn FnMut() -> i32 + Send>`); the C callback is invoked from
//!   both threads, so it must be `Send`. `rustmpeg-format-core`'s
//!   `AVIOInterruptCB` callback is not `Send`, hence the separate type.
//!
//! # Upstream quirks preserved (bit-exact, do not "fix")
//!
//! * `async_seek`'s fast path is *not* mutex-protected in C (only the slow
//!   path locks). The port decides under the lock and releases it before
//!   executing the fast path (see [`async_seek`]); the background thread
//!   never touches `logical_pos`, so the decision is stable.
//! * `async_read_internal(h, NULL, n)` (fast forward seek) loops until `n`
//!   bytes were skipped or EOF; `async_read_internal(h, buf, n)` returns
//!   after the first ring chunk (`read_complete = !dest`).
//! * `ring_read` peeks at `read_pos` without consuming, then advances
//!   `read_pos`; once `read_pos > read_back_capacity` the FIFO is drained
//!   and `read_pos` clamped to `read_back_capacity`.
//! * `async_seek` returns `logical_size` for `AVSEEK_SIZE` *before* any
//!   locking/validation, and `EINVAL` for negative positions, unknown
//!   whence, unseekable (`logical_size <= 0`) and beyond-EOF slow seeks.
//! * `async_seek`'s slow path sets `logical_pos = seek_ret` only when
//!   `seek_ret >= 0`; a negative seek result leaves `logical_pos` untouched
//!   but is still returned.
//!
//! # Documented deviations / limits
//!
//! * `av_log()` diagnostics are not emitted (this crate has no log context).
//! * The C `AVDictionary **options` argument is not modelled: the async
//!   protocol has no private options, and `rustmpeg-format-core`'s
//!   `ffurl_open_whitelist()` takes neither an options dict nor an
//!   interrupt callback (the whitelist/blacklist are forwarded explicitly,
//!   the interrupt callback is the [`AsyncInterruptFn`] argument).
//! * The nested URL is opened *inside* the background thread (see above),
//!   so `ffurl_open_whitelist()`'s error is reported through the channel.
//!   `ffurl_size()`/`is_streamed` are read there too.
//! * The background thread holds the state lock while calling
//!   `ffurl_read2()`/`ffurl_seek2()` (C releases the mutex around
//!   `ring_write`). For the only nested protocols this crate can open
//!   (`file`, `mem`) the I/O is non-blocking, so this is unobservable; it
//!   would matter for a blocking network protocol.
//! * `ff_thread_setname("async")` is modelled by naming the OS thread
//!   `"async"`.
//! * `pthread_create` failure maps to `AVERROR(EAGAIN)`; `pthread_*`
//!   init/join failures are unreachable with Rust's `Mutex`/`Condvar`/
//!   `JoinHandle`.
//! * `ring_init`'s `AVERROR(ENOMEM)` is only reachable on capacity
//!   overflow (Rust aborts on OOM).
//! * A context must not be used before a successful open (C would
//!   segfault; the port returns `AVERROR(EINVAL)`), nor re-opened, nor
//!   used after [`AsyncContext::close`].
//! * The C `#if 0` self-test (`async-test` protocol, `main`) is not ported.
//! * The interrupt callback is invoked while the state mutex is held (as
//!   in C); a callback that re-enters the same [`AsyncContext`] deadlocks.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::too_many_arguments,
    clippy::manual_range_contains,
    clippy::unnecessary_map_or,
    clippy::trivially_copy_pass_by_ref,
    clippy::default_constructed_unit_structs,
    clippy::unnecessary_cast,
    clippy::needless_range_loop,
    clippy::missing_fields_in_debug
)]

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use rustmpeg_format_core::avio::{AVSEEK_FORCE, AVSEEK_SIZE, AvioRead};
use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_SET};
use rustmpeg_format_core::url::{
    URLContext, URLProtocol, UrlProtocolRegistry, ffurl_close, ffurl_open_whitelist,
    ffurl_read2, ffurl_seek2, ffurl_size,
};
use rustmpeg_util::avstring::av_strstart;
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_EXIT, averror};
use rustmpeg_util::opt::AVClass;
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(ENOSPC)`.
const AVERROR_ENOSPC: i32 = averror(28);
/// `AVERROR(EAGAIN)` (used for the `pthread_create` failure path).
const AVERROR_EAGAIN: i32 = averror(11);

/// `BUFFER_CAPACITY` (4 MiB).
pub const BUFFER_CAPACITY: u32 = 4 * 1024 * 1024;
/// `READ_BACK_CAPACITY` (4 MiB).
pub const READ_BACK_CAPACITY: i32 = 4 * 1024 * 1024;
/// `SHORT_SEEK_THRESHOLD` (256 KiB).
pub const SHORT_SEEK_THRESHOLD: i32 = 256 * 1024;

/// Byte-exact port of the `AVFifo` subset used by `async.c`
/// (`libavutil/fifo.c`, release/9.1). `elem_size == 1`, no auto-grow.
struct AvFifo {
    /// `uint8_t *buffer`.
    buffer: Vec<u8>,
    /// `size_t nb_elems`.
    nb_elems: usize,
    /// `size_t offset_r`.
    offset_r: usize,
    /// `size_t offset_w`.
    offset_w: usize,
    /// `int is_empty` (disambiguates `offset_r == offset_w`).
    is_empty: bool,
}

impl AvFifo {
    /// `av_fifo_alloc2(nb_elems, 1, 0)`.
    fn alloc(nb_elems: usize) -> Self {
        Self {
            buffer: vec![0u8; nb_elems],
            nb_elems,
            offset_r: 0,
            offset_w: 0,
            is_empty: true,
        }
    }

    /// `av_fifo_can_read()`.
    fn can_read(&self) -> usize {
        if self.offset_w <= self.offset_r && !self.is_empty {
            self.nb_elems - self.offset_r + self.offset_w
        } else {
            self.offset_w - self.offset_r
        }
    }

    /// `av_fifo_can_write()`.
    fn can_write(&self) -> usize {
        self.nb_elems - self.can_read()
    }

    /// `av_fifo_reset2()`.
    fn reset(&mut self) {
        self.offset_r = 0;
        self.offset_w = 0;
        self.is_empty = true;
    }

    /// `av_fifo_drain2()`.
    fn drain(&mut self, size: usize) {
        let cur_size = self.can_read();
        assert!(cur_size >= size, "av_assert0(cur_size >= size)");
        if cur_size == size {
            self.is_empty = true;
        }
        if self.offset_r >= self.nb_elems - size {
            self.offset_r -= self.nb_elems - size;
        } else {
            self.offset_r += size;
        }
    }

    /// `av_fifo_peek()` (no write callback, `ret == 0` on success).
    fn peek(&self, dest: &mut [u8], offset: usize) -> i32 {
        let mut to_read = dest.len();
        let can_read = self.can_read();
        if offset > can_read || to_read > can_read - offset {
            return AVERROR_EINVAL;
        }
        let mut offset_r = if self.offset_r >= self.nb_elems - offset {
            self.offset_r - (self.nb_elems - offset)
        } else {
            self.offset_r + offset
        };
        let mut dest_off = 0;
        while to_read > 0 {
            let len = (self.nb_elems - offset_r).min(to_read);
            dest[dest_off..dest_off + len]
                .copy_from_slice(&self.buffer[offset_r..offset_r + len]);
            offset_r += len;
            if offset_r >= self.nb_elems {
                offset_r = 0;
            }
            to_read -= len;
            dest_off += len;
        }
        0
    }

    /// `av_fifo_write_from_cb()` / `fifo_write_common()`.
    ///
    /// `nb_elems` is the maximum number of bytes to write on entry and the
    /// number actually written on exit (C updates `*nb_elems`). The
    /// callback may be invoked several times; it receives the free space
    /// and returns the number of bytes written (>= 0) or a negative
    /// `AVERROR`.
    fn write_from_cb<F>(&mut self, nb_elems: &mut usize, mut read_cb: F) -> i32
    where
        F: FnMut(&mut [u8]) -> i32,
    {
        let mut to_write = *nb_elems;
        // fifo_check_space(): no AV_FIFO_FLAG_AUTO_GROW, so a full FIFO
        // returns AVERROR(ENOSPC) (ring_write asserts this cannot happen).
        if to_write > self.can_write() {
            return AVERROR_ENOSPC;
        }
        let mut offset_w = self.offset_w;
        let mut ret: i32 = 0;
        while to_write > 0 {
            let mut len = (self.nb_elems - offset_w).min(to_write);
            {
                let wptr = &mut self.buffer[offset_w..offset_w + len];
                let written = read_cb(wptr);
                if written < 0 {
                    ret = written;
                    break;
                }
                len = written as usize;
                if len == 0 {
                    break;
                }
            }
            offset_w += len;
            if offset_w >= self.nb_elems {
                offset_w = 0;
            }
            to_write -= len;
        }
        self.offset_w = offset_w;
        if *nb_elems != to_write {
            self.is_empty = false;
        }
        *nb_elems -= to_write;
        ret
    }
}

impl Default for AvFifo {
    fn default() -> Self {
        Self {
            buffer: Vec::new(),
            nb_elems: 0,
            offset_r: 0,
            offset_w: 0,
            is_empty: true,
        }
    }
}

/// `RingBuffer` (C struct). The `AVFifo` is the private [`AvFifo`].
pub struct RingBuffer {
    /// `AVFifo *fifo`.
    fifo: AvFifo,
    /// `int read_back_capacity`.
    read_back_capacity: i32,
    /// `int read_pos`.
    read_pos: i32,
}

impl Default for RingBuffer {
    fn default() -> Self {
        Self {
            fifo: AvFifo::default(),
            read_back_capacity: 0,
            read_pos: 0,
        }
    }
}

/// `ring_init()`: allocate a `capacity + read_back_capacity` byte FIFO.
///
/// Returns 0, or `AVERROR(ENOMEM)` when `capacity + read_back_capacity`
/// overflows `unsigned int` (the C allocation-failure path is otherwise
/// unreachable: Rust aborts on OOM).
pub fn ring_init(ring: &mut RingBuffer, capacity: u32, read_back_capacity: i32) -> i32 {
    // memset(ring, 0, sizeof(RingBuffer));
    *ring = RingBuffer::default();
    // C computes `capacity + read_back_capacity` in unsigned int (32-bit).
    let Some(total) = capacity.checked_add(read_back_capacity as u32) else {
        return AVERROR_ENOMEM;
    };
    ring.fifo = AvFifo::alloc(total as usize);
    ring.read_back_capacity = read_back_capacity;
    0
}

/// `ring_destroy()`: free the FIFO (Rust drop).
pub fn ring_destroy(ring: &mut RingBuffer) {
    *ring = RingBuffer::default();
}

/// `ring_reset()`.
pub fn ring_reset(ring: &mut RingBuffer) {
    ring.fifo.reset();
    ring.read_pos = 0;
}

/// `ring_size()`: readable bytes from `read_pos` onwards.
pub fn ring_size(ring: &RingBuffer) -> i32 {
    (ring.fifo.can_read() as i64 - ring.read_pos as i64) as i32
}

/// `ring_space()`: writable bytes in the FIFO.
pub fn ring_space(ring: &RingBuffer) -> i32 {
    ring.fifo.can_write() as i32
}

/// `ring_read()`: peek `buf_size` bytes at `read_pos` (without consuming),
/// advance `read_pos`, and drain the FIFO once the read-back window is
/// exceeded. `dest == None` skips without copying (fast forward seek).
pub fn ring_read(ring: &mut RingBuffer, dest: Option<&mut [u8]>, buf_size: i32) -> i32 {
    let mut ret: i32 = 0;
    assert!(
        buf_size <= ring_size(ring),
        "av_assert2(buf_size <= ring_size(ring))"
    );
    if let Some(d) = dest {
        ret = ring.fifo.peek(d, ring.read_pos as usize);
    }
    ring.read_pos += buf_size;
    if ring.read_pos > ring.read_back_capacity {
        ring.fifo
            .drain((ring.read_pos - ring.read_back_capacity) as usize);
        ring.read_pos = ring.read_back_capacity;
    }
    ret
}

/// `wrapped_url_read()`: the `AVFifoCB` that reads from the nested URL.
///
/// `inner_io_error` is `c->inner_io_error`: set to the negative read error
/// (or 0). Returns `(inner_io_error, written)` — C returns the error code
/// and updates `*size` with the number of bytes written.
fn wrapped_url_read(
    inner: &mut URLContext,
    inner_io_error: &mut i32,
    buf: &mut [u8],
) -> (i32, usize) {
    let ret = ffurl_read2(inner, buf);
    let written = if ret > 0 { ret as usize } else { 0 };
    *inner_io_error = if ret < 0 { ret } else { 0 };
    (*inner_io_error, written)
}

/// `ring_write()`: fill the ring from the nested URL (at most `size` bytes).
///
/// Returns the number of bytes written (>= 0) or a negative `AVERROR`.
fn ring_write(
    ring: &mut RingBuffer,
    inner: &mut URLContext,
    inner_io_error: &mut i32,
    size: usize,
) -> i32 {
    assert!(
        size <= ring_space(ring) as usize,
        "av_assert2(size <= ring_space(ring))"
    );
    let mut nb_elems = size;
    let ret = ring.fifo.write_from_cb(&mut nb_elems, |buf| {
        let (err, written) = wrapped_url_read(inner, inner_io_error, buf);
        if err < 0 {
            err
        } else {
            written as i32
        }
    });
    if ret < 0 {
        return ret;
    }
    nb_elems as i32
}

/// `ring_size_of_read_back()`.
pub fn ring_size_of_read_back(ring: &RingBuffer) -> i32 {
    ring.read_pos
}

/// `ring_drain()`: move `read_pos` by `offset` (negative = backwards).
pub fn ring_drain(ring: &mut RingBuffer, offset: i32) -> i32 {
    assert!(
        offset >= -ring_size_of_read_back(ring),
        "av_assert2(offset >= -ring_size_of_read_back(ring))"
    );
    assert!(
        offset <= ring_size(ring),
        "av_assert2(offset <= ring_size(ring))"
    );
    ring.read_pos += offset;
    0
}

/// `AVIOInterruptCB` callback usable from both async threads.
///
/// The C `AVIOInterruptCB.callback` is `int (*)(void *opaque)` and is
/// invoked from the main and the background thread; `rustmpeg-format-core`'s
/// `InterruptFn` is not `Send`, so the async protocol takes this separate
/// `Send` type.
pub type AsyncInterruptFn = Box<dyn FnMut() -> i32 + Send + 'static>;

/// The shared state protected by `mutex` (C `AsyncContext` fields minus the
/// flattened `URLContext` fields and the thread/condvar handles).
struct SharedState {
    /// `RingBuffer ring`.
    ring: RingBuffer,
    /// `int seek_request`.
    seek_request: i32,
    /// `int64_t seek_pos`.
    seek_pos: i64,
    /// `int seek_whence`.
    seek_whence: i32,
    /// `int seek_completed`.
    seek_completed: i32,
    /// `int64_t seek_ret`.
    seek_ret: i64,
    /// `int inner_io_error`.
    inner_io_error: i32,
    /// `int io_error`.
    io_error: i32,
    /// `int io_eof_reached`.
    io_eof_reached: i32,
    /// `int64_t logical_pos`.
    logical_pos: i64,
    /// `int64_t logical_size`.
    logical_size: i64,
    /// `atomic_int abort_request`.
    abort_request: AtomicI32,
    /// `AVIOInterruptCB interrupt_callback` (the wrapped parent callback).
    interrupt_callback: Option<AsyncInterruptFn>,
}

impl Default for SharedState {
    fn default() -> Self {
        Self {
            ring: RingBuffer::default(),
            seek_request: 0,
            seek_pos: 0,
            seek_whence: 0,
            seek_completed: 0,
            seek_ret: 0,
            inner_io_error: 0,
            io_error: 0,
            io_eof_reached: 0,
            logical_pos: 0,
            logical_size: 0,
            abort_request: AtomicI32::new(0),
            interrupt_callback: None,
        }
    }
}

/// `pthread_mutex_t` + the two `pthread_cond_t`s.
struct AsyncShared {
    state: Mutex<SharedState>,
    cond_wakeup_main: Condvar,
    cond_wakeup_background: Condvar,
}

/// `AsyncContext` (C struct, flattened `URLContext` fields).
///
/// Create with [`AsyncContext::new`] + [`AsyncContext::open2`] (or the
/// [`AsyncContext::open`] convenience), then use [`AsyncContext::read`] /
/// [`AsyncContext::seek`] and [`AsyncContext::close`]. Dropping an open
/// context closes it (safety net; C requires an explicit `url_close`).
pub struct AsyncContext {
    shared: Arc<AsyncShared>,
    /// `pthread_t async_buffer_thread` (None before open / after close).
    thread: Option<JoinHandle<()>>,
    /// `h->is_streamed` (copied from the nested URLContext at open).
    is_streamed: bool,
}

impl std::fmt::Debug for AsyncContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.shared.state.lock().unwrap();
        f.debug_struct("AsyncContext")
            .field("logical_pos", &state.logical_pos)
            .field("logical_size", &state.logical_size)
            .field("io_eof_reached", &state.io_eof_reached)
            .field("io_error", &state.io_error)
            .field("is_streamed", &self.is_streamed)
            .field("open", &self.thread.is_some())
            .finish()
    }
}

impl AsyncContext {
    /// A zeroed context (C `av_mallocz(priv_data_size)`), not yet open.
    #[must_use]
    pub fn new() -> Self {
        Self {
            shared: Arc::new(AsyncShared {
                state: Mutex::new(SharedState::default()),
                cond_wakeup_main: Condvar::new(),
                cond_wakeup_background: Condvar::new(),
            }),
            thread: None,
            is_streamed: false,
        }
    }

    /// [`AsyncContext::open_with_interrupt`] with no interrupt callback.
    ///
    /// # Errors
    ///
    /// Returns the negative `AVERROR` from [`async_open`].
    pub fn open(
        url: &str,
        flags: i32,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        Self::open_with_interrupt(url, flags, None, registry)
    }

    /// Open `url` (with the `async:` prefix stripped by [`async_open`]) and
    /// return the context.
    ///
    /// # Errors
    ///
    /// Returns the negative `AVERROR` from [`async_open`].
    pub fn open_with_interrupt(
        url: &str,
        flags: i32,
        interrupt_callback: Option<AsyncInterruptFn>,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        let mut c = Self::new();
        let ret = async_open(
            &mut c,
            url,
            flags,
            None,
            None,
            interrupt_callback,
            registry,
        );
        if ret < 0 {
            Err(ret)
        } else {
            Ok(c)
        }
    }

    /// [`async_open`] on an existing context.
    pub fn open2(
        &mut self,
        url: &str,
        flags: i32,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
        interrupt_callback: Option<AsyncInterruptFn>,
        registry: &UrlProtocolRegistry,
    ) -> i32 {
        async_open(
            self,
            url,
            flags,
            whitelist,
            blacklist,
            interrupt_callback,
            registry,
        )
    }

    /// `async_read()`: read up to `buf.len()` bytes from the ring.
    pub fn read(&mut self, buf: &mut [u8]) -> i32 {
        async_read(self, buf)
    }

    /// `async_seek()`: seek in the logical stream.
    pub fn seek(&mut self, pos: i64, whence: i32) -> i64 {
        async_seek(self, pos, whence)
    }

    /// `async_close()`: abort the background thread, join it and close the
    /// nested URL. Returns 0 (C always returns 0).
    pub fn close(&mut self) -> i32 {
        async_close(self)
    }

    /// `c->logical_pos`.
    #[must_use]
    pub fn logical_pos(&self) -> i64 {
        self.shared.state.lock().unwrap().logical_pos
    }

    /// `c->logical_size`.
    #[must_use]
    pub fn logical_size(&self) -> i64 {
        self.shared.state.lock().unwrap().logical_size
    }

    /// `h->is_streamed`.
    #[must_use]
    pub fn is_streamed(&self) -> bool {
        self.is_streamed
    }

    /// `c->io_eof_reached`.
    #[must_use]
    pub fn eof_reached(&self) -> bool {
        self.shared.state.lock().unwrap().io_eof_reached != 0
    }

    /// `c->io_error`.
    #[must_use]
    pub fn io_error(&self) -> i32 {
        self.shared.state.lock().unwrap().io_error
    }

    /// Whether the context has a live background thread.
    #[must_use]
    fn is_open(&self) -> bool {
        self.thread.is_some()
    }
}

impl Default for AsyncContext {
    fn default() -> Self {
        Self::new()
    }
}

/// `async_check_interrupt()`: check `abort_request`, then the wrapped
/// parent interrupt callback (setting `abort_request` when it fires).
fn async_check_interrupt(state: &mut SharedState) -> i32 {
    if state.abort_request.load(Ordering::SeqCst) != 0 {
        return 1;
    }
    let interrupted = match state.interrupt_callback.as_mut() {
        Some(f) => f(),
        None => 0,
    };
    if interrupted != 0 {
        state.abort_request.store(1, Ordering::SeqCst);
    }
    state.abort_request.load(Ordering::SeqCst)
}

/// `async_buffer_task()`: the background thread body.
///
/// Owns the nested [`URLContext`] (see module docs). On exit it closes the
/// nested URL (C's `async_close` does this after `pthread_join`).
fn async_buffer_task(mut inner: URLContext, shared: Arc<AsyncShared>) {
    // ff_thread_setname("async"); — the OS thread is named "async" by the
    // caller.
    loop {
        let mut state = shared.state.lock().unwrap();
        if async_check_interrupt(&mut state) != 0 {
            state.io_eof_reached = 1;
            state.io_error = AVERROR_EXIT;
            shared.cond_wakeup_main.notify_one();
            drop(state);
            break;
        }

        if state.seek_request != 0 {
            let seek_ret = ffurl_seek2(&mut inner, state.seek_pos, state.seek_whence);
            if seek_ret >= 0 {
                state.io_eof_reached = 0;
                state.io_error = 0;
                ring_reset(&mut state.ring);
            }
            state.seek_completed = 1;
            state.seek_ret = seek_ret;
            state.seek_request = 0;
            shared.cond_wakeup_main.notify_one();
            drop(state);
            continue;
        }

        let fifo_space = ring_space(&state.ring);
        if state.io_eof_reached != 0 || fifo_space <= 0 {
            shared.cond_wakeup_main.notify_one();
            state = shared.cond_wakeup_background.wait(state).unwrap();
            drop(state);
            continue;
        }
        // C unlocks the mutex here and calls ring_write() without it; the
        // port keeps the lock (see module docs).
        let to_copy = 4096.min(fifo_space as usize);
        let ret = {
            let SharedState {
                ring,
                inner_io_error,
                ..
            } = &mut *state;
            ring_write(ring, &mut inner, inner_io_error, to_copy)
        };
        if ret <= 0 {
            state.io_eof_reached = 1;
            if state.inner_io_error < 0 {
                state.io_error = state.inner_io_error;
            }
        }
        shared.cond_wakeup_main.notify_one();
        drop(state);
    }
    // C: pthread_join() returns, then async_close() calls ffurl_closep().
    let _ = ffurl_close(inner);
}

/// `async_open()`: the protocol open callback.
///
/// `whitelist`/`blacklist` are the parent `URLContext`'s
/// `protocol_whitelist`/`protocol_blacklist`, forwarded to the nested
/// `ffurl_open_whitelist()` exactly like C. `interrupt_callback` is the
/// parent's `AVIOInterruptCB` (wrapped by C into `async_check_interrupt`).
///
/// Returns 0 or a negative `AVERROR`.
pub fn async_open(
    c: &mut AsyncContext,
    arg: &str,
    flags: i32,
    whitelist: Option<&str>,
    blacklist: Option<&str>,
    interrupt_callback: Option<AsyncInterruptFn>,
    registry: &UrlProtocolRegistry,
) -> i32 {
    // av_strstart(arg, "async:", &arg);
    let url = match av_strstart(arg, "async:") {
        Some(n) => &arg[n..],
        None => arg,
    };

    {
        let mut state = c.shared.state.lock().unwrap();
        let ret = ring_init(&mut state.ring, BUFFER_CAPACITY, READ_BACK_CAPACITY);
        if ret < 0 {
            return ret;
        }
        state.interrupt_callback = interrupt_callback;
        state.logical_size = 0;
        state.logical_pos = 0;
        state.seek_request = 0;
        state.seek_pos = 0;
        state.seek_whence = 0;
        state.seek_completed = 0;
        state.seek_ret = 0;
        state.inner_io_error = 0;
        state.io_error = 0;
        state.io_eof_reached = 0;
        state.abort_request.store(0, Ordering::SeqCst);
    }

    // The registry is immutable: copy the protocol list into the thread.
    let protocols: Vec<&'static URLProtocol> = registry.protocols().to_vec();
    let url = url.to_string();
    let whitelist = whitelist.map(str::to_string);
    let blacklist = blacklist.map(str::to_string);
    let (tx, rx) = std::sync::mpsc::channel();
    let shared = Arc::clone(&c.shared);

    // pthread_create(&c->async_buffer_thread, NULL, async_buffer_task, h);
    let handle = match thread::Builder::new()
        .name("async".to_string())
        .spawn(move || {
            let mut reg = UrlProtocolRegistry::new();
            for prot in protocols {
                reg.register(prot);
            }
            // ffurl_open_whitelist(&c->inner, arg, flags, &interrupt_callback,
            //                      options, h->protocol_whitelist,
            //                      h->protocol_blacklist, h)
            match ffurl_open_whitelist(
                &url,
                flags,
                whitelist.as_deref(),
                blacklist.as_deref(),
                &reg,
            ) {
                Ok(mut inner) => {
                    // c->logical_size = ffurl_size(c->inner);
                    // h->is_streamed  = c->inner->is_streamed;
                    let logical_size = ffurl_size(&mut inner);
                    let is_streamed = inner.is_streamed;
                    if tx.send(Ok((logical_size, is_streamed))).is_err() {
                        // Receiver gone: close and exit.
                        let _ = ffurl_close(inner);
                        return;
                    }
                    async_buffer_task(inner, shared);
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                }
            }
        }) {
        Ok(h) => h,
        // pthread_create failed: AVERROR(ret).
        Err(_) => return AVERROR_EAGAIN,
    };

    match rx.recv() {
        Ok(Ok((logical_size, is_streamed))) => {
            let mut state = c.shared.state.lock().unwrap();
            state.logical_size = logical_size;
            drop(state);
            c.is_streamed = is_streamed;
            c.thread = Some(handle);
            0
        }
        Ok(Err(e)) => {
            let _ = handle.join();
            c.thread = None;
            e
        }
        Err(_) => {
            let _ = handle.join();
            c.thread = None;
            AVERROR_EINVAL
        }
    }
}

/// `async_close()`: abort + join the background thread, close the nested
/// URL and free the ring. Returns 0 (C always returns 0).
pub fn async_close(c: &mut AsyncContext) -> i32 {
    {
        let state = c.shared.state.lock().unwrap();
        state.abort_request.store(1, Ordering::SeqCst);
    }
    c.shared.cond_wakeup_background.notify_one();
    if let Some(handle) = c.thread.take() {
        // pthread_join(c->async_buffer_thread, NULL);
        let _ = handle.join();
    }
    // C: pthread_cond_destroy x2, pthread_mutex_destroy,
    //    ffurl_closep(&c->inner), ring_destroy(&c->ring).
    // The background thread closed the nested URL before exiting; the
    // Mutex/Condvar/ring are dropped with the AsyncContext.
    0
}

/// `async_read_internal()`: the shared read/skip loop.
///
/// `dest == None` is the fast-forward seek variant (`read_complete =
/// !dest`): it loops until `size` bytes were skipped or EOF. `dest == Some`
/// returns after the first ring chunk.
///
/// Returns the number of bytes read/skipped (>= 0) or a negative `AVERROR`.
pub fn async_read_internal(
    c: &AsyncContext,
    dest: Option<&mut [u8]>,
    size: i32,
) -> i32 {
    if !c.is_open() {
        return AVERROR_EINVAL;
    }
    let read_complete = dest.is_none();
    let mut to_read = size;
    let mut ret: i32 = 0;
    let mut dest_off = 0usize;
    let mut dest = dest;

    let mut state = c.shared.state.lock().unwrap();
    while to_read > 0 {
        if async_check_interrupt(&mut state) != 0 {
            ret = AVERROR_EXIT;
            break;
        }
        let fifo_size = ring_size(&state.ring);
        let to_copy = to_read.min(fifo_size);
        if to_copy > 0 {
            if let Some(d) = dest.as_deref_mut() {
                ring_read(
                    &mut state.ring,
                    Some(&mut d[dest_off..dest_off + to_copy as usize]),
                    to_copy,
                );
            } else {
                ring_read(&mut state.ring, None, to_copy);
            }
            dest_off += to_copy as usize;
            state.logical_pos += to_copy as i64;
            to_read -= to_copy;
            ret = size - to_read;
            if to_read <= 0 || !read_complete {
                break;
            }
        } else if state.io_eof_reached != 0 {
            if ret <= 0 {
                ret = if state.io_error != 0 {
                    state.io_error
                } else {
                    AVERROR_EOF
                };
            }
            break;
        }
        c.shared.cond_wakeup_background.notify_one();
        state = c.shared.cond_wakeup_main.wait(state).unwrap();
    }
    c.shared.cond_wakeup_background.notify_one();
    ret
}

/// `async_read()`: the protocol read callback.
pub fn async_read(c: &mut AsyncContext, buf: &mut [u8]) -> i32 {
    let size = buf.len() as i32;
    async_read_internal(c, Some(buf), size)
}

/// The fast-path decision of [`async_seek`].
enum SeekAction {
    /// `new_logical_pos == logical_pos`: return the current position.
    Return(i64),
    /// Buffered window: `pos_delta` bytes relative to `logical_pos`.
    Fast {
        pos_delta: i32,
        new_logical_pos: i64,
    },
    /// Slow seek: request the background thread to seek here.
    Slow(i64),
}

/// `async_seek()`: the protocol seek callback.
///
/// C computes the fast-path decision without the mutex and only locks for
/// the slow path; the port reads the decision under the lock, releases it,
/// and then executes the fast path (the background thread never touches
/// `logical_pos`, so the decision is stable).
pub fn async_seek(c: &mut AsyncContext, pos: i64, whence: i32) -> i64 {
    if !c.is_open() {
        return i64::from(AVERROR_EINVAL);
    }
    let action = {
        let state = c.shared.state.lock().unwrap();
        if whence == AVSEEK_SIZE {
            // av_log(h, AV_LOG_TRACE, "async_seek: AVSEEK_SIZE: ...");
            return state.logical_size;
        }
        let new_logical_pos = if whence == SEEK_CUR {
            // av_log(h, AV_LOG_TRACE, "async_seek: ...");
            pos.wrapping_add(state.logical_pos)
        } else if whence == SEEK_SET {
            // av_log(h, AV_LOG_TRACE, "async_seek: ...");
            pos
        } else {
            return i64::from(AVERROR_EINVAL);
        };
        if new_logical_pos < 0 {
            return i64::from(AVERROR_EINVAL);
        }

        let fifo_size = ring_size(&state.ring);
        let fifo_size_of_read_back = ring_size_of_read_back(&state.ring);
        if new_logical_pos == state.logical_pos {
            /* current position */
            SeekAction::Return(state.logical_pos)
        } else if new_logical_pos
            >= state.logical_pos - fifo_size_of_read_back as i64
            && new_logical_pos
                < state.logical_pos + fifo_size as i64 + SHORT_SEEK_THRESHOLD as i64
        {
            let pos_delta = (new_logical_pos - state.logical_pos) as i32;
            /* fast seek */
            SeekAction::Fast {
                pos_delta,
                new_logical_pos,
            }
        } else if state.logical_size <= 0 {
            /* can not seek */
            return i64::from(AVERROR_EINVAL);
        } else if new_logical_pos > state.logical_size {
            /* beyond end */
            return i64::from(AVERROR_EINVAL);
        } else {
            SeekAction::Slow(new_logical_pos)
        }
    };

    match action {
        SeekAction::Return(logical_pos) => logical_pos,
        SeekAction::Fast {
            pos_delta,
            new_logical_pos,
        } => {
            if pos_delta > 0 {
                // fast seek forwards
                let _ = async_read_internal(c, None, pos_delta);
                c.shared.state.lock().unwrap().logical_pos
            } else {
                // fast seek backwards
                let mut state = c.shared.state.lock().unwrap();
                ring_drain(&mut state.ring, pos_delta);
                state.logical_pos = new_logical_pos;
                state.logical_pos
            }
        }
        SeekAction::Slow(new_logical_pos) => {
            let mut state = c.shared.state.lock().unwrap();
            state.seek_request = 1;
            state.seek_pos = new_logical_pos;
            state.seek_whence = SEEK_SET;
            state.seek_completed = 0;
            state.seek_ret = 0;

            let ret;
            loop {
                if async_check_interrupt(&mut state) != 0 {
                    ret = i64::from(AVERROR_EXIT);
                    break;
                }
                if state.seek_completed != 0 {
                    if state.seek_ret >= 0 {
                        state.logical_pos = state.seek_ret;
                    }
                    ret = state.seek_ret;
                    break;
                }
                c.shared.cond_wakeup_background.notify_one();
                state = c.shared.cond_wakeup_main.wait(state).unwrap();
            }
            ret
        }
    }
}

/// `async_context_class`: the protocol private class (empty option table).
///
/// C sets `.item_name = av_default_item_name`; `AVClass`'s default
/// `item_name` is the class name, so `None` is equivalent.
#[must_use]
pub fn async_context_class() -> AVClass {
    AVClass {
        version: LIBAVUTIL_VERSION_INT,
        ..AVClass::with_options("Async", Vec::new())
    }
}

// ---------------------------------------------------------------------------
// AvioRead adapter (feed demuxers directly)
// ---------------------------------------------------------------------------

impl AvioRead for AsyncContext {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = async_read(self, buf);
        if ret == AVERROR_EOF {
            Ok(0)
        } else if ret < 0 {
            Err(ret)
        } else {
            Ok(ret as usize)
        }
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0usize;
        while n < buf.len() {
            let mut b = [0u8; 1];
            match self.avio_read(&mut b) {
                Ok(0) => break,
                Ok(_) => {
                    buf[n] = b[0];
                    n += 1;
                    if b[0] == b'\n' {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        // C's ffurl_seek2() masks AVSEEK_FORCE before calling the protocol.
        let ret = async_seek(self, offset, whence & !AVSEEK_FORCE);
        if ret < 0 {
            Err(ret as i32)
        } else {
            Ok(ret)
        }
    }

    fn avio_tell(&mut self) -> i64 {
        self.logical_pos()
    }

    fn avio_size(&self) -> i64 {
        // C: case AVSEEK_SIZE: return c->logical_size;
        self.logical_size()
    }

    fn avio_eof(&self) -> bool {
        self.eof_reached()
    }
}

// ---------------------------------------------------------------------------
// Drop safety net
// ---------------------------------------------------------------------------

impl Drop for AsyncContext {
    fn drop(&mut self) {
        if self.thread.is_some() {
            let _ = async_close(self);
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests (in-module; the differential oracle against real FFmpeg 9.1
// lives in tests/oracle_raw_async.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::{AVIO_FLAG_READ, AVSEEK_SIZE, AvioRead};
    use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_SET};
    use rustmpeg_format_core::url::UrlProtocolRegistry;

    fn registry() -> UrlProtocolRegistry {
        UrlProtocolRegistry::with_default_protocols()
    }

    fn hex_encode(data: &[u8]) -> String {
        let mut s = String::with_capacity(data.len() * 2);
        for b in data {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n as u32).map(|i| ((i * 37 + 11) % 256) as u8).collect()
    }

    fn open_mem(data: &[u8]) -> AsyncContext {
        let url = format!("async:mem:{}", hex_encode(data));
        AsyncContext::open(&url, AVIO_FLAG_READ, &registry()).expect("async open")
    }

    fn read_all(c: &mut AsyncContext) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = [0u8; 7]; // odd chunk size
        loop {
            let n = c.read(&mut buf);
            if n == AVERROR_EOF {
                break;
            }
            assert!(n > 0, "read error {n}");
            out.extend_from_slice(&buf[..n as usize]);
        }
        out
    }

    #[test]
    fn fifo_basic() {
        let mut f = AvFifo::alloc(8);
        assert_eq!(f.can_read(), 0);
        assert_eq!(f.can_write(), 8);
        let mut n = 5usize;
        let mut src = 0u8;
        assert_eq!(
            f.write_from_cb(&mut n, |buf| {
                let k = buf.len().min(3);
                for (i, b) in buf[..k].iter_mut().enumerate() {
                    *b = src + i as u8;
                }
                src += k as u8;
                k as i32
            }),
            0
        );
        assert_eq!(n, 5);
        assert_eq!(f.can_read(), 5);
        assert_eq!(f.can_write(), 3);
        let mut out = [0u8; 5];
        assert_eq!(f.peek(&mut out, 0), 0);
        assert_eq!(&out, &[0, 1, 2, 3, 4]);
        f.drain(2);
        assert_eq!(f.can_read(), 3);
        let mut out = [0u8; 3];
        assert_eq!(f.peek(&mut out, 0), 0);
        assert_eq!(&out, &[2, 3, 4]);
        f.reset();
        assert_eq!(f.can_read(), 0);
        assert_eq!(f.can_write(), 8);
    }

    #[test]
    fn fifo_wrap_around() {
        let mut f = AvFifo::alloc(4);
        let mut n = 4usize;
        assert_eq!(
            f.write_from_cb(&mut n, |buf| {
                buf.copy_from_slice(&[10, 20, 30, 40]);
                4
            }),
            0
        );
        f.drain(2);
        let mut n = 2usize;
        assert_eq!(
            f.write_from_cb(&mut n, |buf| {
                buf.copy_from_slice(&[50, 60]);
                2
            }),
            0
        );
        let mut out = [0u8; 4];
        assert_eq!(f.peek(&mut out, 0), 0);
        assert_eq!(&out, &[30, 40, 50, 60]);
    }

    #[test]
    fn ring_functions() {
        let mut ring = RingBuffer::default();
        assert_eq!(ring_init(&mut ring, 8, 4), 0);
        assert_eq!(ring_space(&ring), 12);
        assert_eq!(ring_size(&ring), 0);
        // Fill 8 bytes through the FIFO directly.
        let mut n = 8usize;
        ring.fifo.write_from_cb(&mut n, |buf| {
            buf.copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
            8
        });
        assert_eq!(ring_size(&ring), 8);
        let mut out = [0u8; 3];
        assert_eq!(ring_read(&mut ring, Some(&mut out), 3), 0);
        assert_eq!(&out, &[0, 1, 2]);
        assert_eq!(ring_size(&ring), 5);
        assert_eq!(ring_size_of_read_back(&ring), 3);
        // Backwards drain within the read-back window.
        assert_eq!(ring_drain(&mut ring, -2), 0);
        assert_eq!(ring_size_of_read_back(&ring), 1);
        let mut out = [0u8; 4];
        assert_eq!(ring_read(&mut ring, Some(&mut out), 4), 0);
        assert_eq!(&out, &[1, 2, 3, 4]);
        // Exceed the read-back capacity: the FIFO is drained.
        let mut ring2 = RingBuffer::default();
        assert_eq!(ring_init(&mut ring2, 8, 2), 0);
        let mut n = 8usize;
        ring2.fifo.write_from_cb(&mut n, |buf| {
            buf.copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
            8
        });
        let mut out = [0u8; 5];
        assert_eq!(ring_read(&mut ring2, Some(&mut out), 5), 0);
        assert_eq!(ring_size_of_read_back(&ring2), 2);
        assert_eq!(ring_size(&ring2), 3);
        ring_reset(&mut ring2);
        assert_eq!(ring_size(&ring2), 0);
        assert_eq!(ring_size_of_read_back(&ring2), 0);
        ring_destroy(&mut ring2);
    }

    #[test]
    fn read_sequential_and_eof() {
        let plain = pattern(1000);
        let mut c = open_mem(&plain);
        assert_eq!(c.logical_size(), 1000);
        assert_eq!(c.logical_pos(), 0);
        assert!(!c.is_streamed());
        assert_eq!(read_all(&mut c), plain);
        assert_eq!(c.logical_pos(), 1000);
        assert!(c.eof_reached());
        let mut b = [0u8; 1];
        assert_eq!(c.read(&mut b), AVERROR_EOF);
    }

    #[test]
    fn seek_set_cur_size() {
        let plain = pattern(1000);
        let mut c = open_mem(&plain);
        let mut buf = [0u8; 10];
        assert_eq!(c.seek(0, AVSEEK_SIZE), 1000);
        assert_eq!(c.seek(100, SEEK_SET), 100);
        assert_eq!(c.read(&mut buf), 10);
        assert_eq!(&buf, &plain[100..110]);
        assert_eq!(c.seek(-5, SEEK_CUR), 105);
        assert_eq!(c.read(&mut buf), 10);
        assert_eq!(&buf, &plain[105..115]);
        assert_eq!(c.seek(0, SEEK_CUR), 115);
    }

    #[test]
    fn seek_errors() {
        let plain = pattern(100);
        let mut c = open_mem(&plain);
        assert_eq!(c.seek(-1, SEEK_SET), i64::from(AVERROR_EINVAL));
        assert_eq!(c.seek(0, 12345), i64::from(AVERROR_EINVAL));
        // Beyond end (slow seek: past the short-seek threshold so the fast
        // path is not taken): logical_size > 0, new_logical_pos > size.
        assert_eq!(c.seek(300_000, SEEK_SET), i64::from(AVERROR_EINVAL));
        // SEEK_END is not supported by async_seek.
        assert_eq!(c.seek(0, 2), i64::from(AVERROR_EINVAL));
    }

    #[test]
    fn fast_and_slow_seek() {
        let plain = pattern(4096);
        let mut c = open_mem(&plain);
        let mut buf = [0u8; 16];
        // Prime the ring.
        assert_eq!(c.read(&mut buf), 16);
        // Fast forward within the short-seek threshold.
        assert_eq!(c.seek(1000, SEEK_SET), 1000);
        assert_eq!(c.read(&mut buf), 16);
        assert_eq!(&buf, &plain[1000..1016]);
        // Fast backward within the read-back window.
        assert_eq!(c.seek(500, SEEK_SET), 500);
        assert_eq!(c.read(&mut buf), 16);
        assert_eq!(&buf, &plain[500..516]);
    }

    #[test]
    fn slow_seek_beyond_ring() {
        // The ring holds BUFFER_CAPACITY + READ_BACK_CAPACITY = 8 MiB, so a
        // 9 MiB stream can only be seeked past the fast window with a slow
        // (background) seek.
        let size = 9 * 1024 * 1024;
        let plain: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let mut c = open_mem(&plain);
        let target = 8 * 1024 * 1024 + 300 * 1024; // 8.3 MiB
        assert_eq!(c.seek(target as i64, SEEK_SET), target as i64);
        let mut buf = [0u8; 32];
        assert_eq!(c.read(&mut buf), 32);
        assert_eq!(&buf, &plain[target..target + 32]);
        assert_eq!(c.logical_pos(), (target + 32) as i64);
    }

    #[test]
    fn avio_read_adapter() {
        let plain = pattern(64);
        let mut c = open_mem(&plain);
        let mut out = Vec::new();
        let mut buf = [0u8; 5];
        loop {
            match c.avio_read(&mut buf) {
                Ok(0) => break,
                Ok(n) => out.extend_from_slice(&buf[..n]),
                Err(e) => panic!("avio_read error {e}"),
            }
        }
        assert_eq!(out, plain);
        assert_eq!(c.avio_tell(), 64);
        assert_eq!(c.avio_size(), 64);
        assert!(c.avio_eof());
    }

    #[test]
    fn interrupt_aborts_read() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let plain = pattern(64);
        let flag = Arc::new(AtomicBool::new(false));
        let f = Arc::clone(&flag);
        let url = format!("async:mem:{}", hex_encode(&plain));
        let mut c = AsyncContext::open_with_interrupt(
            &url,
            AVIO_FLAG_READ,
            Some(Box::new(move || {
                if f.load(Ordering::SeqCst) {
                    1
                } else {
                    0
                }
            })),
            &registry(),
        )
        .expect("async open");
        flag.store(true, Ordering::SeqCst);
        let mut buf = [0u8; 8];
        assert_eq!(c.read(&mut buf), AVERROR_EXIT);
    }

    #[test]
    fn not_open_returns_einval() {
        let mut c = AsyncContext::new();
        let mut buf = [0u8; 8];
        assert_eq!(c.read(&mut buf), AVERROR_EINVAL);
        assert_eq!(c.seek(0, SEEK_SET), i64::from(AVERROR_EINVAL));
        assert_eq!(c.close(), 0);
    }
}
