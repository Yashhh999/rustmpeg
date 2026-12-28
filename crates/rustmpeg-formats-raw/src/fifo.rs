//! `libavformat/fifo.c` — the FIFO queue pseudo-muxer (`ff_fifo_muxer`,
//! FFmpeg release/9.1).
//!
//! The fifo muxer is a *pseudo*-muxer: it never writes to the `AVIOContext`
//! handed to [`OutputFormat::write_packet`]. Instead it queues every packet
//! (as a [`FifoMessage`]) on a bounded [`ThreadMessageQueue`] and a dedicated
//! consumer thread (`fifo_consumer_thread`, the "fifo-consumer" pthread)
//! drains the queue into an *inner* output context (`fifo->avf`, created by
//! `fifo_mux_init` from the `fifo_format` option / URL extension) that
//! actually produces the bytes. This gives the encoder a bounded, blocking
//! (or dropping) queue plus optional failure recovery and output timeshift.
//!
//! # Ported functions (1:1 with the C file)
//!
//! * `fifo_init` / `fifo_mux_init` — option validation, `av_guess_format`
//!   over the inner-format registry, inner `AVFormatContext` creation with
//!   `ff_stream_clone`'d streams, message-queue allocation.
//! * `fifo_write_header` (`pthread_create`), `fifo_write_packet`
//!   (`av_packet_ref` + queue send, overflow flag, timeshift accounting),
//!   `fifo_write_trailer` (`set_err_recv(EOF)`, timeshift drain loop,
//!   `pthread_join`), `fifo_deinit`.
//! * `fifo_consumer_thread` and the whole recovery state machine:
//!   `fifo_thread_dispatch_message`, `fifo_thread_write_header`,
//!   `fifo_thread_write_packet`, `fifo_thread_flush_output`,
//!   `fifo_thread_write_trailer`, `fifo_thread_recover`,
//!   `fifo_thread_attempt_recovery`, `fifo_thread_process_recovery_failure`,
//!   `is_recoverable`, `free_message`, `next_duration`.
//! * `AVThreadMessageQueue` (`libavutil/threadmessage.c`): the bounded
//!   queue with `send`/`recv`/`flush`/`set_err_send`/`set_err_recv` and the
//!   two condition variables, ported literally onto `Mutex` + `Condvar`.
//! * The `options[]` / `fifo_muxer_class` AVOption table
//!   ([`FIFO_OPTIONS`], [`FifoMuxer::set_option`]).
//! * `ff_fifo_muxer` registration metadata: name `fifo`, flags
//!   `AVFMT_NOFILE | AVFMT_TS_NEGATIVE`, `FF_OFMT_FLAG_ALLOW_FLUSH`.
//!
//! # Rust model / documented divergences
//!
//! * The generic `avformat_write_header` / `av_write_frame` /
//!   `av_write_trailer` wrappers (`init_muxer`, `write_packets_common`,
//!   `compute_muxer_pkt_fields`, interleaving, `deinit_muxer`, ...) are not
//!   reproduced — the local model calls the inner [`InnerOutputFormat`]
//!   callbacks directly, exactly as `rustmpeg-cli` drives [`OutputFormat`].
//!   Consequently the caller is responsible for the stream normalization
//!   `init_muxer` would do (e.g. defaulting a `0/0` stream time_base to
//!   `1/90000`); the oracle tests set it explicitly.
//! * `AVFormatContext.interrupt_callback` / `max_delay` / `opaque` /
//!   `io_open` / `io_close2` and `FFStream.cur_dts` are not modeled in the
//!   local `AVFormatContext`/`AVStream`; the corresponding copies in
//!   `fifo_mux_init` / `fifo_thread_write_header` are no-ops here.
//! * `format_opts` is stored but *not* forwarded: the local
//!   [`OutputFormat::write_header`] has no `AVDictionary` parameter, so the
//!   C "unrecognized option" `AVERROR(EINVAL)` check is not reproduced and
//!   AVIO options are not passed to `avio_open2`. Configure the inner muxer
//!   through its factory instead.
//! * The inner output URL is opened with
//!   [`avio_open2`] over the caller-provided [`UrlProtocolRegistry`]
//!   (default: the built-in `file` + `mem` protocols). `AVFMT_NOFILE` inner
//!   formats get a null sink instead of a real `AVIOContext` (C passes
//!   `pb == NULL`).
//! * `pthread_create` failure would return `AVERROR(errno)` in C; the port
//!   uses `thread::Builder::spawn` and maps the `io::Error` through the
//!   local `io_error_to_errno`. `pthread_join` on a panicked consumer
//!   returns `AVERROR_BUG`.
//! * [`FifoMuxer::drop`] joins a still-running consumer (signalling EOF and
//!   `INT64_MAX` first) — a safety net; C requires `av_write_trailer` to
//!   join and is undefined behaviour otherwise.
//! * Integer arithmetic that C performs with `-fwrapv` (timestamp
//!   differences, timeshift delays, `pkt->pts - AV_NOPTS_VALUE`) uses
//!   `wrapping_*` identically.
//!
//! # Traps kept from C
//!
//! * `recovery_wait_streamtime` is only valid together with
//!   `drop_pkts_on_overflow` (`fifo_init` returns `AVERROR(EINVAL)`).
//! * While `recovery_nr > 0` the consumer *skips* dispatch and re-enters
//!   `fifo_thread_recover` with the *previous* `ret` (the recv result, 0 on
//!   success): the pending message is retried until it succeeds or the
//!   error becomes non-recoverable. With `drop_pkts_on_overflow` an
//!   `AVERROR(EAGAIN)` recovery drops the pending packet and returns 0.
//! * `fifo_test_packet`-style inner muxers may mutate the packet payload
//!   (the failure state travels *inside* the packet data); the port passes
//!   `&mut AVPacket` to [`InnerOutputFormat::write_packet`] like C, so the
//!   mutation is visible on recovery retries.
//! * `AV_OPT_TYPE_DURATION` options (`timeshift`, `recovery_wait_time`)
//!   parse a *bare* number as **seconds**; use an explicit unit (`5ms`).
//! * `next_duration` rescales DTS to `AV_TIME_BASE_Q`; the first packet of
//!   a stream contributes duration 0 (`last_dts == AV_NOPTS_VALUE`).
//!
//! # Oracle
//!
//! `tests/oracle_raw_fifo.rs` replays two gcc-compiled C-harness oracles
//! built against the static FFmpeg 9.1 (`/home/vscode/ffmpeg9-inst`):
//!
//! 1. the upstream `libavformat/tests/fifo_muxer.c` tool (verbatim C,
//!    `FIFO_TEST` muxer) — basic / recovery / overflow-blocking /
//!    overflow-drop scenarios, deterministic stdout;
//! 2. a public-API harness driving `fifo_format=crc` over real file URLs —
//!    byte-exact `CRC=0x........` output for basic / queue_size / timeshift
//!    / flush / two-stream / big-pts scenarios.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicI64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use rustmpeg_codec_core::codec_par::avcodec_parameters_copy;
use rustmpeg_codec_core::packet::{av_packet_ref, av_packet_rescale_ts, av_packet_unref};
use rustmpeg_format_core::avio::{AvioWrite, AVIO_FLAG_WRITE};
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, AV_TIME_BASE_Q, OutputFormat};
use rustmpeg_format_core::format::{
    av_guess_format, media_type, OutputFormatDesc, AVFMT_NOFILE, AVFMT_TS_NEGATIVE,
};
use rustmpeg_format_core::url::{avio_close, avio_open2, UrlProtocolRegistry, URLContext};
use rustmpeg_util::error::{
    averror, av_err2str, AVERROR_BUG, AVERROR_EOF, AVERROR_EXIT, AVERROR_MUXER_NOT_FOUND,
    AVERROR_OPTION_NOT_FOUND, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE,
};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_INFO, AV_LOG_VERBOSE, AV_LOG_WARNING};
use rustmpeg_util::opt::{
    av_dict_copy, av_dict_free, av_dict_iterate, av_dict_parse_string, av_parse_time_duration,
    AVDictionary, AVOptionType, AV_OPT_FLAG_ENCODING_PARAM,
};
use rustmpeg_util::time::{av_gettime_relative, av_usleep};
use rustmpeg_util::{av_rescale_q, AVPacket, pkt_flag};

// POSIX errno operands of the C `AVERROR(Exxx)` expressions.
// `rustmpeg_format_core::errno` is private outside format-core (same
// approach as `bluray.rs`), so the asm-generic values are defined here.
const EAGAIN: i32 = 11;
const EINVAL: i32 = 22;
const ENOMEM: i32 = 12;
const ENOSYS: i32 = 38;
const ERANGE: i32 = 34;

/// `std::io::Error` → POSIX errno (the `from_io_error` helper of the private
/// format-core errno module, for `pthread_create` failure mapping).
fn io_error_to_errno(err: &std::io::Error) -> i32 {
    if cfg!(unix) {
        if let Some(raw) = err.raw_os_error() {
            return raw;
        }
    }
    match err.kind() {
        std::io::ErrorKind::NotFound => 2,       // ENOENT
        std::io::ErrorKind::PermissionDenied => 13, // EACCES
        std::io::ErrorKind::InvalidInput | std::io::ErrorKind::InvalidData => EINVAL,
        std::io::ErrorKind::BrokenPipe => 32,    // EPIPE
        std::io::ErrorKind::TimedOut => 110,     // ETIMEDOUT
        std::io::ErrorKind::AlreadyExists => 17, // EEXIST
        _ => 5,                                  // EIO
    }
}

/// `FIFO_DEFAULT_QUEUE_SIZE`.
pub const FIFO_DEFAULT_QUEUE_SIZE: i32 = 60;
/// `FIFO_DEFAULT_MAX_RECOVERY_ATTEMPTS`.
pub const FIFO_DEFAULT_MAX_RECOVERY_ATTEMPTS: i32 = 0;
/// `FIFO_DEFAULT_RECOVERY_WAIT_TIME_USEC` (5 seconds).
pub const FIFO_DEFAULT_RECOVERY_WAIT_TIME_USEC: i64 = 5_000_000;

/// `FF_OFMT_FLAG_ALLOW_FLUSH` (libavformat/mux.h): the muxer accepts
/// `av_write_frame(s, NULL)` flush packets.
pub const FF_OFMT_FLAG_ALLOW_FLUSH: i32 = 1 << 1;

/// `AV_THREAD_MESSAGE_NONBLOCK` (libavutil/threadmessage.h).
pub const AV_THREAD_MESSAGE_NONBLOCK: u32 = 1;

/// `fifo_muxer_class` / `ff_fifo_muxer.p.name`.
pub const FIFO_MUXER_NAME: &str = "fifo";
/// `ff_fifo_muxer.p.long_name`.
pub const FIFO_MUXER_LONG_NAME: &str = "FIFO queue pseudo-muxer";
/// `ff_fifo_muxer.p.flags`.
pub const FIFO_MUXER_FLAGS: i32 = AVFMT_NOFILE | AVFMT_TS_NEGATIVE;
/// `ff_fifo_muxer.flags_internal`.
pub const FIFO_MUXER_FLAGS_INTERNAL: i32 = FF_OFMT_FLAG_ALLOW_FLUSH;

/// `enum FifoMessageType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FifoMessageType {
    /// `FIFO_NOOP`.
    Noop,
    /// `FIFO_WRITE_HEADER`.
    WriteHeader,
    /// `FIFO_WRITE_PACKET`.
    WritePacket,
    /// `FIFO_FLUSH_OUTPUT`.
    FlushOutput,
}

/// `FifoMessage` — one queue element. `pkt` is only meaningful for
/// [`FifoMessageType::WritePacket`] (C zero-initializes the rest).
#[derive(Clone, Debug)]
pub struct FifoMessage {
    pub type_: FifoMessageType,
    pub pkt: AVPacket,
}

impl Default for FifoMessage {
    fn default() -> Self {
        Self {
            type_: FifoMessageType::Noop,
            pkt: AVPacket::default(),
        }
    }
}

/// `free_message()` (`libavformat/fifo.c`): the queue's free callback.
fn free_message(msg: &mut FifoMessage) {
    if msg.type_ == FifoMessageType::WritePacket {
        av_packet_unref(&mut msg.pkt);
    }
}

// ---------------------------------------------------------------------------
// AVThreadMessageQueue (libavutil/threadmessage.c)
// ---------------------------------------------------------------------------

/// Guarded queue state (`AVThreadMessageQueue.fifo` + `err_send`/`err_recv`,
/// all under `AVThreadMessageQueue.lock`).
struct QueueState<T> {
    fifo: VecDeque<T>,
    err_send: i32,
    err_recv: i32,
}

/// `AVThreadMessageQueue`: a bounded FIFO of `nelem` messages with blocking
/// `send`/`recv`, error latches and a free callback. Literal port of
/// `libavutil/threadmessage.c` (HAVE_THREADS branch): the AVFifo ring buffer
/// is a `VecDeque`, the mutex/condition pairs are `Mutex`/`Condvar`.
struct ThreadMessageQueue<T> {
    state: Mutex<QueueState<T>>,
    cond_recv: Condvar,
    cond_send: Condvar,
    nelem: usize,
    /// `free_func`, set before the queue is shared (C sets it unlocked).
    free_func: Option<fn(&mut T)>,
}

impl<T> ThreadMessageQueue<T> {
    /// `av_thread_message_queue_alloc(mq, nelem, elsize)`.
    fn alloc(nelem: usize) -> Result<Self, i32> {
        // if (nelem > INT_MAX / elsize) return AVERROR(EINVAL);
        let elsize = std::mem::size_of::<T>();
        if elsize > 0 && nelem > i32::MAX as usize / elsize {
            return Err(averror(EINVAL));
        }
        // C pre-allocates the ring buffer (nelem * elsize, ENOMEM on
        // failure); the port grows the VecDeque lazily instead — a
        // pathological queue_size must not abort the process.
        Ok(Self {
            state: Mutex::new(QueueState {
                fifo: VecDeque::new(),
                err_send: 0,
                err_recv: 0,
            }),
            cond_recv: Condvar::new(),
            cond_send: Condvar::new(),
            nelem,
            free_func: None,
        })
    }

    /// `av_thread_message_queue_set_free_func()`.
    fn set_free_func(&mut self, free_func: Option<fn(&mut T)>) {
        self.free_func = free_func;
    }

    /// `av_thread_message_queue_send()` (takes ownership of `msg`; on error
    /// the message is dropped, releasing its packet reference like the C
    /// caller's `av_packet_unref` on the send-failure path).
    fn send(&self, msg: T, flags: u32) -> i32 {
        let mut st = self.state.lock().unwrap();
        // while (!err_send && !can_write) { NONBLOCK ? EAGAIN : cond_wait }
        while st.err_send == 0 && st.fifo.len() >= self.nelem {
            if flags & AV_THREAD_MESSAGE_NONBLOCK != 0 {
                return averror(EAGAIN);
            }
            st = self.cond_send.wait(st).unwrap();
        }
        if st.err_send != 0 {
            return st.err_send;
        }
        st.fifo.push_back(msg);
        // one message is sent, signal one receiver
        self.cond_recv.notify_one();
        0
    }

    /// `av_thread_message_queue_recv()`.
    fn recv(&self, msg: &mut T, flags: u32) -> i32 {
        let mut st = self.state.lock().unwrap();
        // while (!err_recv && !can_read) { NONBLOCK ? EAGAIN : cond_wait }
        while st.err_recv == 0 && st.fifo.is_empty() {
            if flags & AV_THREAD_MESSAGE_NONBLOCK != 0 {
                return averror(EAGAIN);
            }
            st = self.cond_recv.wait(st).unwrap();
        }
        // if (!can_read) return err_recv;  (drain before the error)
        let Some(front) = st.fifo.pop_front() else {
            return st.err_recv;
        };
        *msg = front;
        // one message space appeared, signal one sender
        self.cond_send.notify_one();
        0
    }

    /// `av_thread_message_queue_set_err_send()`.
    fn set_err_send(&self, err: i32) {
        let mut st = self.state.lock().unwrap();
        st.err_send = err;
        self.cond_send.notify_all();
    }

    /// `av_thread_message_queue_set_err_recv()`.
    fn set_err_recv(&self, err: i32) {
        let mut st = self.state.lock().unwrap();
        st.err_recv = err;
        self.cond_recv.notify_all();
    }

    /// `av_thread_message_queue_nb_elems()`.
    #[allow(dead_code)]
    fn nb_elems(&self) -> i32 {
        let st = self.state.lock().unwrap();
        st.fifo.len() as i32
    }

    /// `av_thread_message_flush()`: remove and free every message, wake
    /// senders (the queue is empty afterwards).
    fn flush(&self) {
        let mut st = self.state.lock().unwrap();
        if let Some(f) = self.free_func {
            for mut item in st.fifo.drain(..) {
                f(&mut item);
            }
        } else {
            st.fifo.clear();
        }
        // only the senders need to be notified since the queue is empty
        self.cond_send.notify_all();
    }
}

impl<T> Drop for ThreadMessageQueue<T> {
    /// `av_thread_message_queue_free()`: flush (freeing remaining messages)
    /// before the storage goes away.
    fn drop(&mut self) {
        self.flush();
    }
}

// ---------------------------------------------------------------------------
// Inner muxer interface
// ---------------------------------------------------------------------------

/// The inner (target) muxer callbacks, invoked by the consumer thread exactly
/// like the C generic `avformat_write_header` / `av_write_frame` /
/// `av_write_trailer` machinery invokes `AVOutputFormat` callbacks.
///
/// Unlike the crate's [`OutputFormat`] trait, `write_packet` takes
/// `&mut AVPacket` like C: muxers may unref the packet or mutate its payload
/// (the upstream `fifo_test` muxer carries its failure state *inside* the
/// packet data, and recovery retries must observe the mutation).
///
/// Return values are C-style: `0` on success, `1` for the
/// `av_write_frame(s, NULL)` "flush not supported" case, negative
/// `AVERROR_*` on failure.
pub trait InnerOutputFormat: Send {
    /// `oformat->write_header(s)` (via `avformat_write_header`).
    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> i32;
    /// `oformat->write_packet(s, pkt)` (via `av_write_frame`).
    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &mut AVPacket,
    ) -> i32;
    /// `oformat->write_trailer(s)` (via `av_write_trailer`).
    fn write_trailer(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> i32;
    /// `av_write_frame(s, NULL)`: the `FF_OFMT_FLAG_ALLOW_FLUSH` path.
    /// Default: the flag is unset, C returns 1.
    fn write_flush(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> i32 {
        1
    }
    /// `oformat->deinit(s)` (via `deinit_muxer`, called by
    /// `av_write_trailer` after `write_trailer`). Default: no deinit.
    fn deinit(&mut self, _ctx: &mut AVFormatContext) {}
}

/// Adapt a crate [`OutputFormat`] muxer to [`InnerOutputFormat`]: the
/// `av_write_frame(s, NULL)` flush path returns 1 (`FF_OFMT_FLAG_ALLOW_FLUSH`
/// unset) and there is no deinit callback.
pub struct PlainOutputFormat<M>(pub M);

impl<M: OutputFormat + Send> InnerOutputFormat for PlainOutputFormat<M> {
    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> i32 {
        self.0.write_header(ctx, io).map_or_else(|e| e, |_| 0)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &mut AVPacket,
    ) -> i32 {
        self.0.write_packet(ctx, io, pkt).map_or_else(|e| e, |_| 0)
    }

    fn write_trailer(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> i32 {
        self.0.write_trailer(ctx, io).map_or_else(|e| e, |_| 0)
    }
}

/// `AVIOContext` over a `URLContext` (`ffio_fdopen`), exposing [`AvioWrite`].
/// The inherent `AVIOContext` write methods latch errors into `error` instead
/// of returning them; the trait surface propagates them.
struct UrlIo(AVIOContext<URLContext>);

impl UrlIo {
    /// `ff_format_output_open()` → `avio_open2(url, AVIO_FLAG_WRITE, ...)`.
    fn open(url: &str, registry: &UrlProtocolRegistry) -> Result<Self, i32> {
        avio_open2(url, AVIO_FLAG_WRITE, registry).map(Self)
    }

    /// `ff_format_io_close()` / `avio_closep()`: flush, then close the
    /// protocol. Returns the latched AVIO error or the close error.
    fn close(self) -> i32 {
        avio_close(self.0)
    }
}

impl AvioWrite for UrlIo {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
        self.0.avio_write(data);
        if self.0.error < 0 {
            Err(self.0.error)
        } else {
            Ok(data.len())
        }
    }

    fn avio_flush(&mut self) -> Result<(), i32> {
        self.0.avio_flush();
        if self.0.error < 0 {
            Err(self.0.error)
        } else {
            Ok(())
        }
    }

    fn avio_tell(&mut self) -> i64 {
        self.0.avio_tell()
    }
}

/// Null sink for `AVFMT_NOFILE` inner formats (C passes `pb == NULL`; the
/// local trait requires an `AvioWrite`).
struct NullIo;

impl AvioWrite for NullIo {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
        Ok(data.len())
    }
    fn avio_flush(&mut self) -> Result<(), i32> {
        Ok(())
    }
    fn avio_tell(&mut self) -> i64 {
        0
    }
}

/// The opened inner output (`avf2->pb`). `AVFMT_NOFILE` inner formats never
/// open one (C passes `pb == NULL`; [`Consumer::call`] substitutes a null
/// sink).
type InnerIo = UrlIo;

/// The inner output context (`fifo->avf`): the cloned `AVFormatContext` and
/// the muxer instance. Owned by the consumer thread.
///
/// The opened IO (`avf2->pb`) is deliberately *not* a field: the
/// `AVIOContext<URLContext>` write callbacks are not `Send`, so the IO must
/// be created inside the consumer thread (it is — `fifo_thread_write_header`
/// opens it). It lives in the thread-local [`Consumer`] wrapper instead.
struct InnerContext {
    avf2: AVFormatContext,
    mux: Box<dyn InnerOutputFormat>,
}

/// `FifoThreadContext` — the consumer thread's private state (plus the
/// consumer-owned inner context and read-only copies of the options / outer
/// context data it needs).
struct FifoThreadContext {
    inner: InnerContext,
    /// Outer `avf->url` (used to open the inner output / log).
    url: String,
    /// Outer `avf->streams` (time_base / codec_type lookups).
    streams: Vec<AVStream>,
    // ---- read-only option copies (C reads fifo->... without sync) ----
    timeshift: i64,
    recovery_wait_time: i64,
    max_recovery_attempts: i32,
    attempt_recovery: bool,
    recovery_wait_streamtime: bool,
    recover_any_error: bool,
    drop_pkts_on_overflow: bool,
    restart_with_keyframe: bool,
    format_options: Option<AVDictionary>,
    inner_flags: i32,
    url_registry: UrlProtocolRegistry,
    // ---- shared with the producer ----
    queue: Arc<ThreadMessageQueue<FifoMessage>>,
    overflow_flag: Arc<AtomicU8>,
    overflow_flag_lock: Arc<Mutex<()>>,
    queue_duration: Arc<AtomicI64>,
    // ---- C FifoThreadContext fields ----
    /// `last_recovery_ts`: pts (stream time) or `av_gettime_relative()`.
    last_recovery_ts: i64,
    /// `recovery_nr`: > 0 while a recovery process is active.
    recovery_nr: i32,
    /// `drop_until_keyframe`.
    drop_until_keyframe: bool,
    /// `header_written`.
    header_written: bool,
    /// `last_received_dts`.
    last_received_dts: i64,
    /// `has_video_stream`.
    has_video_stream: bool,
    /// `write_trailer_ret` (C: FifoContext.write_trailer_ret, written by the
    /// consumer during recovery and at thread end).
    write_trailer_ret: i32,
}

/// Consumer-thread-local bundle: the [`FifoThreadContext`] plus the inner
/// output IO opened by `fifo_thread_write_header`. Created inside the
/// consumer thread so the non-`Send` `AVIOContext` never crosses a thread
/// boundary.
struct Consumer {
    ctx: FifoThreadContext,
    io: Option<InnerIo>,
}

impl Consumer {
    /// Call `f(avf2, io, mux)` with the opened IO (or the null sink).
    fn call<R>(
        &mut self,
        f: impl FnOnce(&mut AVFormatContext, &mut dyn AvioWrite, &mut dyn InnerOutputFormat) -> R,
    ) -> R {
        let Self { ctx, io } = self;
        let inner = &mut ctx.inner;
        let avf2 = &mut inner.avf2;
        let mux: &mut dyn InnerOutputFormat = &mut *inner.mux;
        match io {
            Some(io) => f(avf2, io, mux),
            None => {
                let mut null = NullIo;
                f(avf2, &mut null, mux)
            }
        }
    }
}

/// `InnerFormat` — one entry of the inner-format registry (the local
/// analogue of the global `av_output_formats[]` list that `av_guess_format`
/// searches in `fifo_init`).
pub struct InnerFormat {
    /// Lookup descriptor (`AVOutputFormat` name/extensions/flags).
    pub desc: OutputFormatDesc,
    /// Creates the inner muxer instance (`oformat->priv_data` + defaults).
    pub factory: Box<dyn Fn() -> Box<dyn InnerOutputFormat> + Send + Sync>,
}

/// `FifoContext` + `ff_fifo_muxer` — the FIFO queue pseudo-muxer.
///
/// The option fields mirror the C `FifoContext` option members and are set
/// before [`OutputFormat::write_header`] (they are copied into the consumer
/// thread at spawn time, exactly like C reads them unlocked).
pub struct FifoMuxer {
    // ---- options (C FifoContext) ----
    /// `attempt_recovery`.
    pub attempt_recovery: bool,
    /// `drop_pkts_on_overflow`.
    pub drop_pkts_on_overflow: bool,
    /// `format` (`fifo_format` option).
    pub format: Option<String>,
    /// `format_options` (`format_opts` option).
    pub format_options: Option<AVDictionary>,
    /// `max_recovery_attempts`.
    pub max_recovery_attempts: i32,
    /// `queue_size`.
    pub queue_size: i32,
    /// `recovery_wait_streamtime`.
    pub recovery_wait_streamtime: bool,
    /// `recovery_wait_time`.
    pub recovery_wait_time: i64,
    /// `recover_any_error`.
    pub recover_any_error: bool,
    /// `restart_with_keyframe`.
    pub restart_with_keyframe: bool,
    /// `timeshift`.
    pub timeshift: i64,

    // ---- inner format registry (av_output_formats analogue) ----
    inner_formats: Vec<InnerFormat>,
    /// Protocol registry for `avio_open2` (C uses the global url_protocols).
    pub url_registry: UrlProtocolRegistry,

    // ---- runtime (C FifoContext) ----
    /// `queue`.
    queue: Option<Arc<ThreadMessageQueue<FifoMessage>>>,
    /// `writer_thread`.
    writer_thread: Option<JoinHandle<i32>>,
    /// `write_trailer_ret`.
    write_trailer_ret: i32,
    /// `last_sent_dts` (producer side; consumer uses its own copy).
    last_sent_dts: i64,
    /// `overflow_flag` (`volatile uint8_t`, guarded by the lock).
    overflow_flag: Arc<AtomicU8>,
    /// `overflow_flag_lock`.
    overflow_flag_lock: Arc<Mutex<()>>,
    /// `queue_duration` (`atomic_int_least64_t`).
    queue_duration: Arc<AtomicI64>,
    /// Inner context + muxer, created by `fifo_init`, moved into the
    /// consumer thread by `fifo_write_header`.
    inner: Option<InnerContext>,
    /// Inner format flags (for the `AVFMT_NOFILE` check).
    inner_flags: i32,
    /// `fifo_init` ran (C runs it once from `avformat_init_muxer`).
    initialized: bool,
}

impl Default for FifoMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl FifoMuxer {
    /// `avformat_alloc_context` + `av_opt_set_defaults`: every option at its
    /// C default, empty inner-format registry, built-in URL protocols.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attempt_recovery: false,
            drop_pkts_on_overflow: false,
            format: None,
            format_options: None,
            max_recovery_attempts: FIFO_DEFAULT_MAX_RECOVERY_ATTEMPTS,
            queue_size: FIFO_DEFAULT_QUEUE_SIZE,
            recovery_wait_streamtime: false,
            recovery_wait_time: FIFO_DEFAULT_RECOVERY_WAIT_TIME_USEC,
            recover_any_error: false,
            restart_with_keyframe: false,
            timeshift: 0,
            inner_formats: Vec::new(),
            url_registry: UrlProtocolRegistry::with_default_protocols(),
            queue: None,
            writer_thread: None,
            write_trailer_ret: 0,
            last_sent_dts: AV_NOPTS_VALUE,
            overflow_flag: Arc::new(AtomicU8::new(0)),
            overflow_flag_lock: Arc::new(Mutex::new(())),
            queue_duration: Arc::new(AtomicI64::new(0)),
            inner: None,
            inner_flags: 0,
            initialized: false,
        }
    }

    /// Register an inner (target) format considered by `fifo_init`'s
    /// `av_guess_format(fifo->format, avf->url, NULL)`.
    pub fn register_inner_format(
        &mut self,
        desc: OutputFormatDesc,
        factory: Box<dyn Fn() -> Box<dyn InnerOutputFormat> + Send + Sync>,
    ) {
        self.inner_formats.push(InnerFormat { desc, factory });
    }

    /// `fifo_init`: validate options, guess the inner format, create the
    /// inner context and allocate the message queue.
    fn fifo_init(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        if self.initialized {
            return Ok(());
        }
        if self.recovery_wait_streamtime && !self.drop_pkts_on_overflow {
            av_log(
                None,
                AV_LOG_ERROR,
                "recovery_wait_streamtime can be turned on only when drop_pkts_on_overflow is also turned on\n",
            );
            return Err(averror(EINVAL));
        }
        // atomic_init(&fifo->queue_duration, 0);
        self.queue_duration.store(0, Ordering::Relaxed);
        self.last_sent_dts = AV_NOPTS_VALUE;

        // oformat = av_guess_format(fifo->format, avf->url, NULL);
        let descs: Vec<OutputFormatDesc> = self.inner_formats.iter().map(|f| f.desc).collect();
        let idx = av_guess_format(
            self.format.as_deref(),
            Some(ctx.url.as_str()),
            None,
            &descs,
        )
        .ok_or(AVERROR_MUXER_NOT_FOUND)?;
        self.inner_flags = self.inner_formats[idx].desc.flags;
        let desc = self.inner_formats[idx].desc;
        // oformat->priv_data allocation + av_opt_set_defaults: the factory.
        let mux = (self.inner_formats[idx].factory)();

        // fifo_mux_init(avf, oformat, avf->url)
        let inner = fifo_mux_init(ctx, &desc, mux)?;

        // ret = av_thread_message_queue_alloc(&fifo->queue, queue_size, sizeof(FifoMessage));
        let mut queue = ThreadMessageQueue::alloc(self.queue_size as usize)?;
        // av_thread_message_queue_set_free_func(fifo->queue, free_message);
        queue.set_free_func(Some(free_message));
        self.queue = Some(Arc::new(queue));

        // pthread_mutex_init(&fifo->overflow_flag_lock, NULL) — infallible.
        // fifo->overflow_flag_lock_initialized = 1;

        // The inner context is moved into the consumer thread by
        // fifo_write_header (C keeps it in fifo->avf).
        self.inner = Some(inner);
        self.initialized = true;
        Ok(())
    }

    /// `fifo_write_header`: `pthread_create(&fifo->writer_thread, NULL,
    /// fifo_consumer_thread, avf)`.
    fn fifo_write_header(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        let queue = self.queue.clone().ok_or_else(|| averror(EINVAL))?;
        let inner = self.inner.take().ok_or_else(|| averror(EINVAL))?;
        let consumer = FifoThreadContext {
            inner,
            url: ctx.url.clone(),
            streams: ctx.streams.clone(),
            timeshift: self.timeshift,
            recovery_wait_time: self.recovery_wait_time,
            max_recovery_attempts: self.max_recovery_attempts,
            attempt_recovery: self.attempt_recovery,
            recovery_wait_streamtime: self.recovery_wait_streamtime,
            recover_any_error: self.recover_any_error,
            drop_pkts_on_overflow: self.drop_pkts_on_overflow,
            restart_with_keyframe: self.restart_with_keyframe,
            format_options: self.format_options.clone(),
            inner_flags: self.inner_flags,
            url_registry: clone_registry(&self.url_registry),
            queue,
            overflow_flag: self.overflow_flag.clone(),
            overflow_flag_lock: self.overflow_flag_lock.clone(),
            queue_duration: self.queue_duration.clone(),
            last_recovery_ts: 0,
            recovery_nr: 0,
            drop_until_keyframe: false,
            header_written: false,
            last_received_dts: AV_NOPTS_VALUE,
            has_video_stream: ctx
                .streams
                .iter()
                .any(|s| s.codecpar.codec_type == media_type::VIDEO),
            write_trailer_ret: 0,
        };
        // pthread_create + ff_thread_setname("fifo-consumer")
        let handle = match thread::Builder::new()
            .name("fifo-consumer".to_string())
            .spawn(move || fifo_consumer_thread(consumer))
        {
            Ok(h) => h,
            Err(e) => {
                let errno = io_error_to_errno(&e);
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("Failed to start thread: {}\n", av_err2str(averror(errno))),
                );
                return Err(averror(errno));
            }
        };
        self.writer_thread = Some(handle);
        Ok(())
    }

    /// `fifo_write_packet`: `av_packet_ref` the packet into a message and
    /// send it (blocking, or non-blocking when `drop_pkts_on_overflow`).
    fn fifo_write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        pkt: Option<&AVPacket>,
    ) -> Result<(), i32> {
        let mut msg = FifoMessage {
            type_: if pkt.is_some() {
                FifoMessageType::WritePacket
            } else {
                FifoMessageType::FlushOutput
            },
            pkt: AVPacket::default(),
        };
        if let Some(p) = pkt {
            // ret = av_packet_ref(&msg.pkt, pkt);
            let ret = av_packet_ref(&mut msg.pkt, p);
            if ret < 0 {
                return Err(ret);
            }
        }

        let queue = self.queue.as_ref().ok_or_else(|| averror(EINVAL))?;
        // ret = av_thread_message_queue_send(fifo->queue, &msg, drop ? NONBLOCK : 0);
        let ret = queue.send(
            msg,
            if self.drop_pkts_on_overflow {
                AV_THREAD_MESSAGE_NONBLOCK
            } else {
                0
            },
        );
        if ret == averror(EAGAIN) {
            // Queue is full: set fifo->overflow_flag to 1 to let the
            // consumer thread know the queue should be flushed.
            let mut overflow_set = false;
            {
                let _guard = self.overflow_flag_lock.lock().unwrap();
                if self.overflow_flag.load(Ordering::SeqCst) == 0 {
                    self.overflow_flag.store(1, Ordering::SeqCst);
                    overflow_set = true;
                }
            }
            if overflow_set {
                av_log(None, AV_LOG_WARNING, "FIFO queue full\n");
            }
            // ret = 0; goto fail;  (fail: av_packet_unref(&msg.pkt) — the
            // message was dropped inside send, releasing the reference)
            return Ok(());
        } else if ret < 0 {
            return Err(ret);
        }

        // if (fifo->timeshift && pkt && pkt->dts != AV_NOPTS_VALUE)
        //     atomic_fetch_add(&fifo->queue_duration, next_duration(avf, pkt, &fifo->last_sent_dts));
        if self.timeshift != 0 {
            if let Some(p) = pkt {
                if p.dts != AV_NOPTS_VALUE {
                    let duration = next_duration(&ctx.streams, p, &mut self.last_sent_dts);
                    self.queue_duration.fetch_add(duration, Ordering::Relaxed);
                }
            }
        }
        Ok(())
    }

    /// `fifo_write_trailer`: signal EOF to the consumer, drain the timeshift
    /// window, then `pthread_join`.
    fn fifo_write_trailer(&mut self, _ctx: &mut AVFormatContext) -> Result<(), i32> {
        let queue = self.queue.as_ref().ok_or_else(|| averror(EINVAL))?;
        // av_thread_message_queue_set_err_recv(fifo->queue, AVERROR_EOF);
        queue.set_err_recv(AVERROR_EOF);
        if self.timeshift != 0 {
            let mut now = av_gettime_relative();
            let mut elapsed = 0i64;
            let msg = FifoMessage {
                type_: FifoMessageType::Noop,
                pkt: AVPacket::default(),
            };
            loop {
                let mut delay = av_gettime_relative().wrapping_sub(now);
                if delay < 0 {
                    // Discontinuity?
                    delay = 10000;
                    now = av_gettime_relative();
                } else {
                    now = now.wrapping_add(delay);
                }
                self.queue_duration.fetch_add(delay, Ordering::Relaxed);
                elapsed = elapsed.wrapping_add(delay);
                if elapsed > self.timeshift {
                    break;
                }
                av_usleep(10000);
                let ret = queue.send(msg.clone(), AV_THREAD_MESSAGE_NONBLOCK);
                if !(ret >= 0 || ret == averror(EAGAIN)) {
                    break;
                }
            }
            self.queue_duration.store(i64::MAX, Ordering::Relaxed);
        }

        // ret = pthread_join(fifo->writer_thread, NULL);
        let write_trailer_ret = match self.writer_thread.take() {
            Some(handle) => match handle.join() {
                Ok(r) => r,
                // C: the consumer returns NULL; a panic is a port-only case.
                Err(_) => return Err(AVERROR_BUG),
            },
            // C: pthread_join on a thread that was never created is UB.
            None => 0,
        };
        self.write_trailer_ret = write_trailer_ret;
        if write_trailer_ret < 0 {
            Err(write_trailer_ret)
        } else {
            Ok(())
        }
    }

    /// `fifo_muxer_class` / `options[]`: set one AVOption by name.
    ///
    /// `AV_OPT_TYPE_DURATION` values use the `av_parse_time` duration
    /// grammar (a bare number is **seconds**); `AV_OPT_TYPE_BOOL` accepts
    /// `true`/`false` or an integer.
    pub fn set_option(&mut self, key: &str, value: &str) -> Result<(), i32> {
        match key {
            "attempt_recovery" => self.attempt_recovery = parse_bool(value)?,
            "drop_pkts_on_overflow" => self.drop_pkts_on_overflow = parse_bool(value)?,
            "fifo_format" => self.format = Some(value.to_string()),
            "format_opts" => {
                let mut dict = None;
                let ret = av_dict_parse_string(&mut dict, Some(value), "=", ":", 0);
                if ret < 0 {
                    return Err(ret);
                }
                self.format_options = dict;
            }
            "max_recovery_attempts" => {
                self.max_recovery_attempts = parse_int(value, 0, i32::MAX as i64)? as i32;
            }
            "queue_size" => self.queue_size = parse_int(value, 1, i32::MAX as i64)? as i32,
            "recovery_wait_streamtime" => self.recovery_wait_streamtime = parse_bool(value)?,
            "recovery_wait_time" => {
                self.recovery_wait_time = parse_duration(value, 0, i64::MAX)?;
            }
            "recover_any_error" => self.recover_any_error = parse_bool(value)?,
            "restart_with_keyframe" => self.restart_with_keyframe = parse_bool(value)?,
            "timeshift" => self.timeshift = parse_duration(value, 0, i64::MAX)?,
            _ => return Err(AVERROR_OPTION_NOT_FOUND),
        }
        Ok(())
    }

    /// `fifo_deinit` is the `Drop` below (C frees fifo->avf, the queue and
    /// the overflow mutex; the consumer thread owns the inner context).

    /// `av_write_frame(oc, NULL)` — the `FF_OFMT_FLAG_ALLOW_FLUSH` flush path
    /// (`fifo_write_packet` with `pkt == NULL`).
    pub fn write_flush(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.fifo_write_packet(ctx, None)
    }
}

impl OutputFormat for FifoMuxer {
    fn name(&self) -> &'static str {
        FIFO_MUXER_NAME
    }

    fn long_name(&self) -> &'static str {
        FIFO_MUXER_LONG_NAME
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // avformat_write_header: init_muxer -> oformat->init (fifo_init),
        // then oformat->write_header (fifo_write_header).
        self.fifo_init(ctx)?;
        self.fifo_write_header(ctx)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        self.fifo_write_packet(ctx, Some(pkt))
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        self.fifo_write_trailer(ctx)
    }
}

impl Drop for FifoMuxer {
    /// Safety net for callers that never run `write_trailer`: signal the
    /// consumer EOF (and `INT64_MAX` to leave the timeshift wait) and join
    /// it. C is undefined behaviour in this case.
    fn drop(&mut self) {
        if let Some(handle) = self.writer_thread.take() {
            if let Some(queue) = &self.queue {
                queue.set_err_recv(AVERROR_EOF);
            }
            self.queue_duration.store(i64::MAX, Ordering::Relaxed);
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Consumer thread (fifo_consumer_thread and friends)
// ---------------------------------------------------------------------------

/// `fifo_consumer_thread`: drain the queue into the inner muxer until EOF or
/// a non-recoverable error, then write the inner trailer. Returns
/// `write_trailer_ret`.
fn fifo_consumer_thread(ctx: FifoThreadContext) -> i32 {
    // The IO is opened inside this thread (fifo_thread_write_header); the
    // Consumer bundle keeps it next to the context without ever crossing a
    // thread boundary.
    let mut consumer = Consumer { ctx, io: None };
    // FifoMessage msg = {fifo->timeshift ? FIFO_NOOP : FIFO_WRITE_HEADER, {0}};
    let mut msg = FifoMessage {
        type_: if consumer.ctx.timeshift != 0 {
            FifoMessageType::Noop
        } else {
            FifoMessageType::WriteHeader
        },
        pkt: AVPacket::default(),
    };
    // C: ret is always assigned before use (the first iteration always
    // dispatches because recovery_nr starts at 0).
    let mut ret = 0;
    loop {
        let mut just_flushed = false;

        if consumer.ctx.recovery_nr == 0 {
            ret = fifo_thread_dispatch_message(&mut consumer, &mut msg);
        }

        if ret < 0 || consumer.ctx.recovery_nr > 0 {
            let rec_ret = fifo_thread_recover(&mut consumer, &mut msg, ret);
            if rec_ret < 0 {
                consumer.ctx.queue.set_err_send(rec_ret);
                break;
            }
        }

        /* If the queue is full at the moment when fifo_write_packet
         * attempts to insert new message (packet) to the queue,
         * it sets the fifo->overflow_flag to 1 and drops packet.
         * Here in consumer thread, the flag is checked and if it is
         * set, the queue is flushed and flag cleared. */
        {
            let _guard = consumer.ctx.overflow_flag_lock.lock().unwrap();
            if consumer.ctx.overflow_flag.load(Ordering::SeqCst) != 0 {
                consumer.ctx.queue.flush();
                if consumer.ctx.restart_with_keyframe {
                    consumer.ctx.drop_until_keyframe = true;
                }
                consumer.ctx.overflow_flag.store(0, Ordering::SeqCst);
                just_flushed = true;
            }
        }

        if just_flushed {
            av_log(None, AV_LOG_INFO, "FIFO queue flushed\n");
        }

        if consumer.ctx.timeshift != 0 {
            while consumer.ctx.queue_duration.load(Ordering::Relaxed) < consumer.ctx.timeshift {
                av_usleep(10000);
            }
        }

        ret = consumer.ctx.queue.recv(&mut msg, 0);
        if ret < 0 {
            consumer.ctx.queue.set_err_send(ret);
            break;
        }
    }

    fifo_thread_write_trailer(&mut consumer)
}

/// `fifo_thread_dispatch_message`.
fn fifo_thread_dispatch_message(c: &mut Consumer, msg: &mut FifoMessage) -> i32 {
    let mut ret = averror(EINVAL);

    if msg.type_ == FifoMessageType::Noop {
        return 0;
    }

    if !c.ctx.header_written {
        ret = fifo_thread_write_header(c);
        if ret < 0 {
            return ret;
        }
    }

    match msg.type_ {
        FifoMessageType::WriteHeader => {
            // av_assert0(ret >= 0);
            assert!(ret >= 0);
            ret
        }
        FifoMessageType::WritePacket => fifo_thread_write_packet(c, &mut msg.pkt),
        FifoMessageType::FlushOutput => fifo_thread_flush_output(c),
        // av_assert0(0); return AVERROR(EINVAL);  (Noop returned above)
        FifoMessageType::Noop => averror(EINVAL),
    }
}

/// `fifo_thread_write_header`: open the inner output, write the inner
/// header, latch `header_written`.
fn fifo_thread_write_header(c: &mut Consumer) -> i32 {
    let mut format_options: Option<AVDictionary> = None;
    let mut ret = av_dict_copy(&mut format_options, c.ctx.format_options.as_ref(), 0);
    if ret < 0 {
        av_dict_free(&mut format_options);
        return ret;
    }

    // ret = ff_format_output_open(avf2, avf->url, &format_options);
    // (AVIO options are not forwarded — see module docs.)
    if c.ctx.inner_flags & AVFMT_NOFILE == 0 {
        match UrlIo::open(&c.ctx.url, &c.ctx.url_registry) {
            Ok(io) => c.io = Some(io),
            Err(e) => {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("Error opening {}: {}\n", c.ctx.url, av_err2str(e)),
                );
                av_dict_free(&mut format_options);
                return e;
            }
        }
    }

    // for (i = 0;i < avf2->nb_streams; i++) ffstream(avf2->streams[i])->cur_dts = 0;
    // (FFStream.cur_dts is not modeled locally — no-op.)

    // ret = avformat_write_header(avf2, &format_options);
    ret = c.call(|avf2, io, mux| mux.write_header(avf2, io));
    if ret == 0 {
        c.ctx.header_written = true;
    } else {
        // ff_format_io_close(avf2, &avf2->pb);
        close_inner_io(c);
    }

    // Check for options unrecognized by underlying muxer
    if format_options.is_some() {
        let mut entry = None;
        while let Some(e) = av_dict_iterate(format_options.as_ref(), entry) {
            av_log(None, AV_LOG_ERROR, &format!("Unknown option '{}'\n", e.key));
            entry = Some(e);
        }
        ret = averror(EINVAL);
    }

    av_dict_free(&mut format_options);
    ret
}

/// `fifo_thread_flush_output`: `av_write_frame(avf2, NULL)`.
fn fifo_thread_flush_output(c: &mut Consumer) -> i32 {
    c.call(|avf2, io, mux| mux.write_flush(avf2, io))
}

/// `next_duration`: DTS delta to `AV_TIME_BASE_Q` since the last packet of
/// the stream (`0` for the first packet).
fn next_duration(streams: &[AVStream], pkt: &AVPacket, last_dts: &mut i64) -> i64 {
    let st = &streams[pkt.stream_index as usize];
    let dts = av_rescale_q(pkt.dts, st.time_base, AV_TIME_BASE_Q);
    let duration = if *last_dts == AV_NOPTS_VALUE {
        0
    } else {
        dts.wrapping_sub(*last_dts)
    };
    *last_dts = dts;
    duration
}

/// `fifo_thread_write_packet`: drop-until-keyframe filtering, timestamp
/// rescale into the inner time_base, inner `av_write_frame`.
fn fifo_thread_write_packet(c: &mut Consumer, pkt: &mut AVPacket) -> i32 {
    let ctx = &mut c.ctx;
    let stream_codec_type = ctx.streams[pkt.stream_index as usize].codecpar.codec_type;

    if ctx.timeshift != 0 && pkt.dts != AV_NOPTS_VALUE {
        let duration = next_duration(&ctx.streams, pkt, &mut ctx.last_received_dts);
        ctx.queue_duration.fetch_sub(duration, Ordering::Relaxed);
    }

    if ctx.drop_until_keyframe {
        if pkt.flags & pkt_flag::KEY != 0 {
            if !ctx.has_video_stream {
                ctx.drop_until_keyframe = false;
                av_log(None, AV_LOG_VERBOSE, "Keyframe received, recovering...\n");
            } else if stream_codec_type == media_type::VIDEO {
                ctx.drop_until_keyframe = false;
                av_log(None, AV_LOG_VERBOSE, "Video keyframe received, recovering...\n");
            } else {
                av_log(None, AV_LOG_VERBOSE, "Dropping non-video keyframe\n");
                av_packet_unref(pkt);
                return 0;
            }
        } else {
            av_log(None, AV_LOG_VERBOSE, "Dropping non-keyframe packet\n");
            av_packet_unref(pkt);
            return 0;
        }
    }

    let orig_pts = pkt.pts;
    let orig_dts = pkt.dts;
    let orig_duration = pkt.duration;
    let s_idx = pkt.stream_index as usize;
    let src_tb = ctx.streams[s_idx].time_base;
    let dst_tb = ctx.inner.avf2.streams[s_idx].time_base;
    av_packet_rescale_ts(pkt, src_tb, dst_tb);

    let ret = c.call(|avf2, io, mux| mux.write_packet(avf2, io, pkt));
    if ret >= 0 {
        av_packet_unref(pkt);
    } else {
        // avoid scaling twice
        pkt.pts = orig_pts;
        pkt.dts = orig_dts;
        pkt.duration = orig_duration;
    }
    ret
}

/// `fifo_thread_write_trailer`: inner `av_write_trailer` + `deinit_muxer` +
/// `ff_format_io_close`. Returns 0 when the header was never written.
fn fifo_thread_write_trailer(c: &mut Consumer) -> i32 {
    if !c.ctx.header_written {
        return 0;
    }

    let ret = c.call(|avf2, io, mux| mux.write_trailer(avf2, io));
    // deinit_muxer(avf2): oformat->deinit after write_trailer.
    c.call(|avf2, _io, mux| mux.deinit(avf2));
    // ff_format_io_close(avf2, &avf2->pb);
    close_inner_io(c);
    ret
}

/// `ff_format_io_close(avf2, &avf2->pb)`: close (and drop) the inner IO.
fn close_inner_io(c: &mut Consumer) {
    if let Some(io) = c.io.take() {
        let _ = io.close();
    }
}

/// `is_recoverable`.
fn is_recoverable(ctx: &FifoThreadContext, err_no: i32) -> bool {
    if !ctx.attempt_recovery {
        return false;
    }

    if ctx.recover_any_error {
        return err_no != AVERROR_EXIT;
    }

    match err_no {
        // AVERROR(EINVAL) / AVERROR(ENOSYS)
        e if e == averror(EINVAL) || e == averror(ENOSYS) => false,
        AVERROR_EOF | AVERROR_EXIT | AVERROR_PATCHWELCOME => false,
        _ => true,
    }
}

/// `fifo_thread_process_recovery_failure`.
fn fifo_thread_process_recovery_failure(
    ctx: &mut FifoThreadContext,
    pkt: &AVPacket,
    err_no: i32,
) -> i32 {
    av_log(
        None,
        AV_LOG_INFO,
        &format!("Recovery failed: {}\n", av_err2str(err_no)),
    );

    if ctx.recovery_wait_streamtime {
        if pkt.pts == AV_NOPTS_VALUE {
            av_log(
                None,
                AV_LOG_WARNING,
                "Packet does not contain presentation timestamp, recovery will be attempted immediately\n",
            );
        }
        ctx.last_recovery_ts = pkt.pts;
    } else {
        ctx.last_recovery_ts = av_gettime_relative();
    }

    if ctx.max_recovery_attempts != 0 && ctx.recovery_nr >= ctx.max_recovery_attempts {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Maximal number of {} recovery attempts reached.\n",
                ctx.max_recovery_attempts
            ),
        );
        err_no
    } else {
        averror(EAGAIN)
    }
}

/// `fifo_thread_attempt_recovery`.
fn fifo_thread_attempt_recovery(
    c: &mut Consumer,
    msg: &mut FifoMessage,
    err_no: i32,
) -> i32 {
    if !is_recoverable(&c.ctx, err_no) {
        let ret = err_no;
        return recover_fail(msg, ret);
    }

    if c.ctx.header_written {
        c.ctx.write_trailer_ret = fifo_thread_write_trailer(c);
        c.ctx.header_written = false;
    }

    if c.ctx.recovery_nr == 0 {
        c.ctx.last_recovery_ts = if c.ctx.recovery_wait_streamtime {
            AV_NOPTS_VALUE
        } else {
            0
        };
    } else {
        let time_since_recovery;
        if c.ctx.recovery_wait_streamtime {
            if c.ctx.last_recovery_ts == AV_NOPTS_VALUE {
                let tb = c.ctx.streams[msg.pkt.stream_index as usize].time_base;
                time_since_recovery = av_rescale_q(
                    msg.pkt.pts.wrapping_sub(c.ctx.last_recovery_ts),
                    tb,
                    AV_TIME_BASE_Q,
                );
            } else {
                /* Enforce recovery immediately */
                time_since_recovery = c.ctx.recovery_wait_time;
            }
        } else {
            time_since_recovery = av_gettime_relative().wrapping_sub(c.ctx.last_recovery_ts);
        }

        if time_since_recovery < c.ctx.recovery_wait_time {
            return averror(EAGAIN);
        }
    }

    c.ctx.recovery_nr += 1;

    if c.ctx.max_recovery_attempts != 0 {
        av_log(
            None,
            AV_LOG_VERBOSE,
            &format!(
                "Recovery attempt #{}/{}\n",
                c.ctx.recovery_nr, c.ctx.max_recovery_attempts
            ),
        );
    } else {
        av_log(
            None,
            AV_LOG_VERBOSE,
            &format!("Recovery attempt #{}\n", c.ctx.recovery_nr),
        );
    }

    if c.ctx.restart_with_keyframe && c.ctx.drop_pkts_on_overflow {
        c.ctx.drop_until_keyframe = true;
    }

    let ret = fifo_thread_dispatch_message(c, msg);
    if ret < 0 {
        if is_recoverable(&c.ctx, ret) {
            return fifo_thread_process_recovery_failure(&mut c.ctx, &msg.pkt, ret);
        }
        return recover_fail(msg, ret);
    }
    av_log(None, AV_LOG_INFO, "Recovery successful\n");
    c.ctx.recovery_nr = 0;
    0
}

/// `fail:` label of `fifo_thread_attempt_recovery`: free the message and
/// return the error.
fn recover_fail(msg: &mut FifoMessage, ret: i32) -> i32 {
    free_message(msg);
    ret
}

/// `fifo_thread_recover`.
fn fifo_thread_recover(c: &mut Consumer, msg: &mut FifoMessage, err_no: i32) -> i32 {
    let mut ret;
    loop {
        if !c.ctx.recovery_wait_streamtime && c.ctx.recovery_nr > 0 {
            let time_since_recovery =
                av_gettime_relative().wrapping_sub(c.ctx.last_recovery_ts);
            let time_to_wait = (c.ctx.recovery_wait_time - time_since_recovery).max(0);
            if time_to_wait != 0 {
                av_usleep(time_to_wait.min(10000) as u32);
            }
        }

        ret = fifo_thread_attempt_recovery(c, msg, err_no);
        if !(ret == averror(EAGAIN) && !c.ctx.drop_pkts_on_overflow) {
            break;
        }
    }

    if ret == averror(EAGAIN) && c.ctx.drop_pkts_on_overflow {
        if msg.type_ == FifoMessageType::WritePacket {
            av_packet_unref(&mut msg.pkt);
        }
        ret = 0;
    }

    ret
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// `fifo_mux_init`: `avformat_alloc_output_context2` + field copies +
/// `ff_stream_clone` for every stream. The muxer instance comes from the
/// selected format's factory (`oformat->priv_data` + `av_opt_set_defaults`).
fn fifo_mux_init(
    ctx: &mut AVFormatContext,
    desc: &OutputFormatDesc,
    mux: Box<dyn InnerOutputFormat>,
) -> Result<InnerContext, i32> {
    // avformat_alloc_output_context2(&avf2, oformat, NULL, filename): the
    // local AVFormatContext::new models url + oformat name; priv_data is the
    // muxer instance (separate box).
    let mut avf2 = AVFormatContext::new(ctx.url.as_str());
    avf2.format_name = desc.name.to_string();
    // avf2->interrupt_callback / max_delay / opaque / io_close2 / io_open
    // are not modeled locally (documented in the module docs).
    // av_dict_copy(&avf2->metadata, avf->metadata, 0);
    let mut metadata = None;
    let ret = av_dict_copy(&mut metadata, ctx.metadata.as_ref(), 0);
    if ret < 0 {
        return Err(ret);
    }
    avf2.metadata = metadata;
    // avf2->flags = avf->flags;
    avf2.flags = ctx.flags;
    // for (i = 0; i < avf->nb_streams; ++i) ff_stream_clone(avf2, avf->streams[i]);
    for st in &ctx.streams {
        let clone = clone_stream_params(st)?;
        avf2.streams.push(clone);
    }
    Ok(InnerContext { avf2, mux })
}

/// `ff_stream_clone` / `stream_params_copy` (libavformat/avformat.c): the
/// field subset copied into the inner context's streams.
fn clone_stream_params(src: &AVStream) -> Result<AVStream, i32> {
    let mut dst = AVStream::new(src.index);
    dst.id = src.id;
    dst.time_base = src.time_base;
    dst.start_time = src.start_time;
    dst.duration = src.duration;
    dst.nb_frames = src.nb_frames;
    dst.disposition = src.disposition;
    dst.discard = src.discard;
    dst.sample_aspect_ratio = src.sample_aspect_ratio;
    dst.avg_frame_rate = src.avg_frame_rate;
    dst.event_flags = src.event_flags;
    dst.r_frame_rate = src.r_frame_rate;
    dst.pts_wrap_bits = src.pts_wrap_bits;
    // av_dict_free(&dst->metadata); av_dict_copy(&dst->metadata, src->metadata, 0);
    dst.metadata = src.metadata.clone();
    // avcodec_parameters_copy(dst->codecpar, src->codecpar)
    avcodec_parameters_copy(&mut dst.codecpar, &src.codecpar)
        .map_err(|e| if e < 0 { e } else { averror(ENOMEM) })?;
    // av_packet_unref(&dst->attached_pic); if (src->attached_pic.data)
    //     av_packet_ref(&dst->attached_pic, &src->attached_pic);
    if src
        .attached_pic
        .as_ref()
        .is_some_and(|p| p.buf.is_some())
    {
        dst.attached_pic = src.attached_pic.clone();
    }
    Ok(dst)
}

/// Clone a [`UrlProtocolRegistry`] (no `Clone` derive upstream).
fn clone_registry(r: &UrlProtocolRegistry) -> UrlProtocolRegistry {
    let mut nr = UrlProtocolRegistry::new();
    for p in r.protocols() {
        nr.register(*p);
    }
    nr
}

/// `AV_OPT_TYPE_BOOL` string parsing (true/false or integer).
fn parse_bool(value: &str) -> Result<bool, i32> {
    match value.to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => {
            let v: i64 = value.parse().map_err(|_| averror(EINVAL))?;
            Ok(v != 0)
        }
    }
}

/// `AV_OPT_TYPE_INT` range-checked parsing.
fn parse_int(value: &str, min: i64, max: i64) -> Result<i64, i32> {
    let v: i64 = value.parse().map_err(|_| averror(EINVAL))?;
    if v < min || v > max {
        return Err(averror(ERANGE));
    }
    Ok(v)
}

/// `AV_OPT_TYPE_DURATION` parsing (microseconds; bare number = seconds).
fn parse_duration(value: &str, min: i64, max: i64) -> Result<i64, i32> {
    let usecs = av_parse_time_duration(value)?;
    if usecs < min || usecs > max {
        return Err(averror(ERANGE));
    }
    Ok(usecs)
}

// ---------------------------------------------------------------------------
// AVOption table (options[] / fifo_muxer_class, libavformat/fifo.c)
// ---------------------------------------------------------------------------

/// One row of the fifo muxer's `options[]` AVOption table.
#[derive(Clone, Copy, Debug)]
pub struct FifoOptionDef {
    pub name: &'static str,
    pub help: &'static str,
    pub type_: AVOptionType,
    pub default_i64: i64,
    pub min: i64,
    pub max: i64,
    pub flags: i32,
}

/// `options[]` (libavformat/fifo.c) — the fifo muxer AVOptions, in
/// registration order. String defaults (`fifo_format`, `format_opts`) are
/// `NULL` upstream and represented by `default_i64 = 0`.
pub const FIFO_OPTIONS: &[FifoOptionDef] = &[
    FifoOptionDef {
        name: "attempt_recovery",
        help: "Attempt recovery in case of failure",
        type_: AVOptionType::BOOL,
        default_i64: 0,
        min: 0,
        max: 1,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    FifoOptionDef {
        name: "drop_pkts_on_overflow",
        help: "Drop packets on fifo queue overflow not to block encoder",
        type_: AVOptionType::BOOL,
        default_i64: 0,
        min: 0,
        max: 1,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    FifoOptionDef {
        name: "fifo_format",
        help: "Target muxer",
        type_: AVOptionType::STRING,
        default_i64: 0,
        min: 0,
        max: 0,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    FifoOptionDef {
        name: "format_opts",
        help: "Options to be passed to underlying muxer",
        type_: AVOptionType::DICT,
        default_i64: 0,
        min: 0,
        max: 0,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    FifoOptionDef {
        name: "max_recovery_attempts",
        help: "Maximal number of recovery attempts",
        type_: AVOptionType::INT,
        default_i64: FIFO_DEFAULT_MAX_RECOVERY_ATTEMPTS as i64,
        min: 0,
        max: i32::MAX as i64,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    FifoOptionDef {
        name: "queue_size",
        help: "Size of fifo queue",
        type_: AVOptionType::INT,
        default_i64: FIFO_DEFAULT_QUEUE_SIZE as i64,
        min: 1,
        max: i32::MAX as i64,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    FifoOptionDef {
        name: "recovery_wait_streamtime",
        help: "Use stream time instead of real time while waiting for recovery",
        type_: AVOptionType::BOOL,
        default_i64: 0,
        min: 0,
        max: 1,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    FifoOptionDef {
        name: "recovery_wait_time",
        help: "Waiting time between recovery attempts",
        type_: AVOptionType::DURATION,
        default_i64: FIFO_DEFAULT_RECOVERY_WAIT_TIME_USEC,
        min: 0,
        max: i64::MAX,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    FifoOptionDef {
        name: "recover_any_error",
        help: "Attempt recovery regardless of type of the error",
        type_: AVOptionType::BOOL,
        default_i64: 0,
        min: 0,
        max: 1,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    FifoOptionDef {
        name: "restart_with_keyframe",
        help: "Wait for keyframe when restarting output",
        type_: AVOptionType::BOOL,
        default_i64: 0,
        min: 0,
        max: 1,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    FifoOptionDef {
        name: "timeshift",
        help: "Delay fifo output",
        type_: AVOptionType::DURATION,
        default_i64: 0,
        min: 0,
        max: i64::MAX,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
];

// ---------------------------------------------------------------------------
// fifo_test muxer (libavformat/tests/fifo_muxer.c, FIFO_TEST)
// ---------------------------------------------------------------------------

/// `MAX_TST_PACKETS` (libavformat/tests/fifo_muxer.c).
pub const MAX_TST_PACKETS: usize = 128;
/// `SLEEPTIME_50_MS`.
pub const SLEEPTIME_50_MS: u32 = 50000;
/// `SLEEPTIME_10_MS`.
pub const SLEEPTIME_10_MS: u32 = 10000;

/// `FailingMuxerPacketData`: the payload of packets fed to [`FifoTestMuxer`]
/// (12 bytes, native-endian i32 triple like the C struct).
#[derive(Clone, Copy, Debug)]
pub struct FailingMuxerPacketData {
    /// `ret`: return value of the write_packet call.
    pub ret: i32,
    /// `recover_after`: set ret to zero after this number of recovery attempts.
    pub recover_after: i32,
    /// `sleep_time`: sleep for this long in write_packet to simulate long I/O.
    pub sleep_time: u32,
}

impl FailingMuxerPacketData {
    /// Size of the C struct (`sizeof(FailingMuxerPacketData)`).
    pub const SIZE: usize = 12;

    /// Parse from a packet payload (native endian, like the C struct).
    #[must_use]
    pub fn from_payload(data: &[u8]) -> Option<Self> {
        if data.len() < Self::SIZE {
            return None;
        }
        Some(Self {
            ret: i32::from_ne_bytes(data[0..4].try_into().ok()?),
            recover_after: i32::from_ne_bytes(data[4..8].try_into().ok()?),
            sleep_time: u32::from_ne_bytes(data[8..12].try_into().ok()?),
        })
    }

    /// Serialize into a packet payload buffer.
    pub fn to_payload(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::SIZE);
        out.extend_from_slice(&self.ret.to_ne_bytes());
        out.extend_from_slice(&self.recover_after.to_ne_bytes());
        out.extend_from_slice(&self.sleep_time.to_ne_bytes());
        out
    }
}

/// `FifoTestMuxerContext` — the `fifo_test` muxer from the upstream
/// `libavformat/tests/fifo_muxer.c` test tool (only built with `FIFO_TEST`).
///
/// It records the pts of every successfully written packet and can fail
/// every write a configurable number of times (the failure state travels
/// inside the packet payload, mutated in place), which is what the fifo
/// recovery tests drive.
pub struct FifoTestMuxer {
    /// `write_header_ret`.
    pub write_header_ret: i32,
    /// `write_trailer_ret`.
    pub write_trailer_ret: i32,
    /// `print_deinit_summary`.
    pub print_deinit_summary: bool,
    flush_count: i32,
    pts_written: Vec<i32>,
}

impl FifoTestMuxer {
    /// `fifo_test` muxer with the test-tool defaults
    /// (`write_header_ret = write_trailer_ret = 0`,
    /// `print_deinit_summary = 1`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            write_header_ret: 0,
            write_trailer_ret: 0,
            print_deinit_summary: true,
            flush_count: 0,
            pts_written: Vec::with_capacity(MAX_TST_PACKETS),
        }
    }

    /// The recorded pts list (C: `pts_written[0..pts_written_nr]`).
    #[must_use]
    pub fn pts_written(&self) -> &[i32] {
        &self.pts_written
    }

    /// `flush_count`.
    #[must_use]
    pub fn flush_count(&self) -> i32 {
        self.flush_count
    }

    /// The `failing_deinit` summary text (what C `printf`s to stdout), or
    /// `None` when `print_deinit_summary` is 0.
    #[must_use]
    pub fn deinit_summary(&self) -> Option<String> {
        if !self.print_deinit_summary {
            return None;
        }
        let mut s = format!(
            "flush count: {}\npts seen nr: {}\npts seen: ",
            self.flush_count,
            self.pts_written.len()
        );
        for (i, p) in self.pts_written.iter().enumerate() {
            if i != 0 {
                s.push(',');
            }
            s.push_str(&p.to_string());
        }
        s.push('\n');
        Some(s)
    }
}

impl Default for FifoTestMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InnerOutputFormat for FifoTestMuxer {
    /// `fifo_test_header`.
    fn write_header(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> i32 {
        self.write_header_ret
    }

    /// `fifo_test_packet`.
    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
        pkt: &mut AVPacket,
    ) -> i32 {
        // FailingMuxerPacketData *data = (FailingMuxerPacketData*) pkt->data;
        let Some(mut data) = FailingMuxerPacketData::from_payload(pkt.data()) else {
            // C reads past the end of short payloads; the test tool always
            // sends exactly sizeof(FailingMuxerPacketData) bytes.
            return averror(EINVAL);
        };

        if data.recover_after == 0 {
            data.ret = 0;
        } else {
            data.recover_after -= 1;
        }

        let ret = data.ret;

        if data.sleep_time != 0 {
            let mut slept = 0u32;
            while slept < data.sleep_time {
                // ff_check_interrupt(&avf->interrupt_callback) is not modeled
                // (no interrupt callback in the local AVFormatContext).
                av_usleep(SLEEPTIME_10_MS);
                slept += SLEEPTIME_10_MS;
            }
        }

        // write the mutated state back into the (shared) payload
        {
            let payload = pkt.make_writable();
            payload[0..4].copy_from_slice(&data.ret.to_ne_bytes());
            payload[4..8].copy_from_slice(&data.recover_after.to_ne_bytes());
        }

        if ret == 0 {
            // C: int pts_written[] — pkt->pts truncates to i32.
            self.pts_written.push(pkt.pts as i32);
            av_packet_unref(pkt);
        }
        ret
    }

    /// `fifo_test_trailer`.
    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> i32 {
        self.write_trailer_ret
    }

    /// `fifo_test_packet` with `pkt == NULL` (`av_write_frame(s, NULL)`).
    fn write_flush(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> i32 {
        self.flush_count += 1;
        0
    }

    /// `failing_deinit`: print the summary (stdout, like the C printf).
    fn deinit(&mut self, _ctx: &mut AVFormatContext) {
        if let Some(s) = self.deinit_summary() {
            print!("{}", s);
        }
    }
}
