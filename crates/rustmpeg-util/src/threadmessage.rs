//! `libavutil/threadmessage.c` + `threadmessage.h` (release/9.1) port: the
//! thread-safe message queue `AVThreadMessageQueue`.
//!
//! The C queue is an `AVFifo` of fixed-size (`elsize` byte) messages guarded by
//! a mutex and two condition variables. In Rust the element type replaces
//! `elsize`: [`AVThreadMessageQueue<T>`] stores `T` values in a `VecDeque`,
//! sends move a `T` in and receives move one out (C copies `elsize` bytes), and
//! the optional `free_func(void *msg)` becomes
//! `Box<dyn FnMut(T) + Send>`.
//!
//! The algorithm is the literal one: `send`/`recv` wait on their condition
//! variable while the queue is full/empty and the corresponding error code is
//! zero, `AV_THREAD_MESSAGE_NONBLOCK` turns a wait into `AVERROR(EAGAIN)`, a
//! non-zero send/recv error is returned once the operation can no longer
//! proceed, and `av_thread_message_flush()` broadcasts to senders.
//!
//! Quirk kept from upstream: `av_thread_message_flush()` only drains the FIFO
//! when a free callback is installed (`if (mq->free_func)
//! av_fifo_read_to_cb(...)`); without one the messages stay queued. Verified
//! against release/9.1: `before=2 after=2`.
//!
//! Differences forced by safe Rust:
//! * `elsize == 0` (a zero-sized `T`) divides by zero in C; the port returns
//!   `AVERROR(EINVAL)`.
//! * Allocation failure is modelled with the process-wide
//!   [`crate::mem::av_max_alloc`] limit plus `VecDeque::try_reserve_exact`.
//! * The C `free_func` is invoked while the queue lock is held; the port does
//!   the same, so a callback that re-enters the queue deadlocks exactly like C.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

use crate::error::averror;
use crate::mem::{av_max_alloc_get, EINVAL, ENOMEM};

/// POSIX `EAGAIN` (also the UCRT value).
pub const EAGAIN: i32 = 11;

/// `AV_THREAD_MESSAGE_NONBLOCK`: perform the operation without waiting.
pub const AV_THREAD_MESSAGE_NONBLOCK: u32 = 1;

struct State<T> {
    fifo: VecDeque<T>,
    capacity: usize,
    err_send: i32,
    err_recv: i32,
    free_func: Option<Box<dyn FnMut(T) + Send>>,
}

/// `AVThreadMessageQueue`: a bounded queue of messages shared between threads.
pub struct AVThreadMessageQueue<T> {
    state: Mutex<State<T>>,
    cond_recv: Condvar,
    cond_send: Condvar,
}

impl<T> AVThreadMessageQueue<T> {
    /// `av_thread_message_queue_alloc()`: `nelem` is the maximum number of
    /// elements, `elsize` is `size_of::<T>()`.
    ///
    /// # Errors
    /// `AVERROR(EINVAL)` when `T` is zero-sized or `nelem * size_of::<T>()`
    /// would overflow `INT_MAX`; `AVERROR(ENOMEM)` when the FIFO allocation is
    /// refused (including by `av_max_alloc`).
    pub fn alloc(nelem: usize) -> Result<Self, i32> {
        let elsize = core::mem::size_of::<T>();
        // C: if (nelem > INT_MAX / elsize) return AVERROR(EINVAL);
        // elsize == 0 is a division by zero in C.
        if elsize == 0 || nelem > (i32::MAX as usize) / elsize {
            return Err(averror(EINVAL));
        }
        let fifo_bytes = nelem.checked_mul(elsize).ok_or_else(|| averror(ENOMEM))?;
        // av_mallocz(sizeof(*rmq)) + av_fifo_alloc2(nelem, elsize, 0).
        if fifo_bytes > av_max_alloc_get() || core::mem::size_of::<State<T>>() > av_max_alloc_get()
        {
            return Err(averror(ENOMEM));
        }
        let mut fifo = VecDeque::new();
        fifo.try_reserve_exact(nelem)
            .map_err(|_| averror(ENOMEM))?;
        Ok(Self {
            state: Mutex::new(State {
                fifo,
                capacity: nelem,
                err_send: 0,
                err_recv: 0,
                free_func: None,
            }),
            cond_recv: Condvar::new(),
            cond_send: Condvar::new(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl<T: Send> AVThreadMessageQueue<T> {
    /// `av_thread_message_queue_send()`: enqueue `msg`, waiting for space
    /// unless [`AV_THREAD_MESSAGE_NONBLOCK`] is set.
    ///
    /// Returns 0, `AVERROR(EAGAIN)` when non-blocking and full, or the error
    /// set by [`Self::set_err_send`].
    pub fn send(&self, msg: T, flags: u32) -> i32 {
        let mut st = self.lock();
        while st.err_send == 0 && st.fifo.len() >= st.capacity {
            if flags & AV_THREAD_MESSAGE_NONBLOCK != 0 {
                return averror(EAGAIN);
            }
            st = self.cond_send.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.err_send != 0 {
            return st.err_send;
        }
        st.fifo.push_back(msg);
        self.cond_recv.notify_one();
        0
    }

    /// `av_thread_message_queue_recv()`: dequeue one message, waiting for one
    /// unless [`AV_THREAD_MESSAGE_NONBLOCK`] is set.
    ///
    /// Queued messages are returned even after a recv error has been set; the
    /// error is returned only once the queue is empty.
    ///
    /// # Errors
    /// `AVERROR(EAGAIN)` when non-blocking and empty, or the error set by
    /// [`Self::set_err_recv`].
    pub fn recv(&self, flags: u32) -> Result<T, i32> {
        let mut st = self.lock();
        loop {
            if let Some(msg) = st.fifo.pop_front() {
                self.cond_send.notify_one();
                return Ok(msg);
            }
            if st.err_recv != 0 {
                return Err(st.err_recv);
            }
            if flags & AV_THREAD_MESSAGE_NONBLOCK != 0 {
                return Err(averror(EAGAIN));
            }
            st = self.cond_recv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// `av_thread_message_queue_set_err_send()`: broadcasts to senders.
    pub fn set_err_send(&self, err: i32) {
        let mut st = self.lock();
        st.err_send = err;
        self.cond_send.notify_all();
    }

    /// `av_thread_message_queue_set_err_recv()`: broadcasts to receivers.
    pub fn set_err_recv(&self, err: i32) {
        let mut st = self.lock();
        st.err_recv = err;
        self.cond_recv.notify_all();
    }

    /// `av_thread_message_queue_set_free_func()`: callback invoked on
    /// messages removed by [`Self::flush`] (and by dropping the queue).
    pub fn set_free_func(&self, free_func: Option<Box<dyn FnMut(T) + Send>>) {
        self.lock().free_func = free_func;
    }

    /// `av_thread_message_flush()`: if a free callback is installed, read and
    /// free every queued message, then wake all senders.
    pub fn flush(&self) {
        self.flush_impl();
    }
}

impl<T> AVThreadMessageQueue<T> {
    /// The body of `av_thread_message_flush()`, also used from `Drop`.
    fn flush_impl(&self) {
        let mut st = self.lock();
        if st.free_func.is_some() {
            while let Some(msg) = st.fifo.pop_front() {
                let free_func = st.free_func.as_mut().expect("checked above");
                free_func(msg);
            }
        }
        // only the senders need to be notified since the queue is empty and
        // there is nothing to read
        self.cond_send.notify_all();
    }

    /// `av_thread_message_queue_nb_elems()`.
    #[must_use]
    pub fn nb_elems(&self) -> i32 {
        self.lock().fifo.len() as i32
    }
}

impl<T> Drop for AVThreadMessageQueue<T> {
    /// `av_thread_message_queue_free()`: flush, then release the FIFO (and
    /// with it any message that is still queued).
    fn drop(&mut self) {
        self.flush_impl();
    }
}

/// `av_thread_message_queue_alloc()` (the out pointer becomes the return
/// value).
pub fn av_thread_message_queue_alloc<T>(nelem: usize) -> Result<AVThreadMessageQueue<T>, i32> {
    AVThreadMessageQueue::alloc(nelem)
}

/// `av_thread_message_queue_free()`: frees the queue and sets the handle to
/// NULL.
pub fn av_thread_message_queue_free<T>(mq: &mut Option<AVThreadMessageQueue<T>>) {
    *mq = None;
}

/// `av_thread_message_queue_send()`.
pub fn av_thread_message_queue_send<T: Send>(
    mq: &AVThreadMessageQueue<T>,
    msg: T,
    flags: u32,
) -> i32 {
    mq.send(msg, flags)
}

/// `av_thread_message_queue_recv()` (the out pointer becomes the return
/// value).
pub fn av_thread_message_queue_recv<T: Send>(
    mq: &AVThreadMessageQueue<T>,
    flags: u32,
) -> Result<T, i32> {
    mq.recv(flags)
}

/// `av_thread_message_queue_set_err_send()`.
pub fn av_thread_message_queue_set_err_send<T: Send>(
    mq: &AVThreadMessageQueue<T>,
    err: i32,
) {
    mq.set_err_send(err);
}

/// `av_thread_message_queue_set_err_recv()`.
pub fn av_thread_message_queue_set_err_recv<T: Send>(
    mq: &AVThreadMessageQueue<T>,
    err: i32,
) {
    mq.set_err_recv(err);
}

/// `av_thread_message_queue_set_free_func()`.
pub fn av_thread_message_queue_set_free_func<T: Send>(
    mq: &AVThreadMessageQueue<T>,
    free_func: Option<Box<dyn FnMut(T) + Send>>,
) {
    mq.set_free_func(free_func);
}

/// `av_thread_message_queue_nb_elems()`.
pub fn av_thread_message_queue_nb_elems<T>(mq: &AVThreadMessageQueue<T>) -> i32 {
    mq.nb_elems()
}

/// `av_thread_message_flush()`.
pub fn av_thread_message_flush<T: Send>(mq: &AVThreadMessageQueue<T>) {
    mq.flush();
}
