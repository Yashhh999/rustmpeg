//! `libavutil/refstruct.c` + `refstruct.h` (release/9.1) port: reference
//! counted objects with minimal overhead, and pools of them.
//!
//! The C API is built around `void *` and a hidden `RefCount` header in front
//! of the user data. The safe-Rust mapping keeps the same ownership model but
//! makes the user data a generic `T`:
//!
//! | C | Rust |
//! |---|------|
//! | `void *obj` (user data) | [`AVRefStruct<T>`] |
//! | atomic `refcount` | `Arc` strong count |
//! | `AVRefStructOpaque` | [`AVRefStructOpaque`] (`Box<dyn Any + Send + Sync>`) |
//! | `void (*free_cb)(opaque, obj)` | [`AVRefStructFree<T>`] |
//! | `AVRefStructPool` | [`AVRefStructPool<T>`] |
//! | `av_refstruct_unref(void *objp)` | [`av_refstruct_unref`]`(&mut Option<..>)` |
//!
//! `av_refstruct_alloc_ext()` creates a zeroed byte block in C; here the caller
//! supplies the value and [`av_refstruct_allocz`] builds it with
//! `T::default()`. `AV_REFSTRUCT_FLAG_NO_ZEROING` is accepted but cannot be
//! honoured: Rust always initialises a `T`. For pools, C's `memset` zeroing
//! likewise becomes `T::default()` (so `AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME`
//! observably resets a reused entry, exactly like upstream).
//!
//! The pool bookkeeping is the literal one: available entries are a LIFO list,
//! `init_cb` runs on fresh entries, `reset_cb` runs when an entry's last
//! reference is released (before it goes back to the pool), `free_entry_cb`
//! runs when an entry is destroyed after the pool was uninited, and the pool's
//! own free callback runs when the last outstanding entry is gone. The C
//! `atomic_uintptr_t refcount` is the `Arc` strong count of [`PoolInner`].
//!
//! Limits forced by safe Rust:
//! * allocation failure is modelled with the process-wide
//!   [`crate::mem::av_max_alloc`] limit (the exact threshold differs from C
//!   because the Rust metadata layout differs);
//! * a callback that consumed an entry on the init-error path owns it, so the
//!   port never frees it twice (C `av_free()`s the raw block without running a
//!   destructor);
//! * C's pool recycles whole `RefCount` blocks, so a reused entry keeps its
//!   user pointer; the port recycles the payload `T` itself (moved in and out
//!   of the pool), so addresses are not preserved. Reuse is observable through
//!   `init_cb` not running again and through `reset_cb` state.

use std::any::Any;
use std::sync::{Arc, Mutex};

use crate::mem::av_max_alloc_get;

/// `AV_REFSTRUCT_FLAG_NO_ZEROING`: accepted, but Rust always initialises the
/// value (see the module docs).
pub const AV_REFSTRUCT_FLAG_NO_ZEROING: u32 = 1 << 0;
/// `AV_REFSTRUCT_POOL_FLAG_NO_ZEROING`.
pub const AV_REFSTRUCT_POOL_FLAG_NO_ZEROING: u32 = AV_REFSTRUCT_FLAG_NO_ZEROING;
/// `AV_REFSTRUCT_POOL_FLAG_RESET_ON_INIT_ERROR`.
pub const AV_REFSTRUCT_POOL_FLAG_RESET_ON_INIT_ERROR: u32 = 1 << 16;
/// `AV_REFSTRUCT_POOL_FLAG_FREE_ON_INIT_ERROR`.
pub const AV_REFSTRUCT_POOL_FLAG_FREE_ON_INIT_ERROR: u32 = 1 << 17;
/// `AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME`.
pub const AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME: u32 = 1 << 18;

/// C `AVRefStructOpaque`: caller state handed to the callbacks.
pub type AVRefStructOpaque = Box<dyn Any + Send + Sync>;

/// C `void (*free_cb)(AVRefStructOpaque opaque, void *obj)`: consumes the
/// object's contents when the last reference is released.
pub type AVRefStructFree<T> =
    Box<dyn FnOnce(Option<&mut (dyn Any + Send + Sync)>, T) + Send + Sync>;

/// C `int (*init_cb)(AVRefStructOpaque opaque, void *obj)`.
pub type AVRefStructInit<T> =
    Box<dyn Fn(Option<&mut (dyn Any + Send + Sync)>, &mut T) -> i32 + Send + Sync>;
/// C `void (*reset_cb)(AVRefStructOpaque opaque, void *obj)`.
pub type AVRefStructReset<T> =
    Box<dyn Fn(Option<&mut (dyn Any + Send + Sync)>, &mut T) + Send + Sync>;
/// C `void (*free_entry_cb)(AVRefStructOpaque opaque, void *obj)`.
pub type AVRefStructFreeEntry<T> =
    Box<dyn Fn(Option<&mut (dyn Any + Send + Sync)>, T) + Send + Sync>;
/// C `void (*free_cb)(AVRefStructOpaque opaque)` of the pool itself.
pub type AVRefStructPoolFree =
    Box<dyn Fn(Option<&mut (dyn Any + Send + Sync)>) + Send + Sync>;

struct RefStructInner<T> {
    data: Option<T>,
    opaque: Option<AVRefStructOpaque>,
    free_cb: Option<AVRefStructFree<T>>,
}

impl<T> Drop for RefStructInner<T> {
    fn drop(&mut self) {
        if let Some(data) = self.data.take() {
            if let Some(free_cb) = self.free_cb.take() {
                free_cb(self.opaque.as_deref_mut(), data);
            }
        }
    }
}

/// `AVRefStruct`: one reference to a reference-counted object.
pub struct AVRefStruct<T> {
    inner: Arc<RefStructInner<T>>,
}

impl<T> Clone for AVRefStruct<T> {
    /// `av_refstruct_ref()`: refcount bump, no allocation.
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> AVRefStruct<T> {
    /// The object's contents.
    #[must_use]
    pub fn data(&self) -> &T {
        self.inner
            .data
            .as_ref()
            .expect("refstruct data is only taken by the last unref")
    }

    /// Mutable access when this is the only reference
    /// (`av_refstruct_exclusive()`). C hands out a mutable pointer
    /// unconditionally; safe Rust can only do so when unique.
    pub fn data_mut(&mut self) -> Option<&mut T> {
        Arc::get_mut(&mut self.inner)?.data.as_mut()
    }

    /// `av_refstruct_exclusive()`: true when this is the only reference.
    #[must_use]
    pub fn exclusive(&self) -> bool {
        Arc::strong_count(&self.inner) == 1
    }
}

/// Whether a metadata allocation of `bytes` fits in the process-wide
/// `av_max_alloc` limit (C `av_malloc` returns NULL above it).
fn alloc_ok(bytes: usize) -> bool {
    bytes <= av_max_alloc_get()
}

/// `av_refstruct_alloc_ext_c()` / `av_refstruct_alloc_ext()`.
///
/// Returns `None` where C returns NULL (allocation limit). `flags` is a no-op,
/// see the module docs.
pub fn av_refstruct_alloc_ext<T>(
    value: T,
    _flags: u32,
    opaque: Option<AVRefStructOpaque>,
    free_cb: Option<AVRefStructFree<T>>,
) -> Option<AVRefStruct<T>> {
    if !alloc_ok(
        core::mem::size_of::<T>().saturating_add(core::mem::size_of::<RefStructInner<T>>()),
    ) {
        return None;
    }
    Some(AVRefStruct {
        inner: Arc::new(RefStructInner {
            data: Some(value),
            opaque,
            free_cb,
        }),
    })
}

/// `av_refstruct_allocz()`: allocate a zeroed object (`T::default()` in
/// Rust).
pub fn av_refstruct_allocz<T: Default>() -> Option<AVRefStruct<T>> {
    av_refstruct_alloc_ext(T::default(), 0, None, None)
}

/// `av_refstruct_unref()`: drop one reference and set the handle to NULL.
pub fn av_refstruct_unref<T>(objp: &mut Option<AVRefStruct<T>>) {
    *objp = None;
}

/// `av_refstruct_ref()`: create a new reference.
pub fn av_refstruct_ref<T>(obj: &AVRefStruct<T>) -> AVRefStruct<T> {
    obj.clone()
}

/// `av_refstruct_ref_c()`: same as [`av_refstruct_ref`] (the const-ness is
/// irrelevant for a Rust reference).
pub fn av_refstruct_ref_c<T>(obj: &AVRefStruct<T>) -> AVRefStruct<T> {
    obj.clone()
}

/// `av_refstruct_replace()`: make `dstp` refer to `src` (or NULL).
pub fn av_refstruct_replace<T>(
    dstp: &mut Option<AVRefStruct<T>>,
    src: Option<&AVRefStruct<T>>,
) {
    if let (Some(dst), Some(src)) = (dstp.as_ref(), src)
        && Arc::ptr_eq(&dst.inner, &src.inner)
    {
        return;
    }
    *dstp = None;
    if let Some(src) = src {
        *dstp = Some(src.clone());
    }
}

/// `av_refstruct_exclusive()`.
#[must_use]
pub fn av_refstruct_exclusive<T>(obj: &AVRefStruct<T>) -> bool {
    obj.exclusive()
}

// ------------------------------------------------------------------ pool

struct PoolState<T> {
    available: Vec<T>,
    uninited: bool,
}

struct PoolInner<T> {
    state: Mutex<PoolState<T>>,
    opaque: Mutex<Option<AVRefStructOpaque>>,
    init_cb: Option<AVRefStructInit<T>>,
    reset_cb: Option<AVRefStructReset<T>>,
    free_entry_cb: Option<AVRefStructFreeEntry<T>>,
    free_cb: Mutex<Option<AVRefStructPoolFree>>,
    entry_flags: u32,
    pool_flags: u32,
}

impl<T> Drop for PoolInner<T> {
    /// `pool_free()`: the last pool reference is gone.
    fn drop(&mut self) {
        let free_cb = self
            .free_cb
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(free_cb) = free_cb {
            let mut opaque = self.opaque.lock().unwrap_or_else(|e| e.into_inner());
            free_cb(opaque.as_deref_mut());
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl<T: Default + Send + 'static> PoolInner<T> {
    /// `refstruct_pool_get_ext()`.
    fn get(pool: &Arc<Self>) -> Option<AVRefStruct<T>> {
        let reused = {
            let mut state = lock(&pool.state);
            state.available.pop()
        };

        let mut entry = match reused {
            Some(entry) => entry,
            None => {
                let mut entry = T::default();
                if let Some(init_cb) = &pool.init_cb {
                    let ret = {
                        let mut opaque = lock(&pool.opaque);
                        init_cb(opaque.as_deref_mut(), &mut entry)
                    };
                    if ret < 0 {
                        if pool.pool_flags & AV_REFSTRUCT_POOL_FLAG_RESET_ON_INIT_ERROR != 0 {
                            if let Some(reset_cb) = &pool.reset_cb {
                                let mut opaque = lock(&pool.opaque);
                                reset_cb(opaque.as_deref_mut(), &mut entry);
                            }
                        }
                        if pool.pool_flags & AV_REFSTRUCT_POOL_FLAG_FREE_ON_INIT_ERROR != 0 {
                            if let Some(free_entry_cb) = &pool.free_entry_cb {
                                let mut opaque = lock(&pool.opaque);
                                free_entry_cb(opaque.as_deref_mut(), entry);
                            }
                        }
                        return None;
                    }
                }
                entry
            }
        };

        if pool.pool_flags & AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME != 0 {
            entry = T::default();
        }

        // atomic_fetch_add(&pool->refcount, 1): the returned entry holds a
        // pool reference until it comes back.
        let pool2 = Arc::clone(pool);
        let free_cb: AVRefStructFree<T> = Box::new(move |_opaque, mut data: T| {
            // ref->free_cb == pool_reset_entry.
            if let Some(reset_cb) = &pool2.reset_cb {
                let mut opaque = lock(&pool2.opaque);
                reset_cb(opaque.as_deref_mut(), &mut data);
            }
            // ref->free == pool_return_entry.
            enum Returned<T> {
                ToPool,
                Free(T),
            }
            let action = {
                let mut state = lock(&pool2.state);
                if state.uninited {
                    Returned::Free(data)
                } else {
                    state.available.push(data);
                    Returned::ToPool
                }
            };
            if let Returned::Free(data) = action {
                if let Some(free_entry_cb) = &pool2.free_entry_cb {
                    let mut opaque = lock(&pool2.opaque);
                    free_entry_cb(opaque.as_deref_mut(), data);
                }
            }
            // dropping pool2 is C's atomic_fetch_sub(&pool->refcount, 1).
        });

        av_refstruct_alloc_ext(entry, pool.entry_flags, None, Some(free_cb))
    }
}

/// `AVRefStructPool`: a thread-safe pool of reusable objects.
pub struct AVRefStructPool<T> {
    inner: Arc<PoolInner<T>>,
}

impl<T> Drop for AVRefStructPool<T> {
    /// `refstruct_pool_uninit()`: mark the pool as uninited and free the
    /// entries resting in it. Outstanding entries are freed when returned.
    fn drop(&mut self) {
        let entries = {
            let mut state = lock(&self.inner.state);
            if state.uninited {
                return;
            }
            state.uninited = true;
            std::mem::take(&mut state.available)
        };
        if let Some(free_entry_cb) = &self.inner.free_entry_cb {
            for entry in entries {
                let mut opaque = lock(&self.inner.opaque);
                free_entry_cb(opaque.as_deref_mut(), entry);
            }
        }
    }
}

impl<T: Default + Send + 'static> AVRefStructPool<T> {
    /// `av_refstruct_pool_alloc()`: a pool whose entries are
    /// `T::default()`.
    pub fn alloc(flags: u32) -> Option<Self> {
        Self::alloc_ext(flags, None, None, None, None, None)
    }

    /// `av_refstruct_pool_alloc_ext_c()` / `av_refstruct_pool_alloc_ext()`.
    pub fn alloc_ext(
        flags: u32,
        opaque: Option<AVRefStructOpaque>,
        init_cb: Option<AVRefStructInit<T>>,
        reset_cb: Option<AVRefStructReset<T>>,
        free_entry_cb: Option<AVRefStructFreeEntry<T>>,
        free_cb: Option<AVRefStructPoolFree>,
    ) -> Option<Self> {
        if !alloc_ok(core::mem::size_of::<PoolInner<T>>()) {
            return None;
        }
        let mut entry_flags = flags & AV_REFSTRUCT_POOL_FLAG_NO_ZEROING;
        let mut pool_flags = flags;
        // Filter out nonsense combinations to avoid checks later.
        if reset_cb.is_none() {
            pool_flags &= !AV_REFSTRUCT_POOL_FLAG_RESET_ON_INIT_ERROR;
        }
        if free_entry_cb.is_none() {
            pool_flags &= !AV_REFSTRUCT_POOL_FLAG_FREE_ON_INIT_ERROR;
        }
        if flags & AV_REFSTRUCT_POOL_FLAG_ZERO_EVERY_TIME != 0 {
            // Zeroing happens before every use, so zeroing at allocation is
            // unnecessary.
            entry_flags |= AV_REFSTRUCT_FLAG_NO_ZEROING;
        }
        Some(Self {
            inner: Arc::new(PoolInner {
                state: Mutex::new(PoolState {
                    available: Vec::new(),
                    uninited: false,
                }),
                opaque: Mutex::new(opaque),
                init_cb,
                reset_cb,
                free_entry_cb,
                free_cb: Mutex::new(free_cb),
                entry_flags,
                pool_flags,
            }),
        })
    }

    /// `av_refstruct_pool_get()`: get a new or recycled entry.
    pub fn get(&self) -> Option<AVRefStruct<T>> {
        PoolInner::get(&self.inner)
    }
}

/// `av_refstruct_pool_alloc()`.
pub fn av_refstruct_pool_alloc<T: Default + Send + 'static>(
    flags: u32,
) -> Option<AVRefStructPool<T>> {
    AVRefStructPool::alloc(flags)
}

/// `av_refstruct_pool_alloc_ext_c()` / `av_refstruct_pool_alloc_ext()`.
#[allow(clippy::too_many_arguments)]
pub fn av_refstruct_pool_alloc_ext<T: Default + Send + 'static>(
    flags: u32,
    opaque: Option<AVRefStructOpaque>,
    init_cb: Option<AVRefStructInit<T>>,
    reset_cb: Option<AVRefStructReset<T>>,
    free_entry_cb: Option<AVRefStructFreeEntry<T>>,
    free_cb: Option<AVRefStructPoolFree>,
) -> Option<AVRefStructPool<T>> {
    AVRefStructPool::alloc_ext(flags, opaque, init_cb, reset_cb, free_entry_cb, free_cb)
}

/// `av_refstruct_pool_get()`.
pub fn av_refstruct_pool_get<T: Default + Send + 'static>(
    pool: &AVRefStructPool<T>,
) -> Option<AVRefStruct<T>> {
    pool.get()
}

/// `av_refstruct_pool_uninit()`: frees the pool handle; the pool itself is
/// released once every outstanding entry is returned.
pub fn av_refstruct_pool_uninit<T>(ppool: &mut Option<AVRefStructPool<T>>) {
    *ppool = None;
}
