//! `libavformat/cache.c` — the `cache` URL protocol, FFmpeg release/9.1.
//!
//! The `cache` protocol wraps a nested URL (`cache:<nested>`) and transparently
//! caches the bytes it reads into an append-only temporary file, so that
//! seeking backwards (and re-reading) is served from the local cache instead of
//! the (possibly non-seekable or slow) inner stream. It is the protocol behind
//! `ffmpeg -i cache:file:...`.
//!
//! Ported literally:
//! - `CacheEntry` -> [`CacheEntry`];
//! - `CacheContext` -> [`CacheContext`] (all C fields; `fd` is an
//!   `Option<File>`, `filename` an `Option<PathBuf>`, `root` an arena index);
//! - `cmp()` -> [`cache_cmp`] (`FFDIFFSIGN` on `logical_pos`);
//! - `cache_open()` -> [`cache_open`] / [`CacheContext::open`];
//! - `add_entry()` -> [`add_entry`];
//! - `cache_read()` -> [`cache_read`] / [`CacheContext::read`];
//! - `cache_seek()` -> [`cache_seek`] / [`CacheContext::seek`];
//! - `enu_free()` -> [`enu_free`] (a no-op, see below);
//! - `cache_close()` -> [`cache_close`] / [`CacheContext::close`];
//! - `options[]` + `cache_context_class` -> [`cache_option_class`] and
//!   [`apply_cache_options`] (the `av_opt_set_dict(priv_data, &opts)` of
//!   `url_alloc_for_protocol()`).
//!
//! # Rust model
//!
//! * `URLContext` private data in `rustmpeg-format-core` is the closed
//!   `URLPrivData` enum (no `CacheContext` variant), so the protocol cannot
//!   be plugged into `url::UrlProtocolRegistry` and is not exposed as a
//!   `URLProtocol` table entry (the same limit documented by
//!   `rustmpeg-format-core::data_uri`, `rustmpeg-formats-subs`' `subfile`
//!   and this crate's `crypto`). The protocol state lives in
//!   [`CacheContext`], whose nested stream is a real
//!   `rustmpeg-format-core` [`URLContext`] opened through
//!   `ffurl_open_whitelist()`; it implements [`AvioRead`] so it can be fed
//!   directly to every demuxer in this workspace.
//! * The C `URLContext *h` is flattened: the fields the protocol reads
//!   through `h` (`protocol_whitelist`/`protocol_blacklist`) are explicit
//!   arguments of [`cache_open`].
//! * `CacheContext.inner` is a `RefCell<Option<URLContext>>` and
//!   `end`/`is_true_eof` are `Cell<_>` because [`AvioRead::avio_size`] takes
//!   `&self` while the C `AVSEEK_SIZE` branch of `cache_seek()` needs
//!   `&mut URLContext` (same pattern as `crypto`).
//! * The C `struct AVTreeNode *root` is a [`rustmpeg_util::tree::AVTree`]
//!   arena; `root` is the arena index of the root node ([`AV_TREE_NULL`] is
//!   C NULL). The arena API has no mutable element access, so the C
//!   `entry->size += ret` is modelled as remove + re-insert of the updated
//!   entry (the key set — and therefore every observable lookup — is
//!   unchanged; only the AVL shape may differ).
//!
//! # Upstream quirks preserved (bit-exact, do not "fix")
//!
//! * **`add_entry()`'s return value is ignored** by `cache_read()` (C calls
//!   `add_entry(h, buf, r);` without checking); a failed cache write still
//!   returns the freshly read bytes to the caller.
//! * **`av_assert0()` is always-on**: `entry->logical_pos <= c->logical_pos`
//!   in `cache_read()` and `c->end >= c->logical_pos` on the EOF path, plus
//!   `c->is_true_eof` in the `SEEK_END` read-ahead loop, are `assert!()`.
//! * **`AVSEEK_SIZE` on an empty stream returns `AVERROR(EINVAL)`**, not 0:
//!   the inner size probe returns 0, the `SEEK_END` fallback seeks to -1
//!   (which fails), and the negative result is returned. `ffprobe` then
//!   reports `size=N/A` for `cache:file:empty` while `file:empty` reports
//!   `size=0`.
//! * **`SEEK_END` is only resolved through `c->end` once `is_true_eof` is
//!   set**; before any EOF/`AVSEEK_SIZE` probe, `SEEK_END` goes to the inner
//!   protocol.
//! * **The read-ahead loop** (`cache_seek()`'s `goto resolve_eof`) reads
//!   32768-byte chunks through `cache_read()` until the target position is
//!   reached; hitting `AVERROR_EOF` with `SEEK_END` re-enters the
//!   `SEEK_END && is_true_eof` branch (modelled with a labeled loop).
//! * **`unlink()` of the tempfile**: C keeps the name when unlink fails
//!   (Windows/MSVC cannot delete an open file) and retries at close. Rust's
//!   `File` shares delete access, so `remove_file()` succeeds and the name
//!   is dropped immediately on every platform; the close-time retry only
//!   runs when the unlink failed for another reason.
//! * **`cache_close()` always returns 0** and logs the hit/miss statistics
//!   at INFO level (not emitted here).
//!
//! # Documented deviations / limits
//!
//! * `av_log()` diagnostics are not emitted (this crate has no log context).
//! * The `AVIOInterruptCB` and the leftover `AVDictionary` options are not
//!   propagated to the nested protocol: `rustmpeg-format-core`'s
//!   `ffurl_open_whitelist()` takes neither (the whitelist/blacklist are
//!   propagated explicitly).
//! * `av_malloc()`/`av_tree_node_alloc()` never fail here (Rust aborts on
//!   OOM), so the C `AVERROR(ENOMEM)` path is unreachable.
//! * A `CacheContext` must not be used after [`CacheContext::close`]
//!   (C frees the whole `URLContext`; here the fields are left in a closed
//!   state and a second `close()` is a harmless no-op — C would
//!   double-close the fd).
//! * Reads/seeks before a successful open fall through to the (absent)
//!   inner stream / return `AVERROR(EBADF)` instead of using C's zeroed
//!   fd 0.
//! * `enu_free` is a no-op: the Rust arena owns the elements and drops them
//!   in [`AVTree::destroy`].
//! * The C `av_tree_insert()` duplicate check compares element pointers;
//!   the Rust port compares values. A duplicate insert with byte-identical
//!   content is unreachable (a zero-size entry can never be produced by a
//!   successful `add_entry`), so the two are equivalent in practice.
//! * Signed-overflow sites (`pos += c->logical_pos`, `entry->size += ret`,
//!   the `logical_pos + size` extend checks) use `wrapping_*` where C has
//!   undefined behaviour; the values are non-negative and bounded by the
//!   file size in every reachable path.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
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
    clippy::manual_midpoint,
    clippy::trivially_copy_pass_by_ref,
    clippy::default_constructed_unit_structs,
    clippy::unnecessary_cast,
    clippy::needless_range_loop,
    clippy::missing_fields_in_debug,
    // Literal C control flow / stack layout: `if (!extends)`, the nested
    // read-ahead `if`s and the C `uint8_t tmp[32768]` stack scratch buffer.
    clippy::if_not_else,
    clippy::collapsible_if,
    clippy::large_stack_arrays
)]

use std::cell::{Cell, RefCell};
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use rustmpeg_format_core::avio::{AVSEEK_FORCE, AVSEEK_SIZE, AvioRead};
use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_END, SEEK_SET};
use rustmpeg_format_core::url::{
    URLContext, UrlProtocolRegistry, ffurl_closep, ffurl_open_whitelist, ffurl_read2,
    ffurl_seek2,
};
use rustmpeg_util::avstring::av_strstart;
use rustmpeg_util::error::{AVERROR_EOF, averror};
use rustmpeg_util::file_open::{avpriv_tempfile, from_io_error};
use rustmpeg_util::opt::{
    AVClass, AVOption, AVOptionType, AV_OPT_FLAG_DECODING_PARAM, AVDictionary, OptDefaultValue,
    OptObject, av_opt_get_int, av_opt_set_defaults, av_opt_set_dict,
};
use rustmpeg_util::tree::{AVTree, AV_TREE_NULL};

/// POSIX `EBADF` (9).
const EBADF: i32 = 9;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(EBADF)`.
const AVERROR_EBADF: i32 = averror(EBADF);

/// `ff_cache_protocol.name`.
pub const CACHE_PROTOCOL_NAME: &str = "cache";

/// `CacheEntry` (C struct).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheEntry {
    /// `int64_t logical_pos`.
    pub logical_pos: i64,
    /// `int64_t physical_pos`.
    pub physical_pos: i64,
    /// `int size`.
    pub size: i32,
}

/// `CacheContext` (C struct).
///
/// The AVOption-settable `read_ahead_limit` field is public through the
/// accessors; the byte buffers and stream state are private.
pub struct CacheContext {
    /// `int fd`: the append-only temporary cache file (None before a
    /// successful open / after close; C keeps a raw fd that is 0 when the
    /// tempfile creation failed).
    fd: Option<File>,
    /// `char *filename`: the tempfile name, kept only when `unlink()` failed
    /// so close can retry (None on POSIX and on Rust/Windows, where the open
    /// file is delete-sharing).
    filename: Option<PathBuf>,
    /// `struct AVTreeNode *root`: the AVL tree of cache entries. The Rust
    /// [`AVTree`] arena owns the nodes; `root` is the arena index of the
    /// root ([`AV_TREE_NULL`] == C NULL).
    tree: AVTree<CacheEntry>,
    root: usize,
    /// `int64_t logical_pos`.
    logical_pos: i64,
    /// `int64_t cache_pos`.
    cache_pos: i64,
    /// `int64_t inner_pos`.
    inner_pos: i64,
    /// `int64_t end` (`Cell` for [`AvioRead::avio_size`]).
    end: Cell<i64>,
    /// `int is_true_eof` (`Cell` for [`AvioRead::avio_size`]).
    is_true_eof: Cell<i32>,
    /// `URLContext *inner` (None once closed; `RefCell` for
    /// [`AvioRead::avio_size`]).
    inner: RefCell<Option<URLContext>>,
    /// `int64_t cache_hit`.
    cache_hit: i64,
    /// `int64_t cache_miss`.
    cache_miss: i64,
    /// `int read_ahead_limit` (AVOption default 65536, applied by
    /// [`apply_cache_options`]; [`CacheContext::new`] already models the
    /// post-`av_opt_set_defaults` state).
    read_ahead_limit: i32,
}

impl Default for CacheContext {
    /// A zeroed context, like C's `av_mallocz(priv_data_size)` followed by
    /// `av_opt_set_defaults()` (so `read_ahead_limit` starts at 65536).
    fn default() -> Self {
        Self {
            fd: None,
            filename: None,
            tree: AVTree::new(),
            root: AV_TREE_NULL,
            logical_pos: 0,
            cache_pos: 0,
            inner_pos: 0,
            end: Cell::new(0),
            is_true_eof: Cell::new(0),
            inner: RefCell::new(None),
            cache_hit: 0,
            cache_miss: 0,
            read_ahead_limit: 65536,
        }
    }
}

impl fmt::Debug for CacheContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The file handle, tree arena and nested URLContext are omitted.
        f.debug_struct("CacheContext")
            .field("filename", &self.filename)
            .field("root", &self.root)
            .field("logical_pos", &self.logical_pos)
            .field("cache_pos", &self.cache_pos)
            .field("inner_pos", &self.inner_pos)
            .field("end", &self.end.get())
            .field("is_true_eof", &self.is_true_eof.get())
            .field("cache_hit", &self.cache_hit)
            .field("cache_miss", &self.cache_miss)
            .field("read_ahead_limit", &self.read_ahead_limit)
            .finish_non_exhaustive()
    }
}

impl CacheContext {
    /// A zeroed context (C `av_mallocz(priv_data_size)` + `av_opt_set_defaults`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// [`CacheContext::open_with_whitelist`] with no parent whitelist/blacklist.
    ///
    /// # Errors
    ///
    /// Returns the negative `AVERROR` from [`apply_cache_options`] (bad
    /// option value) or [`cache_open`] (tempfile creation / nested open
    /// failure).
    pub fn open(
        url: &str,
        flags: i32,
        options: &mut Option<AVDictionary>,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        Self::open_with_whitelist(url, flags, options, None, None, registry)
    }

    /// [`CacheContext::open`] with explicit parent whitelist/blacklist.
    ///
    /// # Errors
    ///
    /// Same as [`CacheContext::open`]; the whitelist/blacklist are forwarded
    /// to the nested `ffurl_open_whitelist()`.
    pub fn open_with_whitelist(
        url: &str,
        flags: i32,
        options: &mut Option<AVDictionary>,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        let mut c = Self::new();
        let ret = apply_cache_options(&mut c, options);
        if ret < 0 {
            return Err(ret);
        }
        let ret = cache_open(&mut c, url, flags, whitelist, blacklist, registry);
        if ret < 0 {
            Err(ret)
        } else {
            Ok(c)
        }
    }

    /// `cache_read()`: read up to `buf.len()` cached bytes.
    /// Returns `AVERROR_EOF` when the stream is exhausted.
    pub fn read(&mut self, buf: &mut [u8]) -> i32 {
        cache_read(self, buf)
    }

    /// `cache_seek()`: seek in the cached stream.
    pub fn seek(&mut self, pos: i64, whence: i32) -> i64 {
        cache_seek(self, pos, whence)
    }

    /// `cache_close()`: close the cache file and the nested stream.
    pub fn close(&mut self) -> i32 {
        cache_close(self)
    }

    /// `c->cache_hit`.
    #[must_use]
    pub fn cache_hit(&self) -> i64 {
        self.cache_hit
    }

    /// `c->cache_miss`.
    #[must_use]
    pub fn cache_miss(&self) -> i64 {
        self.cache_miss
    }

    /// `c->logical_pos`.
    #[must_use]
    pub fn logical_pos(&self) -> i64 {
        self.logical_pos
    }

    /// `c->inner_pos`.
    #[must_use]
    pub fn inner_pos(&self) -> i64 {
        self.inner_pos
    }

    /// `c->end`.
    #[must_use]
    pub fn end(&self) -> i64 {
        self.end.get()
    }

    /// `c->is_true_eof`.
    #[must_use]
    pub fn is_true_eof(&self) -> bool {
        self.is_true_eof.get() != 0
    }

    /// `c->read_ahead_limit`.
    #[must_use]
    pub fn read_ahead_limit(&self) -> i32 {
        self.read_ahead_limit
    }

    /// Set `c->read_ahead_limit` (the AVOption of the same name).
    pub fn set_read_ahead_limit(&mut self, v: i32) {
        self.read_ahead_limit = v;
    }

    /// All cache entries in tree order (debug/testing helper; the C code
    /// never enumerates the tree except to free it).
    #[must_use]
    pub fn entries(&self) -> Vec<CacheEntry> {
        let mut out = Vec::new();
        self.tree
            .enumerate(self.root, &mut out, None, &mut |v, e| v.push(*e));
        out
    }

    /// The `AVSEEK_SIZE` branch of [`cache_seek`] (shared with
    /// [`AvioRead::avio_size`]).
    fn seek_size(&self, pos: i64) -> i64 {
        let mut pos = {
            let mut inner = self.inner.borrow_mut();
            match inner.as_mut() {
                Some(h) => ffurl_seek2(h, pos, AVSEEK_SIZE),
                None => i64::from(AVERROR_EINVAL),
            }
        };
        if pos <= 0 {
            pos = {
                let mut inner = self.inner.borrow_mut();
                match inner.as_mut() {
                    Some(h) => ffurl_seek2(h, -1, SEEK_END),
                    None => i64::from(AVERROR_EINVAL),
                }
            };
            let back = {
                let mut inner = self.inner.borrow_mut();
                match inner.as_mut() {
                    Some(h) => ffurl_seek2(h, self.inner_pos, SEEK_SET),
                    None => i64::from(AVERROR_EINVAL),
                }
            };
            if back < 0 {
                // av_log(h, AV_LOG_ERROR,
                //        "Inner protocol failed to seekback end : %"PRId64"\n", pos);
            }
        }
        if pos > 0 {
            self.is_true_eof.set(1);
        }
        self.end.set(self.end.get().max(pos));
        pos
    }
}

/// `cmp()`: `FFDIFFSIGN(key->logical_pos, node->logical_pos)`.
///
/// The C key is a bare `int64_t *`; the Rust tree is homogeneous, so the key
/// is a [`CacheEntry`] with only `logical_pos` set (the comparator never
/// reads the other fields).
fn cache_cmp(a: &CacheEntry, b: &CacheEntry) -> i32 {
    (a.logical_pos > b.logical_pos) as i32 - (a.logical_pos < b.logical_pos) as i32
}

/// `cache_open()`: the protocol open callback.
///
/// Accepts `cache:<nested>` (the prefix is stripped with `av_strstart`; on a
/// mismatch the full string is used as the nested URL, exactly like C),
/// creates the append-only tempfile cache and opens the nested URL.
/// Returns 0 or a negative `AVERROR`.
pub fn cache_open(
    c: &mut CacheContext,
    arg: &str,
    flags: i32,
    whitelist: Option<&str>,
    blacklist: Option<&str>,
    registry: &UrlProtocolRegistry,
) -> i32 {
    // av_strstart(arg, "cache:", &arg);
    let arg = match av_strstart(arg, "cache:") {
        Some(n) => &arg[n..],
        None => arg,
    };

    // c->fd = avpriv_tempfile("ffcache", &buffername, 0, h);
    let (fd, buffername) = match avpriv_tempfile("ffcache", 0) {
        Ok(t) => t,
        Err(e) => {
            // av_log(h, AV_LOG_ERROR, "Failed to create tempfile\n");
            return e;
        }
    };
    c.fd = Some(fd);

    // ret = unlink(buffername);
    // if (ret >= 0) av_freep(&buffername); else c->filename = buffername;
    if std::fs::remove_file(&buffername).is_err() {
        c.filename = Some(buffername);
    }

    // return ffurl_open_whitelist(&c->inner, arg, flags, &h->interrupt_callback,
    //                             options, h->protocol_whitelist,
    //                             h->protocol_blacklist, h);
    match ffurl_open_whitelist(arg, flags, whitelist, blacklist, registry) {
        Ok(inner) => {
            *c.inner.borrow_mut() = Some(inner);
            0
        }
        Err(e) => e,
    }
}

/// `add_entry()`: append `buf[..size]` to the cache file and record (or
/// extend) the tree entry mapping `c->logical_pos` to the new physical range.
///
/// The C `av_malloc`/`av_tree_node_alloc` failure path (`AVERROR(ENOMEM)`) is
/// unreachable in Rust (allocation aborts). The C `av_tree_insert()`
/// duplicate check compares element pointers; here values are compared (see
/// the module docs).
fn add_entry(c: &mut CacheContext, buf: &[u8], size: i32) -> i32 {
    // FIXME avoid lseek
    // pos = lseek(c->fd, 0, SEEK_END);
    let (pos, ret): (i64, i32) = {
        let Some(fd) = c.fd.as_mut() else {
            return AVERROR_EBADF;
        };
        let pos = match fd.seek(SeekFrom::End(0)) {
            Ok(p) => p as i64,
            Err(e) => {
                let ret = averror(from_io_error(&e));
                // av_log(h, AV_LOG_ERROR, "seek in cache failed\n");
                return ret;
            }
        };
        c.cache_pos = pos;

        // ret = write(c->fd, buf, size);
        let ret = match fd.write(&buf[..size as usize]) {
            Ok(n) => n as i32,
            Err(e) => {
                let ret = averror(from_io_error(&e));
                // av_log(h, AV_LOG_ERROR, "write in cache failed\n");
                return ret;
            }
        };
        c.cache_pos += i64::from(ret);
        (pos, ret)
    };

    // entry = av_tree_find(c->root, &c->logical_pos, cmp, (void**)next);
    // if (!entry) entry = next[0];
    let entry = {
        let key = CacheEntry {
            logical_pos: c.logical_pos,
            physical_pos: 0,
            size: 0,
        };
        let found = c.tree.find(c.root, &key, &mut cache_cmp);
        found.elem.or(found.prev).copied()
    };

    // if (!entry || entry->logical_pos + entry->size != c->logical_pos ||
    //     entry->physical_pos + entry->size != pos)
    let extends = entry.is_some_and(|e| {
        e.logical_pos.wrapping_add(i64::from(e.size)) == c.logical_pos
            && e.physical_pos.wrapping_add(i64::from(e.size)) == pos
    });

    if !extends {
        // entry = av_malloc(sizeof(*entry));
        // node = av_tree_node_alloc();
        let new_entry = CacheEntry {
            logical_pos: c.logical_pos,
            physical_pos: pos,
            size: ret,
        };
        let mut node = c.tree.node_alloc();
        // entry_ret = av_tree_insert(&c->root, entry, cmp, &node);
        let entry_ret = c.tree.insert(&mut c.root, new_entry, &mut cache_cmp, &mut node);
        // if (entry_ret && entry_ret != entry) { ret = -1; ... }
        if let Some(existing) = entry_ret {
            if existing != new_entry {
                let ret = -1;
                // av_log(h, AV_LOG_ERROR, "av_tree_insert failed\n");
                // fail: av_free(entry); av_free(node);
                c.tree.node_free(node);
                return ret;
            }
        }
    } else {
        // entry->size += ret;
        //
        // The Rust arena has no mutable element access, so the update is a
        // remove + re-insert of the updated entry. The key set is unchanged
        // (only the AVL shape may differ), so every lookup behaves as in C.
        let mut e = entry.expect("extends implies Some");
        let mut null = AV_TREE_NULL;
        // C av_tree_insert(&root, entry, cmp, NULL) removes the element and
        // returns the removed node through `next`; the return value itself is
        // "key or NULL" (no assumptions) and is ignored.
        let _ = c.tree.insert(&mut c.root, e, &mut cache_cmp, &mut null);
        c.tree.node_free(null);
        e.size = e.size.wrapping_add(ret);
        let mut n = c.tree.node_alloc();
        let r = c.tree.insert(&mut c.root, e, &mut cache_cmp, &mut n);
        debug_assert!(r.is_none() || r.as_ref() == Some(&e));
        debug_assert_eq!(n, AV_TREE_NULL);
    }

    0
}

/// `cache_read()`: the protocol read callback.
///
/// Serves the request from the cache file on a hit (advancing `cache_hit`),
/// otherwise reads the inner stream, appends the bytes to the cache
/// (`cache_miss`) and returns them. The C `add_entry()` return value is
/// ignored (see module docs).
pub fn cache_read(c: &mut CacheContext, buf: &mut [u8]) -> i32 {
    let size = buf.len();
    let entry = {
        let key = CacheEntry {
            logical_pos: c.logical_pos,
            physical_pos: 0,
            size: 0,
        };
        let found = c.tree.find(c.root, &key, &mut cache_cmp);
        found.elem.or(found.prev).copied()
    };

    if let Some(e) = entry {
        let in_block_pos = c.logical_pos - e.logical_pos;
        assert!(e.logical_pos <= c.logical_pos); // av_assert0
        if in_block_pos < i64::from(e.size) {
            let physical_target = e.physical_pos + in_block_pos;

            let mut r: i64;
            if c.cache_pos != physical_target {
                // r = lseek(c->fd, physical_target, SEEK_SET);
                r = match c.fd.as_mut() {
                    Some(fd) => fd
                        .seek(SeekFrom::Start(physical_target as u64))
                        .map_or(-1, |p| p as i64),
                    None => -1,
                };
            } else {
                r = c.cache_pos;
            }

            if r >= 0 {
                c.cache_pos = r;
                // r = read(c->fd, buf, FFMIN(size, entry->size - in_block_pos));
                let n = (size as i64).min(i64::from(e.size) - in_block_pos);
                r = match c.fd.as_mut() {
                    Some(fd) => fd
                        .read(&mut buf[..n as usize])
                        .map_or(-1, |n| i64::from(n as i32)),
                    None => -1,
                };
            }

            if r > 0 {
                c.cache_pos += r;
                c.logical_pos += r;
                c.cache_hit += 1;
                return r as i32;
            }
        }
    }

    // Cache miss or some kind of fault with the cache

    if c.logical_pos != c.inner_pos {
        // r = ffurl_seek(c->inner, c->logical_pos, SEEK_SET);
        let r = {
            let mut inner = c.inner.borrow_mut();
            match inner.as_mut() {
                Some(h) => ffurl_seek2(h, c.logical_pos, SEEK_SET),
                None => i64::from(AVERROR_EINVAL),
            }
        };
        if r < 0 {
            // av_log(h, AV_LOG_ERROR, "Failed to perform internal seek\n");
            return r as i32;
        }
        c.inner_pos = r;
    }

    // r = ffurl_read(c->inner, buf, size);
    let r = {
        let mut inner = c.inner.borrow_mut();
        match inner.as_mut() {
            Some(h) => i64::from(ffurl_read2(h, buf)),
            None => i64::from(AVERROR_EINVAL),
        }
    };
    if r == i64::from(AVERROR_EOF) && size > 0 {
        c.is_true_eof.set(1);
        assert!(c.end.get() >= c.logical_pos); // av_assert0
    }
    if r <= 0 {
        return r as i32;
    }
    c.inner_pos += r;

    c.cache_miss += 1;

    // add_entry(h, buf, r);  (return value ignored, like C)
    let _ = add_entry(c, buf, r as i32);
    c.logical_pos += r;
    c.end.set(c.end.get().max(c.logical_pos));

    r as i32
}

/// `cache_seek()`: the protocol seek callback.
///
/// The C `goto resolve_eof` is modelled with the `'resolve_eof` labeled
/// loop: the goto is only reachable with `whence == SEEK_END &&
/// is_true_eof != 0` (the `av_assert0` below), so re-testing the branch
/// conditions on the next iteration is equivalent to the C fall-through.
pub fn cache_seek(c: &mut CacheContext, pos: i64, whence: i32) -> i64 {
    let mut pos = pos;
    let mut whence = whence;

    if whence == AVSEEK_SIZE {
        return c.seek_size(pos);
    }

    'resolve_eof: loop {
        if whence == SEEK_CUR {
            whence = SEEK_SET;
            pos = pos.wrapping_add(c.logical_pos);
        } else if whence == SEEK_END && c.is_true_eof.get() != 0 {
            // resolve_eof:
            whence = SEEK_SET;
            pos = pos.wrapping_add(c.end.get());
        }

        if whence == SEEK_SET && pos >= 0 && pos < c.end.get() {
            // Seems within filesize, assume it will not fail.
            c.logical_pos = pos;
            return pos;
        }

        // cache miss
        // ret = ffurl_seek(c->inner, pos, whence);
        let ret = {
            let mut inner = c.inner.borrow_mut();
            match inner.as_mut() {
                Some(h) => ffurl_seek2(h, pos, whence),
                None => i64::from(AVERROR_EINVAL),
            }
        };
        if (whence == SEEK_SET && pos >= c.logical_pos
            || whence == SEEK_END && pos <= 0)
            && ret < 0
        {
            if (whence == SEEK_SET && i64::from(c.read_ahead_limit) >= pos - c.logical_pos)
                || c.read_ahead_limit < 0
            {
                let mut tmp = [0u8; 32768];
                // C reuses the outer `ret` here; the loop always assigns it
                // before reading, so an uninitialized binding is exact.
                let mut ret: i64;
                while c.logical_pos < pos || whence == SEEK_END {
                    let mut size: i64 = 32768;
                    if whence == SEEK_SET {
                        size = 32768.min(pos - c.logical_pos);
                    }
                    // ret = cache_read(h, tmp, size);
                    ret = i64::from(cache_read(c, &mut tmp[..size as usize]));
                    if ret == i64::from(AVERROR_EOF) && whence == SEEK_END {
                        assert!(c.is_true_eof.get() != 0); // av_assert0
                        continue 'resolve_eof; // goto resolve_eof
                    }
                    if ret < 0 {
                        return ret;
                    }
                }
                return c.logical_pos;
            }
        }

        if ret >= 0 {
            c.logical_pos = ret;
            c.end.set(c.end.get().max(ret));
        }

        return ret;
    }
}

/// `enu_free()`: the C callback `av_free()`s each element. The Rust
/// [`AVTree`] arena owns its elements, so this is a no-op (they are dropped
/// by [`AVTree::destroy`]).
fn enu_free(_opaque: &mut (), _elem: &CacheEntry) {}

/// `cache_close()`: the protocol close callback.
///
/// Closes the cache file, deletes the tempfile name when it was kept, closes
/// the nested stream and frees the tree. Always returns 0 (C logs the
/// hit/miss statistics at INFO level, not emitted here).
pub fn cache_close(c: &mut CacheContext) -> i32 {
    // av_log(h, AV_LOG_INFO,
    //        "Statistics, cache hits:%"PRId64" cache misses:%"PRId64"\n",
    //        c->cache_hit, c->cache_miss);

    // close(c->fd);
    c.fd = None;

    // if (c->filename) {
    //     ret = unlink(c->filename);
    //     if (ret < 0) av_log(h, AV_LOG_ERROR, "Could not delete %s.\n", c->filename);
    //     av_freep(&c->filename);
    // }
    if let Some(name) = c.filename.take() {
        if std::fs::remove_file(&name).is_err() {
            // av_log(h, AV_LOG_ERROR, "Could not delete %s.\n", name.display());
        }
    }

    // ffurl_closep(&c->inner);
    {
        let mut inner = c.inner.borrow_mut();
        let _ = ffurl_closep(&mut inner);
    }

    // av_tree_enumerate(c->root, NULL, NULL, enu_free);
    c.tree.enumerate(c.root, &mut (), None, &mut enu_free);
    // av_tree_destroy(c->root);
    c.tree.destroy(c.root);
    c.root = AV_TREE_NULL;
    c.tree = AVTree::new();

    0
}

// ---------------------------------------------------------------------------
// AVOption layer (options[] / cache_context_class)
// ---------------------------------------------------------------------------

// Offset of the option field in the `OptObject` storage used by
// [`cache_option_class`]. The C `OFFSET(x)` macro is a real struct offset;
// the Rust `OptObject` keeps the value in a byte buffer at this synthetic,
// self-consistent offset (the same approach as `crypto`). It starts at 8, not
// 0: the Rust `av_opt_get()` rejects options whose offset is 0 (it treats
// them as named constants), so the first field must not sit at offset 0.
const OFFSET_READ_AHEAD_LIMIT: usize = 8;

/// `options[]` + `cache_context_class`: the protocol private options.
///
/// `read_ahead_limit` is `AV_OPT_TYPE_INT`, default 65536, range
/// `[-1, INT_MAX]`, `AV_OPT_FLAG_DECODING_PARAM`.
#[must_use]
pub fn cache_option_class() -> AVClass {
    AVClass::with_options(
        "cache",
        vec![AVOption::new(
            "read_ahead_limit",
            "Amount in bytes that may be read ahead when seeking isn't supported, -1 for unlimited",
            OFFSET_READ_AHEAD_LIMIT,
            AVOptionType::INT,
            OptDefaultValue::Int(65536),
        )
        .range(-1.0, i32::MAX as f64)
        .flags_bits(AV_OPT_FLAG_DECODING_PARAM)],
    )
}

/// `av_opt_set_dict(priv_data, &options)` from `url_alloc_for_protocol()`:
/// apply the cache-class options from `options` to `c`.
///
/// `av_opt_set_defaults()` runs first (exactly like
/// `url_alloc_for_protocol()`), so an absent key leaves the 65536 default.
/// Known keys are consumed; unknown keys are left in `options` — C forwards
/// those to the nested protocol through `ffurl_open_whitelist()`'s options
/// dict, which the Rust URL layer does not model (see module docs).
/// Returns 0, or the `AVERROR` from `av_opt_set_dict` (e.g.
/// `AVERROR(ERANGE)` for an out-of-range value).
pub fn apply_cache_options(c: &mut CacheContext, options: &mut Option<AVDictionary>) -> i32 {
    let mut obj = OptObject::new(std::sync::Arc::new(cache_option_class()));
    av_opt_set_defaults(&mut obj);
    let ret = av_opt_set_dict(&mut obj, options);
    if ret < 0 {
        return ret;
    }
    match av_opt_get_int(&obj, "read_ahead_limit", 0) {
        Ok(v) => {
            c.read_ahead_limit = v as i32;
            0
        }
        Err(e) => e,
    }
}

// ---------------------------------------------------------------------------
// AvioRead adapter (feed demuxers directly)
// ---------------------------------------------------------------------------

impl AvioRead for CacheContext {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = cache_read(self, buf);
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
        let ret = cache_seek(self, offset, whence & !AVSEEK_FORCE);
        if ret < 0 {
            Err(ret as i32)
        } else {
            Ok(ret)
        }
    }

    fn avio_tell(&mut self) -> i64 {
        self.logical_pos
    }

    fn avio_size(&self) -> i64 {
        // C: avio_size() -> ffurl_seek(h, 0, AVSEEK_SIZE) -> cache_seek's
        // AVSEEK_SIZE branch (including the empty-stream EINVAL quirk).
        self.seek_size(0)
    }

    fn avio_eof(&self) -> bool {
        self.is_true_eof.get() != 0
    }
}

// ---------------------------------------------------------------------------
// Unit tests (in-module; the differential oracle against real FFmpeg 9.1
// lives in tests/oracle_raw_cache.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::{
        AVIO_FLAG_READ, AVIO_FLAG_WRITE, AVSEEK_SIZE, AvioRead,
    };
    use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_END, SEEK_SET};
    use rustmpeg_format_core::url::{FILE_PROTOCOL, MEM_PROTOCOL, UrlProtocolRegistry};
    use rustmpeg_util::opt::{AVDictionary, av_dict_set};

    fn registry() -> UrlProtocolRegistry {
        let mut r = UrlProtocolRegistry::new();
        r.register(&FILE_PROTOCOL);
        r.register(&MEM_PROTOCOL);
        r
    }

    fn hex_encode(data: &[u8]) -> String {
        let mut s = String::with_capacity(data.len() * 2);
        for b in data {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    /// The deterministic pattern used by the oracle fixtures.
    fn pattern(n: usize) -> Vec<u8> {
        (0..n as u32).map(|i| ((i * 37 + 11) % 256) as u8).collect()
    }

    /// Open `cache:mem:<data>` for reading.
    fn open_read_mem(data: &[u8]) -> CacheContext {
        let url = format!("cache:mem:{}", hex_encode(data));
        let mut opts: Option<AVDictionary> = None;
        CacheContext::open(&url, AVIO_FLAG_READ, &mut opts, &registry()).expect("open")
    }

    /// Read until `AVERROR_EOF`, collecting the bytes.
    fn read_all(c: &mut CacheContext) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = [0u8; 7]; // odd chunk size exercises partial entries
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
    fn option_class_shape() {
        let class = cache_option_class();
        assert_eq!(class.class_name, "cache");
        assert_eq!(class.option.len(), 1);
        let o = &class.option[0];
        assert_eq!(o.name, "read_ahead_limit");
        assert_eq!(
            o.help,
            "Amount in bytes that may be read ahead when seeking isn't supported, -1 for unlimited"
        );
        assert_eq!(o.type_, AVOptionType::INT);
        assert_eq!(o.default_val, OptDefaultValue::Int(65536));
        assert_eq!(o.min, -1.0);
        assert_eq!(o.max, i32::MAX as f64);
        assert_eq!(o.flags, AV_OPT_FLAG_DECODING_PARAM);
        assert_eq!(o.offset, OFFSET_READ_AHEAD_LIMIT);
    }

    #[test]
    fn apply_options_dict() {
        // Absent key: the AVOption default survives.
        let mut c = CacheContext::new();
        let mut opts: Option<AVDictionary> = None;
        assert_eq!(apply_cache_options(&mut c, &mut opts), 0);
        assert_eq!(c.read_ahead_limit, 65536);

        // Explicit value.
        let mut opts: Option<AVDictionary> = None;
        assert_eq!(av_dict_set(&mut opts, Some("read_ahead_limit"), Some("1234"), 0), 0);
        let mut c = CacheContext::new();
        assert_eq!(apply_cache_options(&mut c, &mut opts), 0);
        assert_eq!(c.read_ahead_limit, 1234);
        assert!(opts.is_none(), "known key consumed");

        // Unknown keys are left in the dict (C forwards them to the nested
        // protocol; not modelled).
        let mut opts: Option<AVDictionary> = None;
        assert_eq!(av_dict_set(&mut opts, Some("nested_option"), Some("x"), 0), 0);
        let mut c = CacheContext::new();
        assert_eq!(apply_cache_options(&mut c, &mut opts), 0);
        assert_eq!(c.read_ahead_limit, 65536);
        let left: Vec<String> = opts
            .unwrap()
            .entries()
            .iter()
            .map(|e| e.key.clone())
            .collect();
        assert_eq!(left, ["nested_option"]);

        // Out of range -> AVERROR(ERANGE) = -34.
        let mut opts: Option<AVDictionary> = None;
        assert_eq!(av_dict_set(&mut opts, Some("read_ahead_limit"), Some("-2"), 0), 0);
        let mut c = CacheContext::new();
        assert_eq!(apply_cache_options(&mut c, &mut opts), -34);
    }

    #[test]
    fn read_sequential_and_twice() {
        for n in [0usize, 1, 1000, 4096, 32768, 32769] {
            let plain = pattern(n);
            let mut c = open_read_mem(&plain);
            assert_eq!(read_all(&mut c), plain, "n={n}");
            // Second pass (rewound): no new misses, every read call is a
            // cache hit.
            assert_eq!(c.seek(0, SEEK_SET), 0);
            let misses = c.cache_miss();
            assert_eq!(read_all(&mut c), plain, "n={n} second pass");
            assert_eq!(c.cache_miss(), misses, "n={n} no new misses");
            if n > 0 {
                assert!(c.cache_hit() > 0, "n={n} second pass served from cache");
            }
        }
    }

    #[test]
    fn cache_counters_count_calls() {
        // cache_hit/cache_miss count read *calls*, not bytes.
        let plain = pattern(1000);
        let mut c = open_read_mem(&plain);
        let mut buf = vec![0u8; 1000];
        assert_eq!(c.read(&mut buf), 1000);
        assert_eq!(c.cache_miss(), 1);
        assert_eq!(c.cache_hit(), 0);
        assert_eq!(c.seek(0, SEEK_SET), 0);
        assert_eq!(c.read(&mut buf), 1000);
        assert_eq!(c.cache_miss(), 1);
        assert_eq!(c.cache_hit(), 1);

        let mut c = open_read_mem(&plain);
        let mut b = [0u8; 1];
        for _ in 0..1000 {
            assert_eq!(c.read(&mut b), 1);
        }
        assert_eq!(c.cache_miss(), 1000);
        assert_eq!(c.cache_hit(), 0);
        assert_eq!(c.seek(0, SEEK_SET), 0);
        for _ in 0..1000 {
            assert_eq!(c.read(&mut b), 1);
        }
        assert_eq!(c.cache_hit(), 1000);
        assert_eq!(c.cache_miss(), 1000);
    }

    #[test]
    fn seek_set_cur_end_size() {
        let plain = pattern(1000);
        let mut c = open_read_mem(&plain);
        let mut buf = [0u8; 10];

        assert_eq!(c.seek(0, AVSEEK_SIZE), 1000);
        assert!(c.is_true_eof());
        assert_eq!(c.end(), 1000);

        assert_eq!(c.seek(100, SEEK_SET), 100);
        assert_eq!(c.read(&mut buf), 10);
        assert_eq!(&buf, &plain[100..110]);
        assert_eq!(c.logical_pos(), 110);

        assert_eq!(c.seek(-5, SEEK_CUR), 105);
        // A cache hit is bounded by the end of the cached entry: only the
        // 5 bytes 105..110 are served from the cache, the next read goes to
        // the inner stream (and extends the entry).
        assert_eq!(c.read(&mut buf), 5);
        assert_eq!(&buf[..5], &plain[105..110]);
        assert_eq!(c.read(&mut buf), 10);
        assert_eq!(&buf[..10], &plain[110..120]);

        // SEEK_END before any EOF probe goes to the inner protocol.
        let mut c = open_read_mem(&plain);
        assert_eq!(c.seek(-10, SEEK_END), 990);
        assert_eq!(c.read(&mut buf), 10);
        assert_eq!(&buf, &plain[990..1000]);

        // SEEK_END after the AVSEEK_SIZE probe is resolved through c->end.
        let mut c = open_read_mem(&plain);
        assert_eq!(c.seek(0, AVSEEK_SIZE), 1000);
        assert_eq!(c.seek(-10, SEEK_END), 990);
        assert_eq!(c.read(&mut buf), 10);
        assert_eq!(&buf, &plain[990..1000]);
    }

    #[test]
    fn empty_stream_avseek_size_is_einval() {
        // Upstream quirk: the inner size probe returns 0, the SEEK_END
        // fallback seeks to -1 (EINVAL) and the negative result is returned.
        let mut c = open_read_mem(&[]);
        assert_eq!(c.seek(0, AVSEEK_SIZE), i64::from(AVERROR_EINVAL));
        assert!(!c.is_true_eof());
        assert_eq!(c.end(), 0);
        let mut buf = [0u8; 4];
        assert_eq!(c.read(&mut buf), AVERROR_EOF);
        assert!(c.is_true_eof());
    }

    #[test]
    fn entry_layout() {
        // Contiguous read: a single entry covering the whole stream.
        let plain = pattern(1000);
        let mut c = open_read_mem(&plain);
        assert_eq!(read_all(&mut c), plain);
        assert_eq!(
            c.entries(),
            [CacheEntry {
                logical_pos: 0,
                physical_pos: 0,
                size: 1000
            }]
        );

        // Read [0,500), seek to 600, read [600,700): two entries with a
        // physical gap (the cache file is append-only).
        let mut c = open_read_mem(&plain);
        let mut buf = [0u8; 500];
        assert_eq!(c.read(&mut buf), 500);
        assert_eq!(&buf, &plain[..500]);
        assert_eq!(c.seek(600, SEEK_SET), 600);
        let mut buf2 = [0u8; 100];
        assert_eq!(c.read(&mut buf2), 100);
        assert_eq!(&buf2, &plain[600..700]);
        assert_eq!(
            c.entries(),
            [
                CacheEntry {
                    logical_pos: 0,
                    physical_pos: 0,
                    size: 500
                },
                CacheEntry {
                    logical_pos: 600,
                    physical_pos: 500,
                    size: 100
                },
            ]
        );
        // Re-reading the first half is served from the cache (no new entry).
        assert_eq!(c.seek(0, SEEK_SET), 0);
        let mut buf3 = [0u8; 500];
        assert_eq!(c.read(&mut buf3), 500);
        assert_eq!(&buf3, &plain[..500]);
        assert_eq!(c.entries().len(), 2);
    }

    #[test]
    fn avio_read_adapter() {
        let plain = pattern(100);
        let mut c = open_read_mem(&plain);
        assert_eq!(AvioRead::avio_tell(&mut c), 0);
        assert!(!AvioRead::avio_eof(&c));
        let mut buf = [0u8; 10];
        assert_eq!(AvioRead::avio_read(&mut c, &mut buf), Ok(10));
        assert_eq!(&buf, &plain[..10]);
        assert_eq!(AvioRead::avio_tell(&mut c), 10);
        assert_eq!(AvioRead::avio_seek(&mut c, 50, SEEK_SET), Ok(50));
        assert_eq!(AvioRead::avio_read(&mut c, &mut buf), Ok(10));
        assert_eq!(&buf, &plain[50..60]);
        let mut line = [0u8; 8];
        assert_eq!(AvioRead::avio_read_line(&mut c, &mut line), Ok(8));
        // avio_size() runs the AVSEEK_SIZE branch, which sets is_true_eof
        // (the C cache_seek AVSEEK_SIZE path), like C.
        assert!(!AvioRead::avio_eof(&c));
        assert_eq!(AvioRead::avio_size(&c), 100);
        assert!(AvioRead::avio_eof(&c));
        let mut all = Vec::new();
        let mut b = [0u8; 3];
        loop {
            match AvioRead::avio_read(&mut c, &mut b) {
                Ok(0) => break,
                Ok(n) => all.extend_from_slice(&b[..n]),
                Err(e) => panic!("avio_read error {e}"),
            }
        }
        assert_eq!(all, plain[68..]);
        assert!(AvioRead::avio_eof(&c));
    }

    #[test]
    fn open_errors() {
        let reg = registry();
        // Missing nested file propagates ENOENT.
        let mut opts: Option<AVDictionary> = None;
        let ret = CacheContext::open(
            "cache:file:C:\\nonexistent_rustmpeg_cache.bin",
            AVIO_FLAG_READ,
            &mut opts,
            &reg,
        );
        assert!(ret.is_err(), "missing file must fail");
        // Write mode is accepted (the cache protocol is read/write agnostic).
        let mut opts: Option<AVDictionary> = None;
        let mut c = CacheContext::open(
            "cache:mem:",
            AVIO_FLAG_WRITE,
            &mut opts,
            &reg,
        )
        .expect("write open");
        assert_eq!(c.close(), 0);
        // close() is idempotent in Rust (C would double-close the fd).
        assert_eq!(c.close(), 0);
    }

    #[test]
    fn debug_impl_omits_internals() {
        let c = CacheContext::new();
        let s = format!("{c:?}");
        assert!(s.contains("CacheContext"));
        assert!(s.contains("read_ahead_limit"));
        assert!(s.contains("logical_pos"));
        assert!(s.contains(".."), "finish_non_exhaustive marker");
    }
}
