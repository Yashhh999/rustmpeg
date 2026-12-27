//! `libavformat/concat.c` — the `concat` and `concatf` URL protocols
//! (FFmpeg release/9.1).
//!
//! The `concat` protocol exposes the concatenation of several URLs as one
//! seekable byte stream: `concat:URL1|URL2|...` (the separator is `|`,
//! `AV_CAT_SEPARATOR`). `concatf` reads the list of URLs from a separate
//! list file (one URL per line, parsed with `av_get_token` escaping) and
//! concatenates those. Both protocols share the same private state
//! (`struct concat_data`) and the same read/seek/close callbacks; only the
//! open path differs.
//!
//! Ported literally:
//! - `struct concat_nodes` -> [`ConcatNode`], `struct concat_data` ->
//!   [`ConcatContext`] (the C `URLContext.priv_data`);
//! - `concat_close` -> [`concat_close`];
//! - `concat_open` -> [`concat_open`] / [`ConcatContext::open_with_whitelist`];
//! - `concat_read` -> [`concat_read`];
//! - `concat_seek` -> [`concat_seek`];
//! - `concatf_open` -> [`concatf_open`] / [`ConcatContext::openf_with_whitelist`];
//! - `ff_concat_protocol` / `ff_concatf_protocol` -> the name /
//!   `default_whitelist` constants ([`CONCAT_PROTOCOL_NAME`],
//!   [`CONCAT_DEFAULT_WHITELIST`], [`CONCATF_PROTOCOL_NAME`],
//!   [`CONCATF_DEFAULT_WHITELIST`]).
//!
//! # Rust model
//!
//! * `rustmpeg-format-core`'s `URLPrivData` is a closed enum without a
//!   concat variant, so — like `rustmpeg-format-core::data_uri` and
//!   `rustmpeg-formats-subs::subfile` — the protocols cannot be plugged
//!   into `url::UrlProtocolRegistry` and are not exposed as `URLProtocol`
//!   table entries. The state lives in [`ConcatContext`], whose nodes are
//!   real `URLContext`s opened through `ffurl_open_whitelist()`; it
//!   implements [`AvioRead`] so it can be fed directly to every demuxer.
//! * Consequently nested `concat:`/`concatf:` URLs (a node that is itself a
//!   concat URL) fail with `AVERROR_PROTOCOL_NOT_FOUND`: the registry has
//!   no concat protocol to resolve them.
//! * The parent `URLContext`'s `interrupt_callback` and `avfc` are not
//!   propagated to the node contexts (format-core's `ffurl_open_whitelist`
//!   has no such parameters); the nodes get the default no-op callback.
//! * `av_realloc_array` / `av_reallocp` / `av_fast_realloc` / `av_free` are
//!   modelled by `Vec` (the C OOM paths are unreachable); the C
//!   `av_realloc(nodes, length * sizeof(*nodes))` shrink is
//!   `Vec::shrink_to_fit`.
//! * `avio_read_to_bprint` is `AVIOContext::avio_read_to_bprint`
//!   (format-core), reading the list file in 1024-byte chunks.
//! * `av_get_token` is `rustmpeg_util::avstring::av_get_token` (the
//!   backslash / single-quote escaping is preserved). The list content is
//!   treated as a C string (truncated at the first NUL) and converted with
//!   `String::from_utf8_lossy`: non-UTF-8 list bytes are lossy (the C
//!   parser is byte-oriented).
//! * `strcspn` / `strspn` are local byte-slice helpers (the separator set
//!   is always the single `|` byte, or `" \n\t\r"` for the concatf line
//!   skip).
//! * POSIX errno values use the asm-generic table (the workspace
//!   convention); `ENAMETOOLONG` is 36 here while the Windows C build uses
//!   a different value, but that path is unreachable with Rust `Vec`s.
//! * C signed overflow in `concat_seek`'s position accumulation is UB; the
//!   port uses `wrapping_add` (the oracle platform's two's-complement wrap).
//! * Seeking/reading a closed (empty) context is use-after-free in C; the
//!   port returns `AVERROR(EINVAL)` (seek) / `AVERROR(EIO)` (read) instead.
//! * `av_log()` diagnostics (`"URL %s lacks prefix"`) are not emitted: the
//!   port has no log context.
//! * The C `concat_read`'s uninitialized `result` on a zero-length read is
//!   UB; the port models it as 0.
//!
//! # Traps kept from C
//!
//! * `concat_read`'s early error return (`return total ? total : result`)
//!   does **not** save `data->current`; only the normal loop exit does.
//! * The EOF advance `ffurl_seek(nodes[++i].uc, ...)` pre-increments `i`
//!   even when the seek fails, and the `break` path **does** save the
//!   incremented `current`.
//! * `concat_seek` switches on the *raw* `whence`: any `AVSEEK_FORCE` bit
//!   set reaches the `default:` arm (`AVERROR(EINVAL)`); the AVIO layer
//!   normally masks it before calling the protocol.
//! * `concat_seek`'s `AVSEEK_SIZE` test is `whence & AVSEEK_SIZE` (any bit
//!   overlap), evaluated before the switch.
//! * The `SEEK_CUR` probe seek (`ffurl_seek(nodes[i].uc, 0, SEEK_CUR)`)
//!   result is **not** checked; a negative value is added to `pos`.
//! * The `SEEK_SET` walk never selects the last node by its condition
//!   (`i != length - 1`); the last node is selected by exhaustion and `pos`
//!   may exceed its size (the underlying seek then decides).
//! * `concatf_open` overwrites `err` with `AVERROR_INVALIDDATA` whenever
//!   zero nodes were assembled — even when the *first* node's open failed
//!   with a different error.
//! * `concatf_open` opens the *list* with hardcoded `AVIO_FLAG_READ` (the
//!   nodes get the parent `flags`).
//! * `concatf_open`'s `if (*cursor) cursor++` skips only **one** terminator
//!   character; a CRLF pair is completed by the next iteration's
//!   whitespace skip.
//! * `concat_open`'s separator counting: a leading `|` produces an empty
//!   first node (which is really opened), empty tokens *between*
//!   separators are skipped (`strspn`), trailing separators are skipped.
//! * `concat_close` bitwise-ORs all `ffurl_closep` results and returns
//!   `-1` if any is negative (not the error code itself); it does not
//!   reset `length` / `current` / `total_size`.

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
    clippy::needless_range_loop
)]

use rustmpeg_format_core::avio::{
    AVIO_FLAG_READ, AVIO_FLAG_WRITE, AVSEEK_FORCE, AVSEEK_SIZE, AvioRead,
};
use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_END, SEEK_SET};
use rustmpeg_format_core::url::{
    URLContext, UrlProtocolRegistry, avio_closep, ffio_open_whitelist, ffurl_close,
    ffurl_open_whitelist, ffurl_read2, ffurl_seek2, ffurl_size,
};
use rustmpeg_util::avstring::{av_get_token, av_match_list, av_strstart};
use rustmpeg_util::bprint::{AVBPrint, AV_BPRINT_SIZE_UNLIMITED};
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA, averror};

/// `AV_CAT_SEPARATOR`.
const AV_CAT_SEPARATOR: &[u8] = b"|";

/// `ff_concat_protocol.name`.
pub const CONCAT_PROTOCOL_NAME: &str = "concat";
/// `ff_concat_protocol.default_whitelist`.
pub const CONCAT_DEFAULT_WHITELIST: &str = "concat,file,subfile";
/// `ff_concatf_protocol.name`.
pub const CONCATF_PROTOCOL_NAME: &str = "concatf";
/// `ff_concatf_protocol.default_whitelist`.
pub const CONCATF_DEFAULT_WHITELIST: &str = "concatf,concat,file,subfile";

// POSIX errno values (asm-generic table, the workspace convention;
// rustmpeg-format-core's `errno` module is private). `ENOMEM` (12) is not
// needed: the C allocation-failure paths are unreachable with `Vec`.
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOENT)`.
const AVERROR_ENOENT: i32 = averror(2);
/// `AVERROR(EIO)`.
const AVERROR_EIO: i32 = averror(5);
/// `AVERROR(ENAMETOOLONG)`.
const AVERROR_ENAMETOOLONG: i32 = averror(36);
/// `AVERROR(ENOSYS)`.
const AVERROR_ENOSYS: i32 = averror(38);

/// C `strcspn(s, accept)`: length of the initial segment of `s` consisting
/// of bytes *not* in `accept`.
fn c_strcspn(s: &[u8], accept: &[u8]) -> usize {
    s.iter().position(|b| accept.contains(b)).unwrap_or(s.len())
}

/// C `strspn(s, accept)`: length of the initial segment of `s` consisting
/// of bytes in `accept`.
fn c_strspn(s: &[u8], accept: &[u8]) -> usize {
    s.iter().take_while(|b| accept.contains(b)).count()
}

/// `struct concat_nodes`: one element of the concat node array.
#[derive(Debug)]
pub struct ConcatNode {
    /// `uc`: the node's `URLContext`.
    uc: URLContext,
    /// `size`: the node's file size (`ffurl_size`).
    size: i64,
}

impl ConcatNode {
    /// `uc`: the node's `URLContext`.
    #[must_use]
    pub fn uc(&self) -> &URLContext {
        &self.uc
    }

    /// `size`: the node's file size.
    #[must_use]
    pub fn size(&self) -> i64 {
        self.size
    }
}

/// `struct concat_data`: the private state of the `concat` / `concatf`
/// protocols (the C `URLContext.priv_data`).
#[derive(Debug)]
pub struct ConcatContext {
    /// `nodes` + `length`: the assembled nodes. The `Vec` length is the C
    /// `data->length` (C keeps them separate only because the array is
    /// reallocated during open).
    nodes: Vec<ConcatNode>,
    /// `current`: index of the currently read node.
    current: usize,
    /// `total_size`: sum of the node sizes.
    total_size: i64,
    /// `URLContext.flags` of the concat context itself.
    flags: i32,
    /// AVIO-layer `eof_reached` flag for the [`AvioRead`] adapter (the C
    /// protocol itself is stateless; `AVIOContext` tracks this flag).
    eof_reached: bool,
}

impl ConcatContext {
    /// `concat_open()` with no whitelist/blacklist (the protocol's
    /// `default_whitelist` is installed, like `ffurl_connect`).
    ///
    /// # Errors
    ///
    /// Returns the negative `AVERROR` code produced by the flag check
    /// (`EIO`), the whitelist/blacklist check (`EINVAL`), the prefix check
    /// (`EINVAL`), the empty-URL check (`ENOENT`), a node open, a node size
    /// query (`ENOSYS`) or the total-size overflow check
    /// (`AVERROR_INVALIDDATA`).
    pub fn open(
        uri: &str,
        flags: i32,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        Self::open_with_whitelist(uri, flags, None, None, registry)
    }

    /// `concat_open()` with explicit parent protocol whitelist/blacklist.
    ///
    /// `whitelist` / `blacklist` are the enclosing `URLContext`'s
    /// `protocol_whitelist` / `protocol_blacklist` (C passes
    /// `h->protocol_whitelist` / `h->protocol_blacklist` to every node
    /// `ffurl_open_whitelist()`); when `whitelist` is `None` the protocol's
    /// `default_whitelist` (`"concat,file,subfile"`) is used, exactly like
    /// `ffurl_connect()` installs it before calling `url_open`.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`concat_open`].
    pub fn open_with_whitelist(
        uri: &str,
        flags: i32,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        concat_open(uri, flags, whitelist, blacklist, registry)
    }

    /// `concatf_open()` with no whitelist/blacklist (the protocol's
    /// `default_whitelist` is installed, like `ffurl_connect`).
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`concatf_open`].
    pub fn openf(
        uri: &str,
        flags: i32,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        Self::openf_with_whitelist(uri, flags, None, None, registry)
    }

    /// `concatf_open()` with explicit parent protocol whitelist/blacklist.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`concatf_open`].
    pub fn openf_with_whitelist(
        uri: &str,
        flags: i32,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        concatf_open(uri, flags, whitelist, blacklist, registry)
    }

    /// `concat_read()`: read at most `buf.len()` bytes, crossing node
    /// boundaries transparently.
    ///
    /// Returns the number of bytes read (a short read means EOF or an
    /// error was hit), `AVERROR_EOF` when nothing could be read at the end
    /// of the last node, or the node's error code.
    pub fn read(&mut self, buf: &mut [u8]) -> i32 {
        concat_read(self, buf)
    }

    /// `concat_seek()`: seek inside the concatenated stream.
    ///
    /// Returns the new absolute position, or a negative `AVERROR` code.
    pub fn seek(&mut self, pos: i64, whence: i32) -> i64 {
        concat_seek(self, pos, whence)
    }

    /// `concat_close()`: close every node connection.
    ///
    /// Returns 0 on success, `-1` if any node close failed (the C code
    /// ORs all the `ffurl_closep` results and tests the sign).
    pub fn close(&mut self) -> i32 {
        concat_close(self)
    }

    /// `data->length`: the number of assembled nodes.
    #[must_use]
    pub fn length(&self) -> usize {
        self.nodes.len()
    }

    /// `data->current`: the index of the currently read node.
    #[must_use]
    pub fn current(&self) -> usize {
        self.current
    }

    /// `data->total_size`: the sum of the node sizes.
    #[must_use]
    pub fn total_size(&self) -> i64 {
        self.total_size
    }

    /// `URLContext.flags` of the concat context.
    #[must_use]
    pub fn flags(&self) -> i32 {
        self.flags
    }

    /// The assembled nodes (`data->nodes[0 .. data->length]`).
    #[must_use]
    pub fn nodes(&self) -> &[ConcatNode] {
        &self.nodes
    }
}

/// `concat_open()`: the `concat:` protocol open callback.
///
/// The C `URLContext *h` / `priv_data` are modelled by the returned
/// [`ConcatContext`]; the enclosing context's whitelist / blacklist are
/// explicit arguments (see [`ConcatContext::open_with_whitelist`]).
///
/// # Errors
///
/// * `AVERROR(EIO)` when `flags` has `AVIO_FLAG_WRITE` (concat has no
///   `url_write`);
/// * `AVERROR(EINVAL)` when the whitelist excludes / the blacklist includes
///   `"concat"`, or the URL lacks the `"concat:"` prefix;
/// * `AVERROR(ENOENT)` for an empty URL (`"concat:"`);
/// * the node `ffurl_open_whitelist()` error (e.g.
///   `AVERROR_PROTOCOL_NOT_FOUND`, `ENOENT`, `EINVAL`);
/// * `AVERROR(ENOSYS)` when a node's `ffurl_size()` fails;
/// * `AVERROR_INVALIDDATA` when the total size would overflow `i64`.
pub fn concat_open(
    uri: &str,
    flags: i32,
    whitelist: Option<&str>,
    blacklist: Option<&str>,
    registry: &UrlProtocolRegistry,
) -> Result<ConcatContext, i32> {
    // url_alloc_for_protocol(): concat has url_read but no url_write.
    if flags & AVIO_FLAG_WRITE != 0 {
        return Err(AVERROR_EIO);
    }
    // ffurl_connect(): check the caller's whitelist/blacklist against the
    // protocol name BEFORE installing the default whitelist.
    if let Some(wl) = whitelist
        && !av_match_list(CONCAT_PROTOCOL_NAME, wl, b',')
    {
        return Err(AVERROR_EINVAL);
    }
    if let Some(bl) = blacklist
        && av_match_list(CONCAT_PROTOCOL_NAME, bl, b',')
    {
        return Err(AVERROR_EINVAL);
    }
    let whitelist = whitelist.unwrap_or(CONCAT_DEFAULT_WHITELIST);

    // if (!av_strstart(uri, "concat:", &uri)) { av_log(...); return AVERROR(EINVAL); }
    let Some(rest) = av_strstart(uri, "concat:") else {
        return Err(AVERROR_EINVAL);
    };
    let uri = &uri[rest..];

    // for (i = 0, len = 1; uri[i]; i++) if (uri[i] == *AV_CAT_SEPARATOR) len++;
    // av_realloc_array(NULL, len, sizeof(*nodes)): the allocation failure
    // path is not representable with Rust Vecs.
    let capacity = 1 + uri.as_bytes().iter().filter(|&&b| b == AV_CAT_SEPARATOR[0]).count();
    let mut nodes: Vec<ConcatNode> = Vec::with_capacity(capacity);

    let mut err: i32 = 0;
    let mut total_size: i64 = 0;

    // handle input
    if uri.is_empty() {
        err = AVERROR_ENOENT;
    }

    // for (i = 0; *uri; i++) { ... }
    let bytes = uri.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        // len = strcspn(uri, AV_CAT_SEPARATOR)
        let len = c_strcspn(&bytes[pos..], AV_CAT_SEPARATOR);
        // av_reallocp(&node_uri, len + 1) + av_strlcpy(node_uri, uri, len + 1):
        // the node URI is a slice of the input (no allocation needed). The
        // slice bounds are char boundaries: the separator is ASCII.
        let node_uri = &uri[pos..pos + len];
        // uri += len + strspn(uri + len, AV_CAT_SEPARATOR)
        pos += len + c_strspn(&bytes[pos + len..], AV_CAT_SEPARATOR);

        // err = ffurl_open_whitelist(&uc, node_uri, flags,
        //                            &h->interrupt_callback, NULL,
        //                            h->protocol_whitelist, h->protocol_blacklist, h);
        let mut uc = match ffurl_open_whitelist(
            node_uri,
            flags,
            Some(whitelist),
            blacklist,
            registry,
        ) {
            Ok(uc) => uc,
            Err(e) => {
                err = e;
                break;
            }
        };

        // if ((size = ffurl_size(uc)) < 0) { ffurl_close(uc); err = AVERROR(ENOSYS); break; }
        let size = ffurl_size(&mut uc);
        if size < 0 {
            ffurl_close(uc);
            err = AVERROR_ENOSYS;
            break;
        }

        // if (total_size > INT64_MAX - size) { ffurl_close(uc); err = AVERROR_INVALIDDATA; break; }
        if total_size > i64::MAX - size {
            ffurl_close(uc);
            err = AVERROR_INVALIDDATA;
            break;
        }

        // assembling
        nodes.push(ConcatNode { uc, size });
        total_size += size;
    }
    // av_free(node_uri): nothing to free (slice).
    // data->length = i (== nodes.len()).

    let mut ctx = ConcatContext {
        nodes,
        current: 0,
        total_size,
        flags,
        eof_reached: false,
    };
    if err < 0 {
        // if (err < 0) concat_close(h);
        let _ = concat_close(&mut ctx);
    } else {
        // else if (!(nodes = av_realloc(nodes, data->length * sizeof(*nodes)))) {
        //     concat_close(h); err = AVERROR(ENOMEM);
        // }
        // data->length >= 1 whenever err >= 0, so the C OOM path is
        // unreachable; the shrink is modelled by shrink_to_fit.
        ctx.nodes.shrink_to_fit();
    }
    // data->total_size = total_size; (already stored)
    if err < 0 { Err(err) } else { Ok(ctx) }
}

/// `concat_read()`: the shared read callback.
///
/// # Errors
///
/// Returns `AVERROR_EOF` when the end of the last node is reached with
/// nothing read, the node's error code when a node read fails with nothing
/// read, or the number of bytes read (possibly short).
pub fn concat_read(h: &mut ConcatContext, buf: &mut [u8]) -> i32 {
    // C: int result, total = 0; — `result` is uninitialized when the loop
    // never runs (zero-length read): UB, modelled as 0 here.
    let mut result: i32 = 0;
    let mut total: i32 = 0;
    let mut i = h.current;
    let mut off = 0usize;
    let mut size = buf.len() as i32;

    // Reading a closed (empty) context is use-after-free in C (UB); the
    // port refuses instead of panicking.
    if h.nodes.is_empty() {
        return AVERROR_EIO;
    }

    // while (size > 0) { ... }
    while size > 0 {
        // result = ffurl_read(nodes[i].uc, buf, size);
        result = ffurl_read2(&mut h.nodes[i].uc, &mut buf[off..]);
        if result == AVERROR_EOF {
            // if (i + 1 == data->length ||
            //     ffurl_seek(nodes[++i].uc, 0, SEEK_SET) < 0) break;
            if i + 1 == h.nodes.len() {
                break;
            }
            i += 1;
            if ffurl_seek2(&mut h.nodes[i].uc, 0, SEEK_SET) < 0 {
                break;
            }
            result = 0;
        }
        // if (result < 0) return total ? total : result;
        // (the early return does NOT save data->current)
        if result < 0 {
            return if total != 0 { total } else { result };
        }
        total += result;
        off += result as usize;
        size -= result;
    }
    // data->current = i;
    h.current = i;
    // return total ? total : result;
    if total != 0 { total } else { result }
}

/// `concat_seek()`: the shared seek callback.
///
/// # Errors
///
/// Returns `AVERROR(EINVAL)` for an unknown `whence` (including any
/// `AVSEEK_FORCE` bit, which the C `switch` does not mask) or when the
/// underlying node seek fails; otherwise the new absolute position.
pub fn concat_seek(h: &mut ConcatContext, pos: i64, whence: i32) -> i64 {
    let mut pos = pos;
    let mut whence = whence;

    // if ((whence & AVSEEK_SIZE)) return data->total_size;
    if whence & AVSEEK_SIZE != 0 {
        return h.total_size;
    }
    // C indexes nodes[SIZE_MAX] (SEEK_END) or nodes[0] (SEEK_CUR/SEEK_SET)
    // on an empty (closed) context: use-after-free, UB. The port refuses.
    if h.nodes.is_empty() {
        return i64::from(AVERROR_EINVAL);
    }

    let mut i: usize;
    match whence {
        SEEK_END => {
            // for (i = data->length - 1; i && pos < -nodes[i].size; i--)
            //     pos += nodes[i].size;
            i = h.nodes.len() - 1;
            while i != 0 && pos < -h.nodes[i].size {
                pos += h.nodes[i].size;
                i -= 1;
            }
        }
        SEEK_CUR => {
            // get the absolute position
            // for (i = 0; i != data->current; i++) pos += nodes[i].size;
            i = 0;
            while i != h.current {
                pos = pos.wrapping_add(h.nodes[i].size);
                i += 1;
            }
            // pos += ffurl_seek(nodes[i].uc, 0, SEEK_CUR);
            // (the probe result is NOT checked: a negative value is added)
            pos = pos.wrapping_add(ffurl_seek2(&mut h.nodes[i].uc, 0, SEEK_CUR));
            // whence = SEEK_SET; fall through with the absolute position
            whence = SEEK_SET;
            // case SEEK_SET:
            // for (i = 0; i != data->length - 1 && pos >= nodes[i].size; i++)
            //     pos -= nodes[i].size;
            i = 0;
            while i != h.nodes.len() - 1 && pos >= h.nodes[i].size {
                pos -= h.nodes[i].size;
                i += 1;
            }
        }
        SEEK_SET => {
            // for (i = 0; i != data->length - 1 && pos >= nodes[i].size; i++)
            //     pos -= nodes[i].size;
            i = 0;
            while i != h.nodes.len() - 1 && pos >= h.nodes[i].size {
                pos -= h.nodes[i].size;
                i += 1;
            }
        }
        // default: return AVERROR(EINVAL);
        _ => return i64::from(AVERROR_EINVAL),
    }

    // result = ffurl_seek(nodes[i].uc, pos, whence);
    let mut result = ffurl_seek2(&mut h.nodes[i].uc, pos, whence);
    if result >= 0 {
        // data->current = i;
        h.current = i;
        // while (i) result += nodes[--i].size;
        // (C signed overflow is UB; the oracle platform wraps)
        while i != 0 {
            i -= 1;
            result = result.wrapping_add(h.nodes[i].size);
        }
    }
    result
}

/// `concat_close()`: the shared close callback.
///
/// # Errors
///
/// Returns 0 when every node closed cleanly, `-1` otherwise (the C code
/// bitwise-ORs all the `ffurl_closep` results and tests the sign).
pub fn concat_close(h: &mut ConcatContext) -> i32 {
    let mut err: i32 = 0;
    // for (i = 0; i != data->length; i++) err |= ffurl_closep(&nodes[i].uc);
    // (draining takes ownership of each URLContext; the C code NULLs the
    // slots and frees the array, which the empty Vec models)
    for node in h.nodes.drain(..) {
        err |= ffurl_close(node.uc);
    }
    // av_freep(&data->nodes);
    // return err < 0 ? -1 : 0;
    if err < 0 { -1 } else { 0 }
}

/// `concatf_open()`: the `concatf:` protocol open callback.
///
/// The URL after `"concatf:"` is a *list file* URL; its content is one URL
/// per line (parsed with `av_get_token`, so backslash and single-quote
/// escaping apply). The list is opened with hardcoded `AVIO_FLAG_READ`;
/// the nodes get the parent `flags`.
///
/// # Errors
///
/// * `AVERROR(EIO)` when `flags` has `AVIO_FLAG_WRITE`;
/// * `AVERROR(EINVAL)` for the whitelist/blacklist or prefix checks;
/// * `AVERROR(ENOENT)` for an empty URL;
/// * the list `ffio_open_whitelist()` / `avio_read_to_bprint()` error;
/// * `AVERROR(ENAMETOOLONG)` on the node-count overflow guard (unreachable
///   with Rust `Vec`s);
/// * the node open / size errors (`ENOSYS`, `AVERROR_INVALIDDATA`);
/// * `AVERROR_INVALIDDATA` when the list yields zero nodes (this
///   **overwrites** any error from the first node's open, like C).
pub fn concatf_open(
    uri: &str,
    flags: i32,
    whitelist: Option<&str>,
    blacklist: Option<&str>,
    registry: &UrlProtocolRegistry,
) -> Result<ConcatContext, i32> {
    // url_alloc_for_protocol(): concatf has url_read but no url_write.
    if flags & AVIO_FLAG_WRITE != 0 {
        return Err(AVERROR_EIO);
    }
    // ffurl_connect(): check the caller's whitelist/blacklist against the
    // protocol name BEFORE installing the default whitelist.
    if let Some(wl) = whitelist
        && !av_match_list(CONCATF_PROTOCOL_NAME, wl, b',')
    {
        return Err(AVERROR_EINVAL);
    }
    if let Some(bl) = blacklist
        && av_match_list(CONCATF_PROTOCOL_NAME, bl, b',')
    {
        return Err(AVERROR_EINVAL);
    }
    let whitelist = whitelist.unwrap_or(CONCATF_DEFAULT_WHITELIST);

    // if (!av_strstart(uri, "concatf:", &uri)) { av_log(...); return AVERROR(EINVAL); }
    let Some(rest) = av_strstart(uri, "concatf:") else {
        return Err(AVERROR_EINVAL);
    };
    let uri = &uri[rest..];

    // handle input
    if uri.is_empty() {
        return Err(AVERROR_ENOENT);
    }

    // err = ffio_open_whitelist(&in, uri, AVIO_FLAG_READ,
    //                           &h->interrupt_callback, NULL,
    //                           h->protocol_whitelist, h->protocol_blacklist);
    let mut in_ctx = ffio_open_whitelist(
        uri,
        AVIO_FLAG_READ,
        Some(whitelist),
        blacklist,
        registry,
    )?;

    // av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
    // err = avio_read_to_bprint(in, &bp, SIZE_MAX);
    let err = in_ctx.avio_read_to_bprint(&mut bp, usize::MAX);
    // avio_closep(&in);
    let mut in_opt = Some(in_ctx);
    let _ = avio_closep(&mut in_opt);
    if err < 0 {
        // av_bprint_finalize(&bp, NULL);
        let _ = bp.av_bprint_finalize(None);
        return Err(err);
    }

    // cursor = bp.str; while (*cursor) { ... }
    // C string semantics: the bprint content is NUL-terminated; an
    // embedded NUL ends the list.
    let raw = bp.as_bytes();
    let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let text = String::from_utf8_lossy(&raw[..nul]).into_owned();
    let bytes = text.as_bytes();
    let mut cursor = 0usize;
    let mut nodes: Vec<ConcatNode> = Vec::new();
    let mut total_size: i64 = 0;
    let mut err: i32 = 0;

    while cursor < bytes.len() {
        // int leading_spaces = strspn(cursor, " \n\t\r");
        let leading_spaces = c_strspn(&bytes[cursor..], b" \n\t\r");
        // if (!cursor[leading_spaces]) break;
        if cursor + leading_spaces >= bytes.len() {
            break;
        }

        // node_uri = av_get_token(&cursor, "\r\n");
        // (C returns NULL only on allocation failure; the Rust av_get_token
        // port cannot fail)
        let mut token_pos = cursor;
        let node_uri = av_get_token(&text, &mut token_pos, "\r\n");
        cursor = token_pos;
        // if (*cursor) cursor++;
        if cursor < bytes.len() {
            cursor += 1;
        }

        // if (++len == SIZE_MAX / sizeof(*nodes)) { ... ENAMETOOLONG ... }
        let len = nodes.len() + 1;
        if len == usize::MAX / std::mem::size_of::<ConcatNode>() {
            err = AVERROR_ENAMETOOLONG;
            break;
        }

        // err = ffurl_open_whitelist(&uc, node_uri, flags,
        //                            &h->interrupt_callback, NULL,
        //                            h->protocol_whitelist, h->protocol_blacklist, h);
        let mut uc = match ffurl_open_whitelist(
            &node_uri,
            flags,
            Some(whitelist),
            blacklist,
            registry,
        ) {
            Ok(uc) => uc,
            Err(e) => {
                err = e;
                break;
            }
        };

        // if ((size = ffurl_size(uc)) < 0) { ffurl_close(uc); err = AVERROR(ENOSYS); break; }
        let size = ffurl_size(&mut uc);
        if size < 0 {
            ffurl_close(uc);
            err = AVERROR_ENOSYS;
            break;
        }

        // if (total_size > INT64_MAX - size) { ffurl_close(uc); err = AVERROR_INVALIDDATA; break; }
        if total_size > i64::MAX - size {
            ffurl_close(uc);
            err = AVERROR_INVALIDDATA;
            break;
        }

        // nodes = av_fast_realloc(data->nodes, &nodes_size, sizeof(*nodes) * len);
        // (Vec growth replaces av_fast_realloc; the observable effect — the
        // array holds len nodes — is identical)
        // data->nodes[i].uc = uc; data->nodes[i++].size = size;
        nodes.push(ConcatNode { uc, size });
        total_size += size;
    }
    // av_bprint_finalize(&bp, NULL);
    let _ = bp.av_bprint_finalize(None);
    // data->length = i (== nodes.len()).

    let mut ctx = ConcatContext {
        nodes,
        current: 0,
        total_size,
        flags,
        eof_reached: false,
    };
    // if (!data->length) err = AVERROR_INVALIDDATA;
    if ctx.nodes.is_empty() {
        err = AVERROR_INVALIDDATA;
    }
    // if (err < 0) concat_close(h);
    if err < 0 {
        let _ = concat_close(&mut ctx);
        return Err(err);
    }
    // data->total_size = total_size; (already stored)
    Ok(ctx)
}

/// [`AvioRead`] adapter: `concat_read` with the trait's `Ok(0)`-at-EOF
/// convention (the C protocol returns `AVERROR_EOF`).
///
/// `avio_seek` masks `AVSEEK_FORCE` like `ffurl_seek2`; `avio_tell` is
/// `concat_seek(0, SEEK_CUR)`; `avio_size` is `data->total_size`;
/// `avio_eof` reports the AVIO-layer `eof_reached` flag (set when a read
/// hits EOF, cleared by a successful seek).
impl AvioRead for ConcatContext {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = concat_read(self, buf);
        if ret == AVERROR_EOF {
            self.eof_reached = true;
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
        // ffurl_seek2() masks AVSEEK_FORCE before calling the protocol.
        let ret = concat_seek(self, offset, whence & !AVSEEK_FORCE);
        if ret < 0 {
            Err(ret as i32)
        } else {
            self.eof_reached = false;
            Ok(ret)
        }
    }

    fn avio_tell(&mut self) -> i64 {
        let ret = concat_seek(self, 0, SEEK_CUR);
        if ret >= 0 {
            self.eof_reached = false;
        }
        ret
    }

    fn avio_size(&self) -> i64 {
        self.total_size
    }

    fn avio_eof(&self) -> bool {
        self.eof_reached
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::read_all;
    use rustmpeg_format_core::url::{MEM_PROTOCOL, URLProtocol, UrlProtocolRegistry};
    use rustmpeg_util::error::AVERROR_PROTOCOL_NOT_FOUND;

    const SAMPLE_A: &[u8] = b"AAA";
    const SAMPLE_B: &[u8] = b"BBBB";
    const SAMPLE_C: &[u8] = b"CC";

    fn hex(data: &[u8]) -> String {
        let mut s = String::with_capacity(data.len() * 2);
        for b in data {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    fn mem_url(data: &[u8]) -> String {
        format!("mem:{}", hex(data))
    }

    fn mem_registry() -> UrlProtocolRegistry {
        let mut r = UrlProtocolRegistry::new();
        r.register(&MEM_PROTOCOL);
        r
    }

    /// Registry with the built-in `file` and `mem` protocols (for the
    /// `file:` node tests).
    fn default_registry() -> UrlProtocolRegistry {
        UrlProtocolRegistry::with_default_protocols()
    }

    fn registry_with(extra: &'static URLProtocol) -> UrlProtocolRegistry {
        let mut r = mem_registry();
        r.register(extra);
        r
    }

    fn open(url: &str) -> Result<ConcatContext, i32> {
        ConcatContext::open_with_whitelist(
            url,
            AVIO_FLAG_READ,
            Some("concat,mem"),
            None,
            &mem_registry(),
        )
    }

    fn openf_url(url: &str) -> Result<ConcatContext, i32> {
        ConcatContext::openf_with_whitelist(
            url,
            AVIO_FLAG_READ,
            Some("concatf,mem"),
            None,
            &mem_registry(),
        )
    }

    fn openf(list: &str) -> Result<ConcatContext, i32> {
        openf_url(&format!("concatf:mem:{}", hex(list.as_bytes())))
    }

    /// Read everything with a 7-byte buffer (exercises cross-node reads).
    fn read_all_ctx(ctx: &mut ConcatContext) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = [0u8; 7];
        loop {
            let n = concat_read(ctx, &mut buf);
            if n == AVERROR_EOF {
                break;
            }
            assert!(n > 0, "unexpected read error {n}");
            out.extend_from_slice(&buf[..n as usize]);
        }
        out
    }

    fn three_node_url() -> String {
        format!(
            "concat:{}|{}|{}",
            mem_url(SAMPLE_A),
            mem_url(SAMPLE_B),
            mem_url(SAMPLE_C)
        )
    }

    // ------------------------------------------------------------------
    // fake protocols for the error paths
    // ------------------------------------------------------------------

    fn ok_open(_h: &mut URLContext, _url: &str, _flags: i32) -> i32 {
        0
    }
    fn eof_read(_h: &mut URLContext, _buf: &mut [u8]) -> i32 {
        AVERROR_EOF
    }
    fn ok_close(_h: &mut URLContext) -> i32 {
        0
    }
    fn zero_seek(_h: &mut URLContext, pos: i64, whence: i32) -> i64 {
        if whence == AVSEEK_SIZE { 0 } else { pos }
    }

    /// `url_seek` always fails -> `ffurl_size` fails -> `concat_open` ENOSYS.
    fn failing_seek(_h: &mut URLContext, _pos: i64, _whence: i32) -> i64 {
        i64::from(AVERROR_EINVAL)
    }
    static FAILING_SIZE_PROTOCOL: URLProtocol = URLProtocol {
        name: "failingsize",
        flags: 0,
        default_whitelist: None,
        url_open: Some(ok_open),
        url_read: Some(eof_read),
        url_write: None,
        url_seek: Some(failing_seek),
        url_close: Some(ok_close),
        url_read_pause: None,
        url_read_seek: None,
        url_get_file_handle: None,
        url_check: None,
        url_get_short_seek: None,
    };

    /// Reports `i64::MAX` size -> total_size overflow -> INVALIDDATA.
    fn huge_seek(_h: &mut URLContext, pos: i64, whence: i32) -> i64 {
        if whence == AVSEEK_SIZE { i64::MAX } else { pos }
    }
    static HUGE_SIZE_PROTOCOL: URLProtocol = URLProtocol {
        name: "hugesize",
        flags: 0,
        default_whitelist: None,
        url_open: Some(ok_open),
        url_read: Some(eof_read),
        url_write: None,
        url_seek: Some(huge_seek),
        url_close: Some(ok_close),
        url_read_pause: None,
        url_read_seek: None,
        url_get_file_handle: None,
        url_check: None,
        url_get_short_seek: None,
    };

    /// `url_close` fails -> `concat_close` returns -1.
    fn failing_close(_h: &mut URLContext) -> i32 {
        AVERROR_EIO
    }
    static FAILING_CLOSE_PROTOCOL: URLProtocol = URLProtocol {
        name: "failingclose",
        flags: 0,
        default_whitelist: None,
        url_open: Some(ok_open),
        url_read: Some(eof_read),
        url_write: None,
        url_seek: Some(zero_seek),
        url_close: Some(failing_close),
        url_read_pause: None,
        url_read_seek: None,
        url_get_file_handle: None,
        url_check: None,
        url_get_short_seek: None,
    };

    /// Read always fails (size 4) -> `concat_read` error propagation.
    fn failing_read(_h: &mut URLContext, _buf: &mut [u8]) -> i32 {
        AVERROR_EIO
    }
    fn four_seek(_h: &mut URLContext, pos: i64, whence: i32) -> i64 {
        if whence == AVSEEK_SIZE { 4 } else { pos }
    }
    static FAILING_READ_PROTOCOL: URLProtocol = URLProtocol {
        name: "failingread",
        flags: 0,
        default_whitelist: None,
        url_open: Some(ok_open),
        url_read: Some(failing_read),
        url_write: None,
        url_seek: Some(four_seek),
        url_close: Some(ok_close),
        url_read_pause: None,
        url_read_seek: None,
        url_get_file_handle: None,
        url_check: None,
        url_get_short_seek: None,
    };

    /// Read EOF + seek fails -> the EOF-advance failure path.
    fn four_seek_fail(_h: &mut URLContext, _pos: i64, whence: i32) -> i64 {
        if whence == AVSEEK_SIZE { 4 } else { i64::from(AVERROR_EINVAL) }
    }
    static EOF_SEEK_FAIL_PROTOCOL: URLProtocol = URLProtocol {
        name: "eofseekfail",
        flags: 0,
        default_whitelist: None,
        url_open: Some(ok_open),
        url_read: Some(eof_read),
        url_write: None,
        url_seek: Some(four_seek_fail),
        url_close: Some(ok_close),
        url_read_pause: None,
        url_read_seek: None,
        url_get_file_handle: None,
        url_check: None,
        url_get_short_seek: None,
    };

    /// `SEEK_CUR` probe fails (size 4) -> the unchecked-probe trap.
    fn curseek_fail(_h: &mut URLContext, pos: i64, whence: i32) -> i64 {
        match whence {
            AVSEEK_SIZE => 4,
            SEEK_CUR => i64::from(AVERROR_EINVAL),
            _ => pos,
        }
    }
    static CURSEEK_FAIL_PROTOCOL: URLProtocol = URLProtocol {
        name: "curseekfail",
        flags: 0,
        default_whitelist: None,
        url_open: Some(ok_open),
        url_read: Some(eof_read),
        url_write: None,
        url_seek: Some(curseek_fail),
        url_close: Some(ok_close),
        url_read_pause: None,
        url_read_seek: None,
        url_get_file_handle: None,
        url_check: None,
        url_get_short_seek: None,
    };

    /// `url_seek` always returns `i64::MAX` -> the result accumulation
    /// `i64::MAX + size` overflows (C UB, the port wraps).
    fn huge_result_seek(_h: &mut URLContext, _pos: i64, whence: i32) -> i64 {
        if whence == AVSEEK_SIZE { 4 } else { i64::MAX }
    }
    static HUGE_RESULT_PROTOCOL: URLProtocol = URLProtocol {
        name: "hugeresult",
        flags: 0,
        default_whitelist: None,
        url_open: Some(ok_open),
        url_read: Some(eof_read),
        url_write: None,
        url_seek: Some(huge_result_seek),
        url_close: Some(ok_close),
        url_read_pause: None,
        url_read_seek: None,
        url_get_file_handle: None,
        url_check: None,
        url_get_short_seek: None,
    };

    // ------------------------------------------------------------------
    // concat_open
    // ------------------------------------------------------------------

    #[test]
    fn open_parses_separators() {
        let mut ctx = open(&three_node_url()).unwrap();
        assert_eq!(ctx.length(), 3);
        assert_eq!(ctx.total_size(), 9);
        assert_eq!(ctx.current(), 0);
        assert_eq!(ctx.flags(), AVIO_FLAG_READ);
        assert_eq!(read_all_ctx(&mut ctx), b"AAABBBBCC");
        assert_eq!(ctx.current(), 2);
        // node accessors
        let sizes: Vec<i64> = ctx.nodes().iter().map(ConcatNode::size).collect();
        assert_eq!(sizes, vec![3, 4, 2]);
        assert_eq!(ctx.nodes()[0].uc().filename, "mem:414141");
    }

    #[test]
    fn open_separator_edge_cases() {
        // empty token between separators is skipped (strspn)
        let ctx = open(&format!(
            "concat:{}||{}",
            mem_url(SAMPLE_A),
            mem_url(SAMPLE_B)
        ))
        .unwrap();
        assert_eq!(ctx.length(), 2);
        // trailing separator is skipped
        let ctx = open(&format!("concat:{}|", mem_url(SAMPLE_A))).unwrap();
        assert_eq!(ctx.length(), 1);
        // leading separator -> empty first node, really opened: with "file"
        // whitelisted the file protocol reports ENOENT for ""
        assert_eq!(
            ConcatContext::open_with_whitelist(
                &format!("concat:|{}", mem_url(SAMPLE_A)),
                AVIO_FLAG_READ,
                Some("concat,mem,file"),
                None,
                &default_registry()
            )
            .unwrap_err(),
            AVERROR_ENOENT
        );
        // ... with only "concat,mem" whitelisted the empty node fails the
        // file-protocol whitelist check first (EINVAL)
        assert_eq!(
            ConcatContext::open_with_whitelist(
                &format!("concat:|{}", mem_url(SAMPLE_A)),
                AVIO_FLAG_READ,
                Some("concat,mem"),
                None,
                &default_registry()
            )
            .unwrap_err(),
            AVERROR_EINVAL
        );
        // zero-size node is fine
        let mut ctx = open(&format!(
            "concat:mem:|{}|{}",
            mem_url(SAMPLE_A),
            mem_url(SAMPLE_B)
        ))
        .unwrap();
        assert_eq!(ctx.length(), 3);
        let mut buf = [0u8; 2];
        assert_eq!(concat_read(&mut ctx, &mut buf), 2);
        assert_eq!(&buf, b"AA");
        assert_eq!(ctx.current(), 1);
    }

    #[test]
    fn open_errors() {
        // prefix check
        assert_eq!(open("concat").unwrap_err(), AVERROR_EINVAL);
        assert_eq!(open("concatx:mem:41").unwrap_err(), AVERROR_EINVAL);
        assert_eq!(open("CONCAT:mem:41").unwrap_err(), AVERROR_EINVAL);
        // empty URL
        assert_eq!(open("concat:").unwrap_err(), AVERROR_ENOENT);
        // node protocol not found
        assert_eq!(
            open("concat:mem:41|bogus:x").unwrap_err(),
            AVERROR_PROTOCOL_NOT_FOUND
        );
        // node mem hex invalid
        assert_eq!(open("concat:mem:41|mem:zz").unwrap_err(), AVERROR_EINVAL);
        // node file missing (file whitelisted)
        let missing = format!("concat:mem:41|file:{}", std::env::temp_dir().join("rustmpeg_concat_definitely_missing.bin").display());
        assert_eq!(
            ConcatContext::open_with_whitelist(
                &missing,
                AVIO_FLAG_READ,
                Some("concat,mem,file"),
                None,
                &default_registry()
            )
            .unwrap_err(),
            AVERROR_ENOENT
        );
        // write flag rejected (concat has no url_write)
        assert_eq!(
            ConcatContext::open_with_whitelist(
                "concat:mem:41",
                AVIO_FLAG_WRITE,
                Some("concat,mem"),
                None,
                &mem_registry()
            )
            .unwrap_err(),
            AVERROR_EIO
        );
        // whitelist excludes concat
        assert_eq!(
            ConcatContext::open_with_whitelist(
                "concat:mem:41",
                AVIO_FLAG_READ,
                Some("mem"),
                None,
                &mem_registry()
            )
            .unwrap_err(),
            AVERROR_EINVAL
        );
        // empty whitelist rejects everything (like C av_match_list)
        assert_eq!(
            ConcatContext::open_with_whitelist(
                "concat:mem:41",
                AVIO_FLAG_READ,
                Some(""),
                None,
                &mem_registry()
            )
            .unwrap_err(),
            AVERROR_EINVAL
        );
        // blacklist includes concat
        assert_eq!(
            ConcatContext::open_with_whitelist(
                "concat:mem:41",
                AVIO_FLAG_READ,
                Some("concat,mem"),
                Some("concat"),
                &mem_registry()
            )
            .unwrap_err(),
            AVERROR_EINVAL
        );
        // default whitelist (None) does not include mem
        assert_eq!(
            ConcatContext::open("concat:mem:41", AVIO_FLAG_READ, &mem_registry())
                .unwrap_err(),
            AVERROR_EINVAL
        );
    }

    #[test]
    fn open_size_errors() {
        // ffurl_size failure -> ENOSYS
        let reg = registry_with(&FAILING_SIZE_PROTOCOL);
        assert_eq!(
            ConcatContext::open_with_whitelist(
                "concat:failingsize:x",
                AVIO_FLAG_READ,
                Some("concat,failingsize"),
                None,
                &reg
            )
            .unwrap_err(),
            AVERROR_ENOSYS
        );
        // total_size overflow -> INVALIDDATA (i64::MAX + i64::MAX)
        let reg = registry_with(&HUGE_SIZE_PROTOCOL);
        assert_eq!(
            ConcatContext::open_with_whitelist(
                "concat:hugesize:x|hugesize:y",
                AVIO_FLAG_READ,
                Some("concat,hugesize"),
                None,
                &reg
            )
            .unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // a single i64::MAX node is fine (no overflow)
        let mut ctx = ConcatContext::open_with_whitelist(
            "concat:hugesize:x",
            AVIO_FLAG_READ,
            Some("concat,hugesize"),
            None,
            &reg
        )
        .unwrap();
        assert_eq!(ctx.total_size(), i64::MAX);
        assert_eq!(concat_seek(&mut ctx, 0, AVSEEK_SIZE), i64::MAX);
    }

    // ------------------------------------------------------------------
    // concat_read
    // ------------------------------------------------------------------

    #[test]
    fn read_eof_and_current() {
        let mut ctx = open(&three_node_url()).unwrap();
        // read exactly node 0
        let mut buf = [0u8; 3];
        assert_eq!(concat_read(&mut ctx, &mut buf), 3);
        assert_eq!(&buf, b"AAA");
        assert_eq!(ctx.current(), 0);
        // next read crosses into node 1
        let mut buf = [0u8; 2];
        assert_eq!(concat_read(&mut ctx, &mut buf), 2);
        assert_eq!(&buf, b"BB");
        assert_eq!(ctx.current(), 1);
        // a read spanning the rest of node 1 and node 2
        let mut buf = [0u8; 16];
        assert_eq!(concat_read(&mut ctx, &mut buf), 4);
        assert_eq!(&buf[..4], b"BBCC");
        assert_eq!(ctx.current(), 2);
        // now at EOF
        assert_eq!(concat_read(&mut ctx, &mut buf), AVERROR_EOF);
        assert_eq!(ctx.current(), 2);
        // EOF is sticky
        assert_eq!(concat_read(&mut ctx, &mut buf), AVERROR_EOF);
        // zero-length read returns 0 (C's uninitialized result modelled as 0)
        let mut empty: [u8; 0] = [];
        assert_eq!(concat_read(&mut ctx, &mut empty), 0);
    }

    #[test]
    fn read_one_byte_at_a_time() {
        let mut ctx = open(&three_node_url()).unwrap();
        let mut out = Vec::new();
        let mut b = [0u8; 1];
        loop {
            let n = concat_read(&mut ctx, &mut b);
            if n == AVERROR_EOF {
                break;
            }
            assert_eq!(n, 1);
            out.push(b[0]);
        }
        assert_eq!(out, b"AAABBBBCC");
        assert_eq!(ctx.current(), 2);
    }

    #[test]
    fn read_error_propagation() {
        let reg = registry_with(&FAILING_READ_PROTOCOL);
        let url = format!("concat:{}|failingread:x", mem_url(SAMPLE_A));
        let mut ctx = ConcatContext::open_with_whitelist(
            &url,
            AVIO_FLAG_READ,
            Some("concat,mem,failingread"),
            None,
            &reg,
        )
        .unwrap();
        let mut buf = [0u8; 16];
        // node 0 gives 3 bytes, then the failing node's read error wins:
        // total != 0 so the byte count is returned
        assert_eq!(concat_read(&mut ctx, &mut buf), 3);
        assert_eq!(&buf[..3], b"AAA");
        // the early error return does NOT save data->current
        assert_eq!(ctx.current(), 0);
        // next read: node 0 EOF, advance, failing read -> EIO (total == 0)
        assert_eq!(concat_read(&mut ctx, &mut buf), AVERROR_EIO);
        assert_eq!(ctx.current(), 0);
    }

    #[test]
    fn read_eof_seek_failure() {
        let reg = registry_with(&EOF_SEEK_FAIL_PROTOCOL);
        let url = format!("concat:{}|eofseekfail:x", mem_url(SAMPLE_A));
        let mut ctx = ConcatContext::open_with_whitelist(
            &url,
            AVIO_FLAG_READ,
            Some("concat,mem,eofseekfail"),
            None,
            &reg,
        )
        .unwrap();
        let mut buf = [0u8; 16];
        // node 0 EOF, advancing to node 1 fails to seek: break with total=3
        assert_eq!(concat_read(&mut ctx, &mut buf), 3);
        assert_eq!(&buf[..3], b"AAA");
        // the break path DOES save the incremented current
        assert_eq!(ctx.current(), 1);
        // next read: node 1 read EOF, last node -> break, total=0 -> EOF
        assert_eq!(concat_read(&mut ctx, &mut buf), AVERROR_EOF);
        assert_eq!(ctx.current(), 1);
    }

    // ------------------------------------------------------------------
    // concat_seek
    // ------------------------------------------------------------------

    #[test]
    fn seek_size() {
        let mut ctx = open(&three_node_url()).unwrap();
        assert_eq!(concat_seek(&mut ctx, 0, AVSEEK_SIZE), 9);
        // the AVSEEK_SIZE test is a bit test, before the switch
        assert_eq!(concat_seek(&mut ctx, 123, AVSEEK_SIZE | SEEK_SET), 9);
        assert_eq!(concat_seek(&mut ctx, 123, AVSEEK_SIZE | SEEK_END), 9);
    }

    #[test]
    fn seek_set() {
        let mut ctx = open(&three_node_url()).unwrap();
        assert_eq!(concat_seek(&mut ctx, 0, SEEK_SET), 0);
        assert_eq!(ctx.current(), 0);
        assert_eq!(concat_seek(&mut ctx, 3, SEEK_SET), 3);
        assert_eq!(ctx.current(), 1);
        assert_eq!(concat_seek(&mut ctx, 4, SEEK_SET), 4);
        assert_eq!(ctx.current(), 1);
        assert_eq!(concat_seek(&mut ctx, 7, SEEK_SET), 7);
        assert_eq!(ctx.current(), 2);
        assert_eq!(concat_seek(&mut ctx, 9, SEEK_SET), 9);
        assert_eq!(ctx.current(), 2);
        // past the end: the last node is selected by exhaustion and the
        // underlying seek accepts the oversized offset
        assert_eq!(concat_seek(&mut ctx, 100, SEEK_SET), 100);
        assert_eq!(ctx.current(), 2);
        // reads follow the seeks
        assert_eq!(concat_seek(&mut ctx, 7, SEEK_SET), 7);
        let mut buf = [0u8; 4];
        assert_eq!(concat_read(&mut ctx, &mut buf), 2);
        assert_eq!(&buf[..2], b"CC");
        assert_eq!(concat_seek(&mut ctx, 0, SEEK_SET), 0);
        let mut buf = [0u8; 16];
        assert_eq!(concat_read(&mut ctx, &mut buf), 9);
        assert_eq!(&buf[..9], b"AAABBBBCC");
    }

    #[test]
    fn seek_end() {
        let mut ctx = open(&three_node_url()).unwrap();
        assert_eq!(concat_seek(&mut ctx, -1, SEEK_END), 8);
        assert_eq!(ctx.current(), 2);
        let mut buf = [0u8; 1];
        assert_eq!(concat_read(&mut ctx, &mut buf), 1);
        assert_eq!(&buf, b"C");
        assert_eq!(concat_seek(&mut ctx, -3, SEEK_END), 6);
        assert_eq!(ctx.current(), 1);
        let mut buf = [0u8; 1];
        assert_eq!(concat_read(&mut ctx, &mut buf), 1);
        assert_eq!(&buf, b"B");
        assert_eq!(concat_seek(&mut ctx, -9, SEEK_END), 0);
        assert_eq!(ctx.current(), 0);
        // before the beginning: the first node's seek fails (EINVAL)
        assert_eq!(
            concat_seek(&mut ctx, -10, SEEK_END),
            i64::from(AVERROR_EINVAL)
        );
        // failed seeks leave current untouched
        assert_eq!(ctx.current(), 0);
        // positive offsets from the end land on the last node
        assert_eq!(concat_seek(&mut ctx, 0, SEEK_END), 9);
        assert_eq!(ctx.current(), 2);
    }

    #[test]
    fn seek_cur() {
        let mut ctx = open(&three_node_url()).unwrap();
        assert_eq!(concat_seek(&mut ctx, 4, SEEK_SET), 4);
        assert_eq!(ctx.current(), 1);
        // SEEK_CUR resolves to the absolute position first
        assert_eq!(concat_seek(&mut ctx, 0, SEEK_CUR), 4);
        assert_eq!(ctx.current(), 1);
        assert_eq!(concat_seek(&mut ctx, -1, SEEK_CUR), 3);
        assert_eq!(ctx.current(), 1);
        assert_eq!(concat_seek(&mut ctx, 1, SEEK_CUR), 4);
        assert_eq!(ctx.current(), 1);
        // from node 0
        assert_eq!(concat_seek(&mut ctx, 0, SEEK_SET), 0);
        assert_eq!(concat_seek(&mut ctx, 2, SEEK_CUR), 2);
        assert_eq!(ctx.current(), 0);
        // the unchecked SEEK_CUR probe: a failing probe is added to pos
        // (here it drives the walk into node 0 with pos = -19, whose seek
        // then fails with EINVAL)
        let reg = registry_with(&CURSEEK_FAIL_PROTOCOL);
        let url = format!("concat:{}|curseekfail:x", mem_url(SAMPLE_A));
        let mut ctx2 = ConcatContext::open_with_whitelist(
            &url,
            AVIO_FLAG_READ,
            Some("concat,mem,curseekfail"),
            None,
            &reg,
        )
        .unwrap();
        assert_eq!(concat_seek(&mut ctx2, 3, SEEK_SET), 3);
        assert_eq!(ctx2.current(), 1);
        assert_eq!(
            concat_seek(&mut ctx2, 0, SEEK_CUR),
            i64::from(AVERROR_EINVAL)
        );
    }

    #[test]
    fn seek_invalid_whence() {
        let mut ctx = open(&three_node_url()).unwrap();
        assert_eq!(
            concat_seek(&mut ctx, 0, 12345),
            i64::from(AVERROR_EINVAL)
        );
        // AVSEEK_FORCE set -> the C switch hits default (the AVIO layer
        // masks it, a direct ffurl_seek2 caller does not)
        assert_eq!(
            concat_seek(&mut ctx, 0, SEEK_SET | AVSEEK_FORCE),
            i64::from(AVERROR_EINVAL)
        );
        assert_eq!(
            concat_seek(&mut ctx, 0, SEEK_CUR | AVSEEK_FORCE),
            i64::from(AVERROR_EINVAL)
        );
        // failed seeks leave current untouched
        assert_eq!(ctx.current(), 0);
    }

    #[test]
    fn seek_wrapping_overflow() {
        // C signed overflow in the result accumulation is UB; the port
        // wraps. Node 1's seek returns i64::MAX, so i64::MAX + 3 (node 0's
        // size) wraps around.
        let reg = registry_with(&HUGE_RESULT_PROTOCOL);
        let url = format!(
            "concat:{}|hugeresult:x|{}",
            mem_url(SAMPLE_A),
            mem_url(SAMPLE_C)
        );
        let mut ctx = ConcatContext::open_with_whitelist(
            &url,
            AVIO_FLAG_READ,
            Some("concat,mem,hugeresult"),
            None,
            &reg,
        )
        .unwrap();
        assert_eq!(
            concat_seek(&mut ctx, 3, SEEK_SET),
            i64::MAX.wrapping_add(3)
        );
        assert_eq!(ctx.current(), 1);
    }

    // ------------------------------------------------------------------
    // concat_close
    // ------------------------------------------------------------------

    #[test]
    fn close_and_use_after_close() {
        let mut ctx = open(&three_node_url()).unwrap();
        assert_eq!(concat_close(&mut ctx), 0);
        // C keeps length/current/total_size after close (only the array is
        // freed); AVSEEK_SIZE still reports the old total
        assert_eq!(ctx.length(), 0);
        assert_eq!(ctx.total_size(), 9);
        assert_eq!(concat_seek(&mut ctx, 0, AVSEEK_SIZE), 9);
        // ... but every other operation is use-after-free in C; the port
        // refuses instead of panicking
        let mut buf = [0u8; 4];
        assert_eq!(concat_read(&mut ctx, &mut buf), AVERROR_EIO);
        assert_eq!(
            concat_seek(&mut ctx, 0, SEEK_SET),
            i64::from(AVERROR_EINVAL)
        );
        // double close: C dereferences the freed array (UB); the port
        // returns 0
        assert_eq!(concat_close(&mut ctx), 0);
    }

    #[test]
    fn close_aggregates_errors() {
        let reg = registry_with(&FAILING_CLOSE_PROTOCOL);
        let mut ctx = ConcatContext::open_with_whitelist(
            "concat:failingclose:x",
            AVIO_FLAG_READ,
            Some("concat,failingclose"),
            None,
            &reg,
        )
        .unwrap();
        assert_eq!(concat_close(&mut ctx), -1);
    }

    // ------------------------------------------------------------------
    // concatf_open
    // ------------------------------------------------------------------

    #[test]
    fn concatf_basic() {
        let mut ctx = openf("mem:414141\nmem:42424242\n").unwrap();
        assert_eq!(ctx.length(), 2);
        assert_eq!(ctx.total_size(), 7);
        assert_eq!(read_all_ctx(&mut ctx), b"AAABBBB");
    }

    #[test]
    fn concatf_line_variants() {
        // CRLF line endings
        let mut ctx = openf("mem:414141\r\nmem:42424242\r\n").unwrap();
        assert_eq!(read_all_ctx(&mut ctx), b"AAABBBB");
        // leading spaces, blank lines, trailing whitespace
        let mut ctx = openf("  mem:414141\n\n\tmem:42424242\n   \n").unwrap();
        assert_eq!(read_all_ctx(&mut ctx), b"AAABBBB");
        // single quotes protect the token
        let mut ctx = openf("'mem:414141'\n'mem:42424242'\n").unwrap();
        assert_eq!(read_all_ctx(&mut ctx), b"AAABBBB");
        // backslash escapes (a Windows path needs forward slashes or quotes)
        let mut ctx = openf("mem\\:414141\nmem\\:42424242\n").unwrap();
        assert_eq!(read_all_ctx(&mut ctx), b"AAABBBB");
        // no trailing newline
        let mut ctx = openf("mem:414141\nmem:42424242").unwrap();
        assert_eq!(read_all_ctx(&mut ctx), b"AAABBBB");
        // only the first line
        let mut ctx = openf("mem:414141").unwrap();
        assert_eq!(ctx.length(), 1);
        assert_eq!(read_all_ctx(&mut ctx), b"AAA");
    }

    #[test]
    fn concatf_zero_size_node() {
        let mut ctx = openf("mem:\nmem:414141\n").unwrap();
        assert_eq!(ctx.length(), 2);
        let mut buf = [0u8; 3];
        assert_eq!(concat_read(&mut ctx, &mut buf), 3);
        assert_eq!(&buf, b"AAA");
        assert_eq!(ctx.current(), 1);
    }

    #[test]
    fn concatf_errors() {
        // empty list -> INVALIDDATA
        assert_eq!(openf("").unwrap_err(), AVERROR_INVALIDDATA);
        // whitespace-only list -> INVALIDDATA
        assert_eq!(openf("   \n\t\r\n").unwrap_err(), AVERROR_INVALIDDATA);
        // first node fails -> INVALIDDATA (the C err overwrite)
        assert_eq!(
            openf("bogus:x\nmem:414141\n").unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // second node fails -> the underlying error
        assert_eq!(
            openf("mem:414141\nbogus:x\n").unwrap_err(),
            AVERROR_PROTOCOL_NOT_FOUND
        );
        // list URL itself fails
        assert_eq!(
            openf_url("concatf:mem:zz").unwrap_err(),
            AVERROR_EINVAL
        );
        // prefix / empty URL
        assert_eq!(openf_url("concatf").unwrap_err(), AVERROR_EINVAL);
        assert_eq!(openf_url("concatf:").unwrap_err(), AVERROR_ENOENT);
        // write flag rejected
        assert_eq!(
            ConcatContext::openf_with_whitelist(
                "concatf:mem:",
                AVIO_FLAG_WRITE,
                Some("concatf,mem"),
                None,
                &mem_registry()
            )
            .unwrap_err(),
            AVERROR_EIO
        );
        // whitelist / blacklist
        assert_eq!(
            ConcatContext::openf_with_whitelist(
                "concatf:mem:",
                AVIO_FLAG_READ,
                Some("mem"),
                None,
                &mem_registry()
            )
            .unwrap_err(),
            AVERROR_EINVAL
        );
        assert_eq!(
            ConcatContext::openf_with_whitelist(
                "concatf:mem:",
                AVIO_FLAG_READ,
                Some("concatf,mem"),
                Some("concatf"),
                &mem_registry()
            )
            .unwrap_err(),
            AVERROR_EINVAL
        );
        // missing list file
        let missing = format!(
            "concatf:file:{}",
            std::env::temp_dir().join("rustmpeg_concatf_definitely_missing.txt").display()
        );
        assert_eq!(
            ConcatContext::openf_with_whitelist(
                &missing,
                AVIO_FLAG_READ,
                Some("concatf,file"),
                None,
                &default_registry()
            )
            .unwrap_err(),
            AVERROR_ENOENT
        );
    }

    #[test]
    fn concatf_size_errors() {
        // node size failure on the FIRST node -> the C err overwrite:
        // zero assembled nodes means AVERROR_INVALIDDATA wins over ENOSYS
        let reg = registry_with(&FAILING_SIZE_PROTOCOL);
        let list = "failingsize:x";
        assert_eq!(
            ConcatContext::openf_with_whitelist(
                &format!("concatf:mem:{}", hex(list.as_bytes())),
                AVIO_FLAG_READ,
                Some("concatf,mem,failingsize"),
                None,
                &reg
            )
            .unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // node size failure on a LATER node -> ENOSYS (length >= 1)
        let list = "mem:414141\nfailingsize:x";
        assert_eq!(
            ConcatContext::openf_with_whitelist(
                &format!("concatf:mem:{}", hex(list.as_bytes())),
                AVIO_FLAG_READ,
                Some("concatf,mem,failingsize"),
                None,
                &reg
            )
            .unwrap_err(),
            AVERROR_ENOSYS
        );
        // total_size overflow -> INVALIDDATA
        let reg = registry_with(&HUGE_SIZE_PROTOCOL);
        let list = "hugesize:x\nhugesize:y";
        assert_eq!(
            ConcatContext::openf_with_whitelist(
                &format!("concatf:mem:{}", hex(list.as_bytes())),
                AVIO_FLAG_READ,
                Some("concatf,mem,hugesize"),
                None,
                &reg
            )
            .unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // close error -> -1
        let reg = registry_with(&FAILING_CLOSE_PROTOCOL);
        let list = "failingclose:x";
        let mut ctx = ConcatContext::openf_with_whitelist(
            &format!("concatf:mem:{}", hex(list.as_bytes())),
            AVIO_FLAG_READ,
            Some("concatf,mem,failingclose"),
            None,
            &reg,
        )
        .unwrap();
        assert_eq!(concat_close(&mut ctx), -1);
    }

    // ------------------------------------------------------------------
    // AvioRead adapter
    // ------------------------------------------------------------------

    #[test]
    fn avio_read_adapter() {
        let mut ctx = open(&three_node_url()).unwrap();
        assert_eq!(ctx.avio_size(), 9);
        assert!(!ctx.avio_eof());
        let data = read_all(&mut ctx).unwrap();
        assert_eq!(data, b"AAABBBBCC");
        assert!(ctx.avio_eof());
        assert_eq!(ctx.avio_tell(), 9);
        // a successful seek clears the EOF flag
        ctx.avio_seek(0, SEEK_SET).unwrap();
        assert!(!ctx.avio_eof());
        assert_eq!(ctx.avio_tell(), 0);
        let data = read_all(&mut ctx).unwrap();
        assert_eq!(data, b"AAABBBBCC");
        // avio_read_line
        let mut ctx = open(&format!("concat:{}", mem_url(b"line1\nline2\nrest"))).unwrap();
        let mut line = [0u8; 32];
        let n = ctx.avio_read_line(&mut line).unwrap();
        assert_eq!(&line[..n], b"line1\n");
        let n = ctx.avio_read_line(&mut line).unwrap();
        assert_eq!(&line[..n], b"line2\n");
        let n = ctx.avio_read_line(&mut line).unwrap();
        assert_eq!(&line[..n], b"rest");
        // avio_seek error mapping
        let mut ctx = open(&three_node_url()).unwrap();
        assert_eq!(ctx.avio_seek(-1, SEEK_SET), Err(AVERROR_EINVAL));
        // avio_read on an empty buffer is a no-op
        let mut empty: [u8; 0] = [];
        assert_eq!(ctx.avio_read(&mut empty), Ok(0));
    }
}
