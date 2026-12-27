//! `libavformat/crypto.c` — the `crypto` URL protocol (AES-128-CBC with
//! PKCS#7 padding), FFmpeg release/9.1.
//!
//! The protocol wraps a nested URL (`crypto+<nested>` or `crypto:<nested>`)
//! and transparently encrypts (write) or decrypts (read) its byte stream
//! with AES-128-CBC. It is the protocol behind HLS AES-128 segments and
//! `ffmpeg -decryption_key ... -i crypto+file:...`.
//!
//! Ported literally:
//! - `CryptoContext` -> [`CryptoContext`] (all C fields; `outptr` is an
//!   index into `outbuffer`, `hd` a `RefCell<Option<URLContext>>`);
//! - `set_aes_arg()` -> [`set_aes_arg`];
//! - `crypto_open2()` -> [`crypto_open2`] / [`CryptoContext::open2`];
//! - `crypto_read()` -> [`crypto_read`] / [`CryptoContext::read`];
//! - `crypto_seek()` -> [`crypto_seek`] / [`CryptoContext::seek`];
//! - `crypto_write()` -> [`crypto_write`] / [`CryptoContext::write`];
//! - `crypto_close()` -> [`crypto_close`] / [`CryptoContext::close`];
//! - `crypto_options[]` + `crypto_class` -> [`crypto_option_class`] and
//!   [`apply_crypto_options`] (the `av_opt_set_dict(priv_data, options)` of
//!   `url_open_whitelist()` in `libavformat/avio.c`, called by
//!   `ffurl_open_whitelist()` before `url_open2`).
//!
//! # Rust model
//!
//! * `URLContext` private data in `rustmpeg-format-core` is the closed
//!   `URLPrivData` enum (no `CryptoContext` variant), so the protocol cannot
//!   be plugged into `url::UrlProtocolRegistry` and is not exposed as a
//!   `URLProtocol` table entry (the same limit documented by
//!   `rustmpeg-format-core::data_uri` and `rustmpeg-formats-subs`'
//!   `subfile`). The protocol state lives in [`CryptoContext`], whose
//!   nested stream is a real `rustmpeg-format-core` [`URLContext`] opened
//!   through `ffurl_open_whitelist()`; it implements [`AvioRead`] so it can
//!   be fed directly to every demuxer in this workspace.
//! * `CryptoContext.hd` is a `RefCell<Option<URLContext>>` because
//!   [`AvioRead::avio_size`] takes `&self` while the C `ffurl_seek` call
//!   needs `&mut URLContext` (same pattern as `subfile`).
//! * The C `URLContext *h` is flattened: the fields the protocol reads
//!   through `h` (`protocol_whitelist`/`protocol_blacklist`) are explicit
//!   arguments of [`crypto_open2`], and `h->is_streamed` is modelled by
//!   [`CryptoContext::is_streamed`].
//!
//! # Upstream quirks preserved (bit-exact, do not "fix")
//!
//! * **`SEEK_END` is inverted**: `pos = newpos - pos` (file size *minus*
//!   the offset), so `seek(16, SEEK_END)` lands 16 bytes *before* EOF and
//!   `seek(-16, SEEK_END)` lands 16 bytes *after* it. This is the release/9.1
//!   code as written.
//! * **PKCS#7 padding is not validated**: the last decrypted byte is used
//!   as the padding length directly (`c->outdata -= padding`), so a
//!   corrupted/garbage tail can make `outdata` negative (the next read then
//!   returns `AVERROR_EOF`). No padding-byte range check exists upstream.
//! * The last ciphertext block is always retained until EOF is known
//!   (`blocks--` when not at EOF), because it may carry the PKCS#7 padding.
//! * `crypto_open2()`'s encryption-key branch has a doubled
//!   `if ((ret = ...)) < 0) if (ret < 0) goto err;` — harmless, kept.
//!
//! # Documented deviations / limits
//!
//! * `av_log()` diagnostics are not emitted (this crate has no log context).
//! * The `AVIOInterruptCB` and the leftover `AVDictionary` options are not
//!   propagated to the nested protocol: `rustmpeg-format-core`'s
//!   `ffurl_open_whitelist()` takes neither (the whitelist/blacklist are
//!   propagated explicitly).
//! * `av_aes_alloc()`/`av_memdup()` never fail here (Rust aborts on OOM),
//!   so the C `AVERROR(ENOMEM)` paths are unreachable.
//! * A `CryptoContext` must not be reused after [`CryptoContext::close`]
//!   (C frees the whole `URLContext`; here `write_buf_size` is left stale
//!   like C's `av_freep`, which would trip `av_fast_malloc`'s assert).
//! * `AVERROR(ESPIPE)` (29) is defined locally: `rustmpeg-format-core`'s
//!   errno table does not carry it.
//! * `crypto_read`/`crypto_write`/`crypto_close` panic (instead of
//!   segfaulting like C) if called without a matching successful open.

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
    clippy::missing_fields_in_debug
)]

use std::cell::RefCell;
use std::fmt;

use rustmpeg_format_core::avio::{
    AVIO_FLAG_READ, AVIO_FLAG_WRITE, AVSEEK_FORCE, AVSEEK_SIZE, AvioRead,
};
use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_END, SEEK_SET};
use rustmpeg_format_core::url::{
    URLContext, UrlProtocolRegistry, ffurl_closep, ffurl_open_whitelist, ffurl_read2,
    ffurl_seek2, ffurl_write2,
};
use rustmpeg_util::aes::{AVAES, av_aes_alloc, av_aes_crypt, av_aes_init};
use rustmpeg_util::avstring::av_strstart;
use rustmpeg_util::error::{AVERROR_EOF, averror};
use rustmpeg_util::mem::{av_fast_malloc, av_freep};
use rustmpeg_util::opt::{
    AVClass, AVOption, AVOptionType, AV_OPT_ALLOW_NULL, AV_OPT_FLAG_DECODING_PARAM,
    AV_OPT_FLAG_ENCODING_PARAM, AVDictionary, OptDefaultValue, OptObject, av_opt_get,
    av_opt_set_dict,
};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(ESPIPE)` (ESPIPE is not in rustmpeg-format-core's errno table).
const AVERROR_ESPIPE: i32 = averror(29);

/// `MAX_BUFFER_BLOCKS`: encourage reads of 4096 bytes - 1 block is always
/// retained.
pub const MAX_BUFFER_BLOCKS: usize = 257;
/// `BLOCKSIZE`: AES block size.
pub const BLOCKSIZE: usize = 16;

/// `CryptoContext` (C struct). The AVOption-settable key/IV fields are
/// public; the byte buffers and stream state are private.
///
/// Invariant (as in C, where the length is the `AV_OPT_TYPE_BINARY` length
/// field): `keylen == key.len()`, `ivlen == iv.len()`, and likewise for the
/// `decrypt_*`/`encrypt_*` pairs. Use the setters (or
/// [`apply_crypto_options`]) to keep it.
pub struct CryptoContext {
    /// `URLContext *hd`: the nested protocol context (None once closed).
    hd: RefCell<Option<URLContext>>,
    /// `uint8_t inbuffer[BLOCKSIZE*MAX_BUFFER_BLOCKS]`.
    inbuffer: [u8; BLOCKSIZE * MAX_BUFFER_BLOCKS],
    /// `uint8_t outbuffer[BLOCKSIZE*MAX_BUFFER_BLOCKS]`.
    outbuffer: [u8; BLOCKSIZE * MAX_BUFFER_BLOCKS],
    /// `uint8_t *outptr`: read cursor into `outbuffer` (C pointer, here an
    /// index).
    outptr: usize,
    /// `int indata`.
    indata: i32,
    /// `int indata_used`.
    indata_used: i32,
    /// `int outdata`.
    outdata: i32,
    /// `int64_t position`: position in file - used in seek.
    position: i64,
    /// `int flags`.
    flags: i32,
    /// `int eof`.
    eof: i32,
    /// `uint8_t *key` / `int keylen` (AVOption `key`).
    pub key: Vec<u8>,
    /// `int keylen`.
    pub keylen: i32,
    /// `uint8_t *iv` / `int ivlen` (AVOption `iv`).
    pub iv: Vec<u8>,
    /// `int ivlen`.
    pub ivlen: i32,
    /// `uint8_t *decrypt_key` / `int decrypt_keylen` (AVOption
    /// `decryption_key`).
    pub decrypt_key: Vec<u8>,
    /// `int decrypt_keylen`.
    pub decrypt_keylen: i32,
    /// `uint8_t *decrypt_iv` / `int decrypt_ivlen` (AVOption
    /// `decryption_iv`).
    pub decrypt_iv: Vec<u8>,
    /// `int decrypt_ivlen`.
    pub decrypt_ivlen: i32,
    /// `uint8_t *encrypt_key` / `int encrypt_keylen` (AVOption
    /// `encryption_key`).
    pub encrypt_key: Vec<u8>,
    /// `int encrypt_keylen`.
    pub encrypt_keylen: i32,
    /// `uint8_t *encrypt_iv` / `int encrypt_ivlen` (AVOption
    /// `encryption_iv`).
    pub encrypt_iv: Vec<u8>,
    /// `int encrypt_ivlen`.
    pub encrypt_ivlen: i32,
    /// `struct AVAES *aes_decrypt` (None when unset/closed).
    aes_decrypt: Option<Box<AVAES>>,
    /// `struct AVAES *aes_encrypt`.
    aes_encrypt: Option<Box<AVAES>>,
    /// `uint8_t *write_buf` (av_fast_malloc'd; None when unset/closed).
    write_buf: Option<Vec<u8>>,
    /// `unsigned int write_buf_size`.
    write_buf_size: u32,
    /// `uint8_t pad[BLOCKSIZE]`.
    pad: [u8; BLOCKSIZE],
    /// `int pad_len`.
    pad_len: i32,
}

impl Default for CryptoContext {
    /// A zeroed context, like C's `av_mallocz(priv_data_size)`.
    fn default() -> Self {
        Self {
            hd: RefCell::new(None),
            inbuffer: [0u8; BLOCKSIZE * MAX_BUFFER_BLOCKS],
            outbuffer: [0u8; BLOCKSIZE * MAX_BUFFER_BLOCKS],
            outptr: 0,
            indata: 0,
            indata_used: 0,
            outdata: 0,
            position: 0,
            flags: 0,
            eof: 0,
            key: Vec::new(),
            keylen: 0,
            iv: Vec::new(),
            ivlen: 0,
            decrypt_key: Vec::new(),
            decrypt_keylen: 0,
            decrypt_iv: Vec::new(),
            decrypt_ivlen: 0,
            encrypt_key: Vec::new(),
            encrypt_keylen: 0,
            encrypt_iv: Vec::new(),
            encrypt_ivlen: 0,
            aes_decrypt: None,
            aes_encrypt: None,
            write_buf: None,
            write_buf_size: 0,
            pad: [0u8; BLOCKSIZE],
            pad_len: 0,
        }
    }
}

impl fmt::Debug for CryptoContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The 4 KiB buffers are omitted from the debug output.
        f.debug_struct("CryptoContext")
            .field("flags", &self.flags)
            .field("position", &self.position)
            .field("indata", &self.indata)
            .field("indata_used", &self.indata_used)
            .field("outdata", &self.outdata)
            .field("eof", &self.eof)
            .field("pad_len", &self.pad_len)
            .field("keylen", &self.keylen)
            .field("ivlen", &self.ivlen)
            .field("decrypt_keylen", &self.decrypt_keylen)
            .field("decrypt_ivlen", &self.decrypt_ivlen)
            .field("encrypt_keylen", &self.encrypt_keylen)
            .field("encrypt_ivlen", &self.encrypt_ivlen)
            .field("aes_decrypt", &self.aes_decrypt.is_some())
            .field("aes_encrypt", &self.aes_encrypt.is_some())
            .finish()
    }
}

impl CryptoContext {
    /// A zeroed context (C `av_mallocz(priv_data_size)`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `h->is_streamed` after a successful open: the nested context's flag
    /// for reads (C only assigns it when true), always `true` for writes
    /// ("for write, we must be streamed - linear write only for crypto
    /// aes-128-cbc").
    #[must_use]
    pub fn is_streamed(&self) -> bool {
        if self.flags & AVIO_FLAG_WRITE != 0 {
            true
        } else {
            self.hd
                .borrow()
                .as_ref()
                .map_or(false, |h| h.is_streamed)
        }
    }

    /// `c->position`: the decrypted-stream position (seek/read bookkeeping).
    #[must_use]
    pub fn position(&self) -> i64 {
        self.position
    }

    /// `c->eof`: set once a nested read signalled end of file.
    #[must_use]
    pub fn eof(&self) -> bool {
        self.eof != 0
    }

    /// Set the generic `key` option (both directions).
    pub fn set_key(&mut self, key: &[u8]) {
        self.key = key.to_vec();
        self.keylen = key.len() as i32;
    }

    /// Set the generic `iv` option (both directions).
    pub fn set_iv(&mut self, iv: &[u8]) {
        self.iv = iv.to_vec();
        self.ivlen = iv.len() as i32;
    }

    /// Set the `decryption_key` option.
    pub fn set_decrypt_key(&mut self, key: &[u8]) {
        self.decrypt_key = key.to_vec();
        self.decrypt_keylen = key.len() as i32;
    }

    /// Set the `decryption_iv` option.
    pub fn set_decrypt_iv(&mut self, iv: &[u8]) {
        self.decrypt_iv = iv.to_vec();
        self.decrypt_ivlen = iv.len() as i32;
    }

    /// Set the `encryption_key` option.
    pub fn set_encrypt_key(&mut self, key: &[u8]) {
        self.encrypt_key = key.to_vec();
        self.encrypt_keylen = key.len() as i32;
    }

    /// Set the `encryption_iv` option.
    pub fn set_encrypt_iv(&mut self, iv: &[u8]) {
        self.encrypt_iv = iv.to_vec();
        self.encrypt_ivlen = iv.len() as i32;
    }

    /// `crypto_open2()` with the generic `key`/`iv` options already set on
    /// `self` (see [`CryptoContext::set_key`]).
    ///
    /// `whitelist`/`blacklist` are the parent `URLContext`'s protocol
    /// whitelist/blacklist, forwarded to the nested `ffurl_open_whitelist()`
    /// exactly like C's `h->protocol_whitelist`/`h->protocol_blacklist`.
    pub fn open2(
        &mut self,
        uri: &str,
        flags: i32,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
        registry: &UrlProtocolRegistry,
    ) -> i32 {
        crypto_open2(self, uri, flags, whitelist, blacklist, registry)
    }

    /// Convenience wrapper: apply `options` (the C `av_opt_set_dict` of
    /// `url_alloc_for_protocol()`) then open. Unknown keys are left in
    /// `options` (C forwards them to the nested protocol; not modelled).
    ///
    /// # Errors
    ///
    /// Returns the negative `AVERROR` from [`apply_crypto_options`]
    /// (malformed hex) or [`crypto_open2`] (missing/wrong-sized key or IV,
    /// unsupported URL, nested open failure).
    pub fn open(
        url: &str,
        flags: i32,
        options: &mut Option<AVDictionary>,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        Self::open_with_whitelist(url, flags, options, None, None, registry)
    }

    /// [`CryptoContext::open`] with explicit parent whitelist/blacklist.
    ///
    /// # Errors
    ///
    /// Same as [`CryptoContext::open`]; the whitelist/blacklist are
    /// forwarded to the nested `ffurl_open_whitelist()`.
    pub fn open_with_whitelist(
        url: &str,
        flags: i32,
        options: &mut Option<AVDictionary>,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        let mut c = Self::new();
        let ret = apply_crypto_options(&mut c, options);
        if ret < 0 {
            return Err(ret);
        }
        let ret = crypto_open2(&mut c, url, flags, whitelist, blacklist, registry);
        if ret < 0 {
            Err(ret)
        } else {
            Ok(c)
        }
    }

    /// `crypto_read()`: read up to `buf.len()` decrypted bytes.
    /// Returns `AVERROR_EOF` when the stream is exhausted.
    pub fn read(&mut self, buf: &mut [u8]) -> i32 {
        crypto_read(self, buf)
    }

    /// `crypto_seek()`: seek in the decrypted stream.
    pub fn seek(&mut self, pos: i64, whence: i32) -> i64 {
        crypto_seek(self, pos, whence)
    }

    /// `crypto_write()`: encrypt and write `buf` (buffering a partial block
    /// in `pad` until more data or [`CryptoContext::close`]).
    pub fn write(&mut self, buf: &[u8]) -> i32 {
        crypto_write(self, buf)
    }

    /// `crypto_close()`: flush the final PKCS#7-padded block (write mode)
    /// and close the nested context.
    pub fn close(&mut self) -> i32 {
        crypto_close(self)
    }
}

/// `set_aes_arg()`: validate/copy one AES key or IV argument.
///
/// `buf`/`buf_len` are the direction-specific option (`decrypt_key` etc.);
/// `default_buf`/`default_buf_len` the generic fallback (`key`/`iv`).
/// Returns 0 on success, `AVERROR(EINVAL)` when the argument is missing
/// ("`%s not set`") or not exactly [`BLOCKSIZE`] bytes ("`invalid %s size`"),
/// `AVERROR(ENOMEM)` if the copy fails (unreachable in Rust).
#[allow(unused_variables)] // `desc` is only used by the (unemitted) av_log
fn set_aes_arg(
    buf: &mut Vec<u8>,
    buf_len: &mut i32,
    default_buf: &[u8],
    default_buf_len: i32,
    desc: &str,
) -> i32 {
    if *buf_len == 0 {
        if default_buf_len == 0 {
            // av_log(h, AV_LOG_ERROR, "%s not set\n", desc);
            return AVERROR_EINVAL;
        } else if default_buf_len != BLOCKSIZE as i32 {
            // av_log(h, AV_LOG_ERROR,
            //        "invalid %s size (%d bytes, block size is %d)\n",
            //        desc, default_buf_len, BLOCKSIZE);
            return AVERROR_EINVAL;
        }
        // *buf = av_memdup(default_buf, default_buf_len);
        *buf = default_buf.to_vec();
        *buf_len = default_buf_len;
    } else if *buf_len != BLOCKSIZE as i32 {
        // av_log(h, AV_LOG_ERROR,
        //        "invalid %s size (%d bytes, block size is %d)\n",
        //        desc, *buf_len, BLOCKSIZE);
        return AVERROR_EINVAL;
    }
    0
}

/// `crypto_open2()`: the protocol open callback.
///
/// Accepts `crypto+<nested>` or `crypto:<nested>`, resolves the AES
/// arguments (direction-specific options fall back to `key`/`iv`), opens the
/// nested URL and initialises the AES contexts. Returns 0 or a negative
/// `AVERROR`.
pub fn crypto_open2(
    c: &mut CryptoContext,
    uri: &str,
    flags: i32,
    whitelist: Option<&str>,
    blacklist: Option<&str>,
    registry: &UrlProtocolRegistry,
) -> i32 {
    let mut ret: i32 = 0;
    c.flags = flags;

    // if (!av_strstart(uri, "crypto+", &nested_url) &&
    //     !av_strstart(uri, "crypto:", &nested_url)) {
    let nested_url = if let Some(n) = av_strstart(uri, "crypto+") {
        &uri[n..]
    } else if let Some(n) = av_strstart(uri, "crypto:") {
        &uri[n..]
    } else {
        // av_log(h, AV_LOG_ERROR, "Unsupported url %s\n", uri);
        return AVERROR_EINVAL;
    };

    if flags & AVIO_FLAG_READ != 0 {
        ret = set_aes_arg(
            &mut c.decrypt_key,
            &mut c.decrypt_keylen,
            &c.key,
            c.keylen,
            "decryption key",
        );
        if ret < 0 {
            return ret;
        }
        ret = set_aes_arg(
            &mut c.decrypt_iv,
            &mut c.decrypt_ivlen,
            &c.iv,
            c.ivlen,
            "decryption IV",
        );
        if ret < 0 {
            return ret;
        }
    }

    if flags & AVIO_FLAG_WRITE != 0 {
        // C: if ((ret = set_aes_arg(...)) < 0) if (ret < 0) goto err;
        ret = set_aes_arg(
            &mut c.encrypt_key,
            &mut c.encrypt_keylen,
            &c.key,
            c.keylen,
            "encryption key",
        );
        if ret < 0 {
            return ret;
        }
        ret = set_aes_arg(
            &mut c.encrypt_iv,
            &mut c.encrypt_ivlen,
            &c.iv,
            c.ivlen,
            "encryption IV",
        );
        if ret < 0 {
            return ret;
        }
    }

    // ffurl_open_whitelist(&c->hd, nested_url, flags, &h->interrupt_callback,
    //                      options, h->protocol_whitelist,
    //                      h->protocol_blacklist, h)
    let hd = match ffurl_open_whitelist(nested_url, flags, whitelist, blacklist, registry) {
        Ok(h) => h,
        Err(e) => {
            // av_log(h, AV_LOG_ERROR, "Unable to open resource: %s\n", nested_url);
            return e;
        }
    };
    *c.hd.borrow_mut() = Some(hd);

    if flags & AVIO_FLAG_READ != 0 {
        // c->aes_decrypt = av_aes_alloc(); (never NULL in Rust)
        let mut aes = Box::new(av_aes_alloc());
        ret = av_aes_init(&mut aes, &c.decrypt_key, (BLOCKSIZE * 8) as i32, 1);
        if ret < 0 {
            return ret;
        }
        c.aes_decrypt = Some(aes);
        // if (c->hd->is_streamed) h->is_streamed = c->hd->is_streamed;
        // (modelled by CryptoContext::is_streamed)
    }

    if flags & AVIO_FLAG_WRITE != 0 {
        // c->aes_encrypt = av_aes_alloc(); (never NULL in Rust)
        let mut aes = Box::new(av_aes_alloc());
        ret = av_aes_init(&mut aes, &c.encrypt_key, (BLOCKSIZE * 8) as i32, 0);
        if ret < 0 {
            return ret;
        }
        c.aes_encrypt = Some(aes);
        // for write, we must be streamed
        // - linear write only for crypto aes-128-cbc
        // (h->is_streamed = 1; modelled by CryptoContext::is_streamed)
    }

    ret
}

/// `crypto_read()`: the protocol read callback.
///
/// Decrypts CBC blocks into `outbuffer` and copies them out. The last
/// ciphertext block is retained until EOF so its PKCS#7 padding can be
/// stripped (`c->outdata -= padding`, unvalidated — see module docs).
pub fn crypto_read(c: &mut CryptoContext, buf: &mut [u8]) -> i32 {
    let CryptoContext {
        hd,
        inbuffer,
        outbuffer,
        outptr,
        indata,
        indata_used,
        outdata,
        position,
        eof,
        aes_decrypt,
        decrypt_iv,
        ..
    } = c;
    let mut size = buf.len();
    // retry:
    loop {
        if *outdata > 0 {
            size = size.min(*outdata as usize);
            // memcpy(buf, c->outptr, size);
            buf[..size].copy_from_slice(&outbuffer[*outptr..*outptr + size]);
            *outptr += size;
            *outdata -= size as i32;
            *position += size as i64;
            return size as i32;
        }
        // We avoid using the last block until we've found EOF, since we'll
        // remove PKCS7 padding at the end. So make sure we've got at least
        // 2 blocks, so we can decrypt at least one.
        while *indata - *indata_used < 2 * BLOCKSIZE as i32 {
            // int n = ffurl_read(c->hd, c->inbuffer + c->indata,
            //                    sizeof(c->inbuffer) - c->indata);
            let n = match hd.borrow_mut().as_mut() {
                Some(h) => ffurl_read2(h, &mut inbuffer[*indata as usize..]),
                None => AVERROR_EINVAL,
            };
            if n <= 0 {
                *eof = 1;
                break;
            }
            *indata += n;
        }
        let mut blocks = (*indata - *indata_used) / BLOCKSIZE as i32;
        if blocks == 0 {
            return AVERROR_EOF;
        }
        if *eof == 0 {
            blocks -= 1;
        }
        // av_aes_crypt(c->aes_decrypt, c->outbuffer,
        //              c->inbuffer + c->indata_used, blocks,
        //              c->decrypt_iv, 1);
        {
            let n = blocks as usize * BLOCKSIZE;
            let used = *indata_used as usize;
            let aes = aes_decrypt
                .as_deref_mut()
                .expect("crypto_read: aes_decrypt not initialised");
            let iv = &mut decrypt_iv[..];
            av_aes_crypt(
                aes,
                &mut outbuffer[..n],
                &inbuffer[used..used + n],
                blocks as usize,
                Some(iv),
                true,
            );
        }
        *outdata = BLOCKSIZE as i32 * blocks;
        *outptr = 0;
        *indata_used += BLOCKSIZE as i32 * blocks;
        if *indata_used >= (BLOCKSIZE * MAX_BUFFER_BLOCKS / 2) as i32 {
            // memmove(c->inbuffer, c->inbuffer + c->indata_used,
            //         c->indata - c->indata_used);
            let used = *indata_used as usize;
            let len = *indata as usize;
            inbuffer.copy_within(used..len, 0);
            *indata -= *indata_used;
            *indata_used = 0;
        }
        if *eof != 0 {
            // Remove PKCS7 padding at the end (unvalidated, see module docs).
            let padding = outbuffer[(*outdata - 1) as usize];
            *outdata -= padding as i32;
        }
        // goto retry;
    }
}

/// `crypto_seek()`: the protocol seek callback.
///
/// Rebuilds the CBC IV for the block containing `pos` by seeking the nested
/// stream one block back and discard-reading (the decrypted bytes are
/// wrong by design — only the IV side effect matters). See module docs for
/// the inverted `SEEK_END` quirk.
pub fn crypto_seek(c: &mut CryptoContext, pos: i64, whence: i32) -> i64 {
    if c.flags & AVIO_FLAG_WRITE != 0 {
        // av_log(h, AV_LOG_ERROR, "Crypto: seek not supported for write\r\n");
        /* seems the most appropriate error to return */
        return i64::from(AVERROR_ESPIPE);
    }

    // reset eof, else we won't read it correctly if we already hit eof.
    c.eof = 0;

    let mut pos = pos;
    let newpos;
    match whence {
        SEEK_SET => {}
        SEEK_CUR => {
            pos = pos.wrapping_add(c.position);
        }
        SEEK_END => {
            newpos = match c.hd.borrow_mut().as_mut() {
                Some(h) => ffurl_seek2(h, pos, AVSEEK_SIZE),
                None => i64::from(AVERROR_EINVAL),
            };
            if newpos < 0 {
                // av_log(h, AV_LOG_ERROR,
                //   "Crypto: seek_end - can't get file size (pos=%"PRId64")\r\n", pos);
                return newpos;
            }
            // Upstream quirk: size MINUS the offset (see module docs).
            pos = newpos.wrapping_sub(pos);
        }
        AVSEEK_SIZE => {
            return match c.hd.borrow_mut().as_mut() {
                Some(h) => ffurl_seek2(h, pos, AVSEEK_SIZE),
                None => i64::from(AVERROR_EINVAL),
            };
        }
        _ => {
            // av_log(h, AV_LOG_ERROR,
            //   "Crypto: no support for seek where 'whence' is %d\r\n", whence);
            return i64::from(AVERROR_EINVAL);
        }
    }

    c.outdata = 0;
    c.indata = 0;
    c.indata_used = 0;
    c.outptr = 0;

    // identify the block containing the IV for the
    // next block we will decrypt
    let block = pos / BLOCKSIZE as i64;
    if block == 0 {
        // restore the iv to the seed one - this is the iv for the FIRST block
        let ivlen = c.ivlen as usize;
        c.decrypt_iv[..ivlen].copy_from_slice(&c.iv[..ivlen]);
        c.position = 0;
    } else {
        // else, go back one block - we will get av_aes_crypt to read this
        // block which it will then store use as the iv.
        // note that the DECRYPTED result will not be correct, but will be
        // discarded
        let block = block.wrapping_sub(1);
        c.position = block.wrapping_mul(BLOCKSIZE as i64);
    }

    let newpos = match c.hd.borrow_mut().as_mut() {
        Some(h) => ffurl_seek2(h, c.position, SEEK_SET),
        None => i64::from(AVERROR_EINVAL),
    };
    if newpos < 0 {
        // av_log(h, AV_LOG_ERROR,
        //   "Crypto: nested protocol no support for seek or seek failed\n");
        return newpos;
    }

    // read and discard from here up to required position
    // (which will set the iv correctly to it).
    if pos.wrapping_sub(c.position) != 0 {
        // uint8_t buff[BLOCKSIZE*2]; // maximum size of pos-c->position
        let mut buff = [0u8; BLOCKSIZE * 2];
        let mut len = pos.wrapping_sub(c.position);
        // C: int res; (uninitialised; only read inside the loop and the
        // unemitted av_log).
        let mut res: i32;

        while len > 0 {
            // note: this may not return all the bytes first time
            res = crypto_read(c, &mut buff[..len as usize]);
            if res < 0 {
                break;
            }
            len = len.wrapping_sub(res as i64);
        }

        // if we did not get all the bytes
        if len != 0 {
            // av_log(h, AV_LOG_ERROR,
            //   "Crypto: discard read did not get all the bytes (%d remain) - read returned (%d)-%s\n",
            //   len, res, av_err2str(res));
            return i64::from(AVERROR_EINVAL);
        }
    }

    c.position
}

/// `crypto_write()`: the protocol write callback.
///
/// Encrypts whole blocks immediately; a trailing partial block is kept in
/// `pad` until more data arrives or [`crypto_close`] flushes it.
pub fn crypto_write(c: &mut CryptoContext, buf: &[u8]) -> i32 {
    let CryptoContext {
        hd,
        write_buf,
        write_buf_size,
        pad,
        pad_len,
        aes_encrypt,
        encrypt_iv,
        ..
    } = c;
    let size = buf.len();
    let total_size = size + *pad_len as usize;
    // C reuses the name `pad_len` for the new value; keep the destructured
    // `pad_len` binding as the old c->pad_len and rename the local.
    let new_pad_len = total_size % BLOCKSIZE;
    let out_size = total_size - new_pad_len;
    let mut blocks = out_size / BLOCKSIZE;

    if out_size != 0 {
        // av_fast_malloc(&c->write_buf, &c->write_buf_size, out_size);
        av_fast_malloc(write_buf, write_buf_size, out_size);

        if write_buf.is_none() {
            return AVERROR_ENOMEM;
        }

        if *pad_len != 0 {
            // memcpy(&c->pad[c->pad_len], buf, BLOCKSIZE - c->pad_len);
            let old_pad = *pad_len as usize;
            pad[old_pad..].copy_from_slice(&buf[..BLOCKSIZE - old_pad]);
            // av_aes_crypt(c->aes_encrypt, c->write_buf, c->pad, 1,
            //              c->encrypt_iv, 0);
            {
                let aes = aes_encrypt
                    .as_deref_mut()
                    .expect("crypto_write: aes_encrypt not initialised");
                let iv = &mut encrypt_iv[..];
                let wb = write_buf.as_mut().unwrap();
                av_aes_crypt(aes, &mut wb[..BLOCKSIZE], &pad[..], 1, Some(iv), false);
            }
            blocks -= 1;
        }

        // av_aes_crypt(c->aes_encrypt,
        //                &c->write_buf[c->pad_len ? BLOCKSIZE : 0],
        //                &buf[c->pad_len ? BLOCKSIZE - c->pad_len : 0],
        //                blocks, c->encrypt_iv, 0);
        {
            let old_pad = *pad_len as usize;
            let dst_off = if old_pad != 0 { BLOCKSIZE } else { 0 };
            let src_off = if old_pad != 0 { BLOCKSIZE - old_pad } else { 0 };
            let n = blocks * BLOCKSIZE;
            let aes = aes_encrypt
                .as_deref_mut()
                .expect("crypto_write: aes_encrypt not initialised");
            let iv = &mut encrypt_iv[..];
            let wb = write_buf.as_mut().unwrap();
            av_aes_crypt(
                aes,
                &mut wb[dst_off..dst_off + n],
                &buf[src_off..src_off + n],
                blocks,
                Some(iv),
                false,
            );
        }

        // ret = ffurl_write(c->hd, c->write_buf, out_size);
        let wb = write_buf.as_mut().unwrap();
        let ret = match hd.borrow_mut().as_mut() {
            Some(h) => ffurl_write2(h, &wb[..out_size]),
            None => AVERROR_EINVAL,
        };
        if ret < 0 {
            return ret;
        }

        // memcpy(c->pad, &buf[size - pad_len], pad_len);
        pad[..new_pad_len].copy_from_slice(&buf[size - new_pad_len..]);
    } else {
        // memcpy(&c->pad[c->pad_len], buf, size);
        let old_pad = *pad_len as usize;
        pad[old_pad..old_pad + size].copy_from_slice(buf);
    }

    *pad_len = new_pad_len as i32;

    size as i32
}

/// `crypto_close()`: the protocol close callback.
///
/// In write mode, pads `pad` with PKCS#7 (`pad = BLOCKSIZE - pad_len` bytes
/// of value `pad`), encrypts and writes the final block, then closes the
/// nested context and frees the AES contexts / write buffer.
pub fn crypto_close(c: &mut CryptoContext) -> i32 {
    let mut ret: i32 = 0;

    if c.aes_encrypt.is_some() {
        let mut out_buf = [0u8; BLOCKSIZE];
        let pad = BLOCKSIZE as i32 - c.pad_len;

        // memset(&c->pad[c->pad_len], pad, pad);
        let pad_len = c.pad_len as usize;
        c.pad[pad_len..].fill(pad as u8);
        // av_aes_crypt(c->aes_encrypt, out_buf, c->pad, 1, c->encrypt_iv, 0);
        {
            let aes = c
                .aes_encrypt
                .as_deref_mut()
                .expect("crypto_close: aes_encrypt not initialised");
            let iv = &mut c.encrypt_iv[..];
            av_aes_crypt(aes, &mut out_buf, &c.pad, 1, Some(iv), false);
        }
        ret = match c.hd.borrow_mut().as_mut() {
            Some(h) => ffurl_write2(h, &out_buf),
            None => AVERROR_EINVAL,
        };
    }

    // ffurl_closep(&c->hd);
    let mut hd = c.hd.borrow_mut();
    let _ = ffurl_closep(&mut hd);
    // av_freep(&c->aes_decrypt); av_freep(&c->aes_encrypt);
    // av_freep(&c->write_buf);
    c.aes_decrypt = None;
    c.aes_encrypt = None;
    av_freep(&mut c.write_buf);
    ret
}

// ---------------------------------------------------------------------------
// AVOption layer (crypto_options[] / crypto_class)
// ---------------------------------------------------------------------------

// Offsets of the binary option fields in the `OptObject` storage used by
// [`crypto_option_class`]. The C `OFFSET(x)` macros are real struct offsets;
// the Rust `OptObject` keeps pointer-typed (binary) fields in a side map
// keyed by these synthetic, self-consistent offsets (the same approach as
// `rustmpeg-formats-subs`' `subfile` option class). They start at 8, not 0:
// the Rust `av_opt_get()` rejects options whose offset is 0 (it treats them
// as named constants), so the first field must not sit at offset 0.
const OFFSET_KEY: usize = 8;
const OFFSET_IV: usize = 16;
const OFFSET_DECRYPT_KEY: usize = 24;
const OFFSET_DECRYPT_IV: usize = 32;
const OFFSET_ENCRYPT_KEY: usize = 40;
const OFFSET_ENCRYPT_IV: usize = 48;

/// `crypto_options[]` + `crypto_class`: the protocol private options.
///
/// All six are `AV_OPT_TYPE_BINARY` (hex-string values, as everywhere in
/// FFmpeg's AVOption layer). `key`/`iv` are the generic aliases usable for
/// both directions (`AV_OPT_FLAG_DECODING_PARAM | AV_OPT_FLAG_ENCODING_PARAM`);
/// `decryption_*` are decoding-only and `encryption_*` encoding-only.
#[must_use]
pub fn crypto_option_class() -> AVClass {
    AVClass::with_options(
        "crypto",
        vec![
            AVOption::new(
                "key",
                "AES encryption/decryption key",
                OFFSET_KEY,
                AVOptionType::BINARY,
                OptDefaultValue::Str(None),
            )
            .flags_bits(AV_OPT_FLAG_DECODING_PARAM | AV_OPT_FLAG_ENCODING_PARAM),
            AVOption::new(
                "iv",
                "AES encryption/decryption initialization vector",
                OFFSET_IV,
                AVOptionType::BINARY,
                OptDefaultValue::Str(None),
            )
            .flags_bits(AV_OPT_FLAG_DECODING_PARAM | AV_OPT_FLAG_ENCODING_PARAM),
            AVOption::new(
                "decryption_key",
                "AES decryption key",
                OFFSET_DECRYPT_KEY,
                AVOptionType::BINARY,
                OptDefaultValue::Str(None),
            )
            .flags_bits(AV_OPT_FLAG_DECODING_PARAM),
            AVOption::new(
                "decryption_iv",
                "AES decryption initialization vector",
                OFFSET_DECRYPT_IV,
                AVOptionType::BINARY,
                OptDefaultValue::Str(None),
            )
            .flags_bits(AV_OPT_FLAG_DECODING_PARAM),
            AVOption::new(
                "encryption_key",
                "AES encryption key",
                OFFSET_ENCRYPT_KEY,
                AVOptionType::BINARY,
                OptDefaultValue::Str(None),
            )
            .flags_bits(AV_OPT_FLAG_ENCODING_PARAM),
            AVOption::new(
                "encryption_iv",
                "AES encryption initialization vector",
                OFFSET_ENCRYPT_IV,
                AVOptionType::BINARY,
                OptDefaultValue::Str(None),
            )
            .flags_bits(AV_OPT_FLAG_ENCODING_PARAM),
        ],
    )
}

/// `av_opt_set_dict(priv_data, &options)` from `url_alloc_for_protocol()`:
/// apply the crypto-class options from `options` to `c`.
///
/// Known keys are consumed (hex-decoded into the matching fields); unknown
/// keys are left in `options` — C forwards those to the nested protocol
/// through `ffurl_open_whitelist()`'s options dict, which the Rust URL layer
/// does not model (see module docs). Returns 0, or the `AVERROR` from
/// `av_opt_set_dict` (e.g. `AVERROR(EINVAL)` for malformed hex).
pub fn apply_crypto_options(c: &mut CryptoContext, options: &mut Option<AVDictionary>) -> i32 {
    let mut obj = OptObject::new(std::sync::Arc::new(crypto_option_class()));
    let ret = av_opt_set_dict(&mut obj, options);
    if ret < 0 {
        return ret;
    }
    let fields: [(&str, &mut Vec<u8>, &mut i32); 6] = [
        ("key", &mut c.key, &mut c.keylen),
        ("iv", &mut c.iv, &mut c.ivlen),
        ("decryption_key", &mut c.decrypt_key, &mut c.decrypt_keylen),
        ("decryption_iv", &mut c.decrypt_iv, &mut c.decrypt_ivlen),
        ("encryption_key", &mut c.encrypt_key, &mut c.encrypt_keylen),
        ("encryption_iv", &mut c.encrypt_iv, &mut c.encrypt_ivlen),
    ];
    for (name, dst, dst_len) in fields {
        let mut val = None;
        let ret = av_opt_get(&obj, name, AV_OPT_ALLOW_NULL, &mut val);
        if ret < 0 {
            return ret;
        }
        let bytes = match val {
            Some(s) => match hex_decode(&s) {
                Some(b) => b,
                None => return AVERROR_EINVAL,
            },
            None => Vec::new(),
        };
        *dst_len = bytes.len() as i32;
        *dst = bytes;
    }
    0
}

/// C-string hex decoder (the AVOption binary wire format). Mirrors the
/// private `hex_decode` of `rustmpeg-format-core`'s `mem` protocol.
fn hex_decode(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    if b.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(b.len() / 2);
    for pair in b.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push((hi * 16 + lo) as u8);
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// AvioRead adapter (feed demuxers directly)
// ---------------------------------------------------------------------------

impl AvioRead for CryptoContext {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = crypto_read(self, buf);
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
        let ret = crypto_seek(self, offset, whence & !AVSEEK_FORCE);
        if ret < 0 {
            Err(ret as i32)
        } else {
            Ok(ret)
        }
    }

    fn avio_tell(&mut self) -> i64 {
        self.position
    }

    fn avio_size(&self) -> i64 {
        // C: case AVSEEK_SIZE: return ffurl_seek(c->hd, pos, AVSEEK_SIZE);
        let mut hd = self.hd.borrow_mut();
        match hd.as_mut() {
            Some(h) => ffurl_seek2(h, 0, AVSEEK_SIZE),
            None => i64::from(AVERROR_EINVAL),
        }
    }

    fn avio_eof(&self) -> bool {
        self.eof != 0
    }
}

// ---------------------------------------------------------------------------
// Unit tests (in-module; the differential oracle against real FFmpeg 9.1
// lives in tests/oracle_raw_crypto.rs)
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
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Key/IV pair A (also used by the oracle fixtures).
    const KEY_A: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
        0xee, 0xff,
    ];
    const IV_A: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
        0xee, 0xff,
    ];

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

    /// Decode a hex string with the module's C-string decoder.
    fn hx(s: &str) -> Vec<u8> {
        hex_decode(s).expect("valid hex")
    }

    static TEMP_CTR: AtomicUsize = AtomicUsize::new(0);

    fn temp_file(tag: &str) -> PathBuf {
        let n = TEMP_CTR.fetch_add(1, Ordering::Relaxed);
        let mut p = std::env::temp_dir();
        p.push(format!(
            "rustmpeg_crypto_{}_{}_{n}.bin",
            std::process::id(),
            tag
        ));
        p
    }

    /// Open `crypto+mem:<data>` for reading with the generic key/iv.
    fn open_read_mem(data: &[u8], key: &[u8], iv: &[u8]) -> CryptoContext {
        let mut c = CryptoContext::new();
        c.set_key(key);
        c.set_iv(iv);
        let url = format!("crypto+mem:{}", hex_encode(data));
        assert_eq!(c.open2(&url, AVIO_FLAG_READ, None, None, &registry()), 0);
        c
    }

    /// Read until `AVERROR_EOF`, collecting the decrypted bytes.
    fn read_all(c: &mut CryptoContext) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buf = [0u8; 7]; // odd chunk size exercises partial blocks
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

    /// Encrypt `chunks` through the write path into a temp file and return
    /// the ciphertext bytes.
    fn encrypt(chunks: &[&[u8]], key: &[u8], iv: &[u8]) -> Vec<u8> {
        let path = temp_file("enc");
        let mut c = CryptoContext::new();
        c.set_key(key);
        c.set_iv(iv);
        let url = format!("crypto+file:{}", path.display());
        assert_eq!(c.open2(&url, AVIO_FLAG_WRITE, None, None, &registry()), 0);
        for chunk in chunks {
            assert_eq!(c.write(chunk), chunk.len() as i32);
        }
        // C returns the final ffurl_write() byte count (BLOCKSIZE), not 0.
        assert_eq!(c.close(), BLOCKSIZE as i32);
        let out = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        out
    }

    /// The deterministic plaintext pattern used by the oracle fixtures.
    fn pattern(n: usize) -> Vec<u8> {
        (0..n as u32).map(|i| ((i * 37 + 11) % 256) as u8).collect()
    }

    #[test]
    fn known_answer_sixteen_bytes() {
        // Oracle fixture ENC_SIXTEEN: real FFmpeg 9.1 AES-128-CBC of
        // 0b30557a..1136 with key/iv 00112233..eeff.
        let plain = hx("0b30557a9fc4e90e33587da2c7ec1136");
        let want = hx("9a9e6a0eb0b4dbc14dc17a4a571ff8e3e212e98a88e67bf96244e44d8e3d0874");
        assert_eq!(encrypt(&[&plain], &KEY_A, &IV_A), want);
        // ... and the read direction.
        let mut c = open_read_mem(&want, &KEY_A, &IV_A);
        assert_eq!(read_all(&mut c), plain);
    }

    #[test]
    fn known_answer_empty() {
        // Oracle fixture ENC_EMPTY: one PKCS#7 block of 0x10.
        let want = hx("89d41f6e4edeb86c50ab52e485e40c25");
        assert_eq!(encrypt(&[&[]], &KEY_A, &IV_A), want);
        let mut c = open_read_mem(&want, &KEY_A, &IV_A);
        assert_eq!(read_all(&mut c), Vec::<u8>::new());
    }

    #[test]
    fn roundtrip_sizes() {
        for n in [0usize, 1, 15, 16, 17, 31, 32, 33, 1000, 4096, 4097] {
            let plain = pattern(n);
            let ct = encrypt(&[&plain], &KEY_A, &IV_A);
            assert_eq!(ct.len() % 16, 0, "n={n}");
            assert_eq!(ct.len(), (n / 16 + 1) * 16, "n={n}");
            let mut c = open_read_mem(&ct, &KEY_A, &IV_A);
            assert_eq!(read_all(&mut c), plain, "n={n}");
        }
    }

    #[test]
    fn chunk_boundaries_do_not_matter() {
        let plain = pattern(1000);
        let whole = encrypt(&[&plain], &KEY_A, &IV_A);
        let by_one: Vec<&[u8]> = plain.chunks(1).collect();
        assert_eq!(encrypt(&by_one, &KEY_A, &IV_A), whole);
        let odd: Vec<&[u8]> = plain.chunks(7).collect();
        assert_eq!(encrypt(&odd, &KEY_A, &IV_A), whole);
        // split across the pad boundary (15 + 1 + ...)
        let split: Vec<&[u8]> = vec![&plain[..15], &plain[15..16], &plain[16..]];
        assert_eq!(encrypt(&split, &KEY_A, &IV_A), whole);
    }

    #[test]
    fn pkcs7_exact_multiple_adds_full_block() {
        let plain = pattern(32);
        let ct = encrypt(&[&plain], &KEY_A, &IV_A);
        assert_eq!(ct.len(), 48);
        // The final block is the encryption of 16 bytes of 0x10; decrypting
        // it and stripping the padding must yield nothing.
        let mut c = open_read_mem(&ct, &KEY_A, &IV_A);
        assert_eq!(read_all(&mut c), plain);
    }

    #[test]
    fn read_past_eof_and_empty_stream() {
        let plain = pattern(64);
        let ct = encrypt(&[&plain], &KEY_A, &IV_A);
        let mut c = open_read_mem(&ct, &KEY_A, &IV_A);
        let mut buf = [0u8; 32];
        assert_eq!(c.read(&mut buf), 32);
        assert_eq!(c.read(&mut buf), 32);
        assert_eq!(c.read(&mut buf), AVERROR_EOF);
        // eof flag is sticky until a seek
        assert!(c.eof());
        // Empty nested stream: EOF immediately.
        let mut c = open_read_mem(&[], &KEY_A, &IV_A);
        assert_eq!(c.read(&mut buf), AVERROR_EOF);
    }

    #[test]
    fn seek_set_cur_and_size() {
        let plain = pattern(1000);
        let ct = encrypt(&[&plain], &KEY_A, &IV_A);
        let mut c = open_read_mem(&ct, &KEY_A, &IV_A);
        let mut buf = [0u8; 10];

        // AVSEEK_SIZE returns the NESTED (ciphertext) size, like C.
        assert_eq!(c.seek(0, AVSEEK_SIZE), ct.len() as i64);

        assert_eq!(c.seek(100, SEEK_SET), 100);
        assert_eq!(c.read(&mut buf), 10);
        assert_eq!(&buf, &plain[100..110]);
        assert_eq!(c.position(), 110);

        // SEEK_CUR relative to the current position.
        assert_eq!(c.seek(-5, SEEK_CUR), 105);
        assert_eq!(c.read(&mut buf), 10);
        assert_eq!(&buf, &plain[105..115]);

        // Unaligned SEEK_SET exercises the discard-read IV reconstruction.
        assert_eq!(c.seek(999, SEEK_SET), 999);
        let mut b1 = [0u8; 1];
        assert_eq!(c.read(&mut b1), 1);
        assert_eq!(b1[0], plain[999]);
        assert_eq!(c.read(&mut b1), AVERROR_EOF);
    }

    #[test]
    fn seek_end_is_inverted_and_uses_ciphertext_size() {
        let plain = pattern(1000);
        let ct = encrypt(&[&plain], &KEY_A, &IV_A); // 1008 bytes
        let mut c = open_read_mem(&ct, &KEY_A, &IV_A);
        let mut buf = [0u8; 8];

        // C: pos = newpos - pos with newpos = nested (ciphertext) size.
        // seek(16, SEEK_END) -> 1008 - 16 = 992 (the last plaintext block).
        assert_eq!(c.seek(16, SEEK_END), 992);
        assert_eq!(c.read(&mut buf), 8);
        assert_eq!(&buf, &plain[992..1000]);

        // seek(0, SEEK_END) -> 1008: discard-read runs into the PKCS#7
        // padding and fails with EINVAL (literal C behaviour).
        let mut c = open_read_mem(&ct, &KEY_A, &IV_A);
        assert_eq!(c.seek(0, SEEK_END), i64::from(AVERROR_EINVAL));

        // seek(-16, SEEK_END) -> 1024 (past the end): EINVAL.
        let mut c = open_read_mem(&ct, &KEY_A, &IV_A);
        assert_eq!(c.seek(-16, SEEK_END), i64::from(AVERROR_EINVAL));
    }

    #[test]
    fn seek_resets_eof() {
        let plain = pattern(64);
        let ct = encrypt(&[&plain], &KEY_A, &IV_A);
        let mut c = open_read_mem(&ct, &KEY_A, &IV_A);
        let mut buf = [0u8; 64];
        assert_eq!(c.read(&mut buf), 64);
        assert_eq!(c.read(&mut buf), AVERROR_EOF);
        assert!(c.eof());
        assert_eq!(c.seek(0, SEEK_SET), 0);
        assert!(!c.eof());
        assert_eq!(c.read(&mut buf), 64);
        assert_eq!(&buf[..], &plain[..]);
    }

    #[test]
    fn seek_errors() {
        let plain = pattern(64);
        let ct = encrypt(&[&plain], &KEY_A, &IV_A);
        // Write mode: ESPIPE.
        let path = temp_file("seekw");
        let mut c = CryptoContext::new();
        c.set_key(&KEY_A);
        c.set_iv(&IV_A);
        let url = format!("crypto+file:{}", path.display());
        assert_eq!(c.open2(&url, AVIO_FLAG_WRITE, None, None, &registry()), 0);
        assert_eq!(c.seek(0, SEEK_SET), i64::from(AVERROR_ESPIPE));
        assert_eq!(c.close(), BLOCKSIZE as i32);
        let _ = std::fs::remove_file(&path);

        // Unknown whence: EINVAL.
        let mut c = open_read_mem(&ct, &KEY_A, &IV_A);
        assert_eq!(c.seek(0, 12345), i64::from(AVERROR_EINVAL));
    }

    #[test]
    fn open_errors() {
        let reg = registry();
        // Unsupported URL scheme.
        let mut c = CryptoContext::new();
        c.set_key(&KEY_A);
        c.set_iv(&IV_A);
        assert_eq!(c.open2("file:whatever", AVIO_FLAG_READ, None, None, &reg), AVERROR_EINVAL);

        // Missing key / iv.
        let mut c = CryptoContext::new();
        assert_eq!(c.open2("crypto+mem:", AVIO_FLAG_READ, None, None, &reg), AVERROR_EINVAL);
        let mut c = CryptoContext::new();
        c.set_key(&KEY_A);
        assert_eq!(c.open2("crypto+mem:", AVIO_FLAG_READ, None, None, &reg), AVERROR_EINVAL);

        // Wrong key size (15 bytes).
        let mut c = CryptoContext::new();
        c.set_key(&KEY_A[..15]);
        c.set_iv(&IV_A);
        assert_eq!(c.open2("crypto+mem:", AVIO_FLAG_READ, None, None, &reg), AVERROR_EINVAL);
        // Wrong iv size (17 bytes).
        let mut c = CryptoContext::new();
        c.set_key(&KEY_A);
        c.set_iv(&[0u8; 17]);
        assert_eq!(c.open2("crypto+mem:", AVIO_FLAG_READ, None, None, &reg), AVERROR_EINVAL);

        // Explicit decryption_key/decryption_iv are used instead of key/iv.
        let mut c = CryptoContext::new();
        c.set_decrypt_key(&KEY_A);
        c.set_decrypt_iv(&IV_A);
        assert_eq!(c.open2("crypto+mem:", AVIO_FLAG_READ, None, None, &reg), 0);

        // Nested open failure propagates (ENOENT for a missing file).
        let mut c = CryptoContext::new();
        c.set_key(&KEY_A);
        c.set_iv(&IV_A);
        let ret = c.open2("crypto+file:C:\\nonexistent_rustmpeg_crypto.bin", AVIO_FLAG_READ, None, None, &reg);
        assert!(ret < 0, "ret={ret}");
    }

    #[test]
    fn crypto_colon_prefix() {
        let plain = pattern(64);
        let ct = encrypt(&[&plain], &KEY_A, &IV_A);
        // "crypto:" instead of "crypto+".
        let mut c = CryptoContext::new();
        c.set_key(&KEY_A);
        c.set_iv(&IV_A);
        let url = format!("crypto:mem:{}", hex_encode(&ct));
        assert_eq!(c.open2(&url, AVIO_FLAG_READ, None, None, &registry()), 0);
        assert_eq!(read_all(&mut c), plain);
    }

    #[test]
    fn is_streamed_and_position() {
        // Read from mem: not streamed.
        let ct = encrypt(&[&pattern(32)], &KEY_A, &IV_A);
        let c = open_read_mem(&ct, &KEY_A, &IV_A);
        assert!(!c.is_streamed());
        assert_eq!(c.position(), 0);
        // Write: always streamed (C: "for write, we must be streamed").
        let path = temp_file("stream");
        let mut c = CryptoContext::new();
        c.set_key(&KEY_A);
        c.set_iv(&IV_A);
        let url = format!("crypto+file:{}", path.display());
        assert_eq!(c.open2(&url, AVIO_FLAG_WRITE, None, None, &registry()), 0);
        assert!(c.is_streamed());
        assert_eq!(c.close(), BLOCKSIZE as i32);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn option_class_shape() {
        let class = crypto_option_class();
        assert_eq!(class.class_name, "crypto");
        assert_eq!(class.option.len(), 6);
        let names: Vec<&str> = class.option.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["key", "iv", "decryption_key", "decryption_iv", "encryption_key", "encryption_iv"]);
        for o in &class.option {
            assert_eq!(o.type_, AVOptionType::BINARY);
            assert_eq!(o.default_val, OptDefaultValue::Str(None));
        }
        assert_eq!(class.option[0].flags, AV_OPT_FLAG_DECODING_PARAM | AV_OPT_FLAG_ENCODING_PARAM);
        assert_eq!(class.option[1].flags, AV_OPT_FLAG_DECODING_PARAM | AV_OPT_FLAG_ENCODING_PARAM);
        assert_eq!(class.option[2].flags, AV_OPT_FLAG_DECODING_PARAM);
        assert_eq!(class.option[3].flags, AV_OPT_FLAG_DECODING_PARAM);
        assert_eq!(class.option[4].flags, AV_OPT_FLAG_ENCODING_PARAM);
        assert_eq!(class.option[5].flags, AV_OPT_FLAG_ENCODING_PARAM);
        assert_eq!(class.option[0].offset, OFFSET_KEY);
        assert_eq!(class.option[5].offset, OFFSET_ENCRYPT_IV);
    }

    #[test]
    fn apply_options_dict() {
        let mut opts: Option<AVDictionary> = None;
        assert_eq!(av_dict_set(&mut opts, Some("decryption_key"), Some("00112233445566778899aabbccddeeff"), 0), 0);
        assert_eq!(av_dict_set(&mut opts, Some("decryption_iv"), Some("00112233445566778899aabbccddeeff"), 0), 0);
        // Unknown keys are forwarded (left in the dict), like C.
        assert_eq!(av_dict_set(&mut opts, Some("nested_option"), Some("x"), 0), 0);

        let mut c = CryptoContext::new();
        assert_eq!(apply_crypto_options(&mut c, &mut opts), 0);
        assert_eq!(c.decrypt_key, KEY_A);
        assert_eq!(c.decrypt_keylen, 16);
        assert_eq!(c.decrypt_iv, IV_A);
        assert_eq!(c.decrypt_ivlen, 16);
        // key/iv untouched
        assert_eq!(c.keylen, 0);
        assert_eq!(c.ivlen, 0);
        // The unknown key survived; the consumed ones did not.
        let left: Vec<String> = opts.unwrap().entries().iter().map(|e| e.key.clone()).collect();
        assert_eq!(left, ["nested_option"]);

        // Malformed hex -> EINVAL.
        let mut opts: Option<AVDictionary> = None;
        assert_eq!(av_dict_set(&mut opts, Some("key"), Some("zz"), 0), 0);
        let mut c = CryptoContext::new();
        assert_eq!(apply_crypto_options(&mut c, &mut opts), AVERROR_EINVAL);

        // The applied options open a working context.
        let mut opts: Option<AVDictionary> = None;
        assert_eq!(av_dict_set(&mut opts, Some("key"), Some("00112233445566778899aabbccddeeff"), 0), 0);
        assert_eq!(av_dict_set(&mut opts, Some("iv"), Some("00112233445566778899aabbccddeeff"), 0), 0);
        let ct = encrypt(&[&pattern(64)], &KEY_A, &IV_A);
        let url = format!("crypto+mem:{}", hex_encode(&ct));
        let mut c = CryptoContext::open(&url, AVIO_FLAG_READ, &mut opts, &registry()).unwrap();
        assert_eq!(read_all(&mut c), pattern(64));
    }

    #[test]
    fn avio_read_adapter() {
        let plain = pattern(100);
        let ct = encrypt(&[&plain], &KEY_A, &IV_A);
        let mut c = open_read_mem(&ct, &KEY_A, &IV_A);
        // avio_tell / avio_size
        assert_eq!(AvioRead::avio_tell(&mut c), 0);
        assert_eq!(AvioRead::avio_size(&c), ct.len() as i64);
        // avio_read
        let mut buf = [0u8; 10];
        assert_eq!(AvioRead::avio_read(&mut c, &mut buf), Ok(10));
        assert_eq!(&buf, &plain[..10]);
        assert_eq!(AvioRead::avio_tell(&mut c), 10);
        // avio_seek (masks AVSEEK_FORCE like ffurl_seek2)
        assert_eq!(AvioRead::avio_seek(&mut c, 50, SEEK_SET), Ok(50));
        assert_eq!(AvioRead::avio_read(&mut c, &mut buf), Ok(10));
        assert_eq!(&buf, &plain[50..60]);
        // avio_read_line
        let mut line = [0u8; 8];
        assert_eq!(AvioRead::avio_read_line(&mut c, &mut line), Ok(8));
        // avio_eof is false mid-stream, true after a read hits EOF
        assert!(!AvioRead::avio_eof(&c));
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
    fn debug_impl_omits_buffers() {
        let c = CryptoContext::new();
        let s = format!("{c:?}");
        assert!(s.contains("CryptoContext"));
        assert!(s.contains("keylen"));
        assert!(!s.contains("inbuffer"));
    }
}
