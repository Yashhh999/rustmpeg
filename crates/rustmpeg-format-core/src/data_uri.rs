//! `libavformat/data_uri.c` -- the `data:` protocol (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `data_open` as [`data_open`]
//! - `data_read` as [`data_read`]
//! - `data_close` as [`data_close`]
//! - the `DataContext` private state as [`DataContext`]
//!
//! # Rust model
//!
//! * `DataContext.tofree`/`data` (a pointer either into the URI or into an
//!   allocated decoded buffer) is one owned `Vec<u8>`; `pos`/`size` are kept
//!   as fields.
//! * `data_read` keeps the C contract: it returns `AVERROR_EOF` at end of
//!   data, not 0. [`AvioRead`] is the AVIO adapter and maps that EOF to the
//!   trait's `Ok(0)`.
//!
//! # Documented skips
//!
//! * `ff_data_protocol` is not registered in the URL layer: `url.rs`'s
//!   `URLPrivData` is a closed enum without a `DataContext` variant, so the
//!   protocol cannot be plugged into [`crate::url::UrlProtocolRegistry`].
//!   The open/read logic is ported whole.
//! * `av_log()` diagnostics (invalid content type, ignored options, invalid
//!   base64) are not emitted: the port has no log context.
//! * `av_malloc()` failure: modelled with `Vec::try_reserve_exact` returning
//!   `AVERROR(ENOMEM)`.

use rustmpeg_util::av_base64_decode;
use rustmpeg_util::avstring::av_strncasecmp;
use rustmpeg_util::error::{AVERROR_EOF, averror};

use crate::avio::AvioRead;
use crate::errno;

/// `DataContext`: the decoded (or URI-slice) payload and the read cursor.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DataContext {
    data: Vec<u8>,
    pos: usize,
}

impl DataContext {
    /// The payload bytes (`dc->data[0 .. dc->size]`).
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// The read cursor (`dc->pos`).
    #[must_use]
    pub fn pos(&self) -> usize {
        self.pos
    }
}

/// `data_open()`: parse `data:[content/type][;option]*,payload` into a
/// [`DataContext`].
///
/// The first `;`-separated option is the content type and must contain a
/// `/`. Any later option whose name compares equal to `base64` (with the C
/// `av_strncasecmp` prefix semantics: `base`, `BASE64`, ... all match as long
/// as the option is at most 6 characters) switches the payload to base64;
/// other options are ignored.
pub fn data_open(uri: &str) -> Result<DataContext, i32> {
    // av_strstart(uri, "data:", &uri): on failure the pointer is unchanged.
    let uri = uri.strip_prefix("data:").unwrap_or(uri);
    let Some(comma) = uri.find(',') else {
        return Err(averror(errno::EINVAL));
    };
    let opts = &uri[..comma];
    let data = &uri[comma + 1..];

    let mut base64 = false;
    let mut opt_start = 0usize;
    while opt_start < opts.len() {
        let next = opts[opt_start..]
            .find(';')
            .map_or(opts.len(), |i| opt_start + i);
        let opt = &opts[opt_start..next];
        if opt_start == 0 {
            // basic validity check
            if !opt.contains('/') {
                return Err(averror(errno::EINVAL));
            }
        } else if av_strncasecmp(opt, "base64", next - opt_start) == 0 {
            base64 = true;
        }
        opt_start = next + 1;
    }

    // in_size = strlen(data): the C code stops at the first NUL byte.
    let in_size = data.bytes().position(|b| b == 0).unwrap_or(data.len());
    let payload = &data.as_bytes()[..in_size];

    let ctx = if base64 {
        let out_size = 3 * (in_size / 4) + 1;
        if out_size > i32::MAX as usize {
            return Err(averror(errno::ENOMEM));
        }
        let mut out: Vec<u8> = Vec::new();
        if out.try_reserve_exact(out_size).is_err() {
            return Err(averror(errno::ENOMEM));
        }
        out.resize(out_size, 0);
        let ret = av_base64_decode(&mut out, payload);
        if ret < 0 {
            return Err(ret);
        }
        out.truncate(ret as usize);
        DataContext { data: out, pos: 0 }
    } else {
        DataContext {
            data: payload.to_vec(),
            pos: 0,
        }
    };
    Ok(ctx)
}

/// `data_read()`: fill `buf` with the next bytes; `AVERROR_EOF` once the
/// payload is exhausted.
pub fn data_read(dc: &mut DataContext, buf: &mut [u8]) -> i32 {
    if dc.pos >= dc.data.len() {
        return AVERROR_EOF;
    }
    let size = buf.len().min(dc.data.len() - dc.pos);
    buf[..size].copy_from_slice(&dc.data[dc.pos..dc.pos + size]);
    dc.pos += size;
    size as i32
}

/// `data_close()`: release the decoded buffer (a no-op in Rust: dropping the
/// [`DataContext`] frees it).
pub fn data_close(_dc: DataContext) {}

impl AvioRead for DataContext {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = data_read(self, buf);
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
        while n < buf.len() && self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            buf[n] = b;
            n += 1;
            if b == b'\n' {
                break;
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, _offset: i64, _whence: i32) -> Result<i64, i32> {
        // The data protocol has no url_seek callback: ffurl_seek2 -> ENOSYS.
        Err(averror(errno::ENOSYS))
    }

    fn avio_tell(&mut self) -> i64 {
        self.pos as i64
    }

    fn avio_size(&self) -> i64 {
        // ffurl_size() cannot seek, so it propagates AVERROR(ENOSYS).
        i64::from(averror(errno::ENOSYS))
    }

    fn avio_eof(&self) -> bool {
        self.pos >= self.data.len()
    }
}
