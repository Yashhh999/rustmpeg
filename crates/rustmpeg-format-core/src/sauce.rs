//! `libavformat/sauce.c` -- SAUCE header parser (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`ff_sauce_read`]
//!
//! # Rust model
//!
//! * C's `AVFormatContext *avctx` is split into `ctx` (metadata and streams)
//!   and `io` (`avctx->pb`): the local [`AVFormatContext`] does not own an
//!   `AVIOContext`.
//! * `char buf[36]` is `[u8; 36]`. `AVDictionary` values are Rust `String`s,
//!   so C strings are decoded as UTF-8 (lossily for non-UTF-8 bytes); ASCII
//!   tag content is byte-exact.
//! * `int *got_width` is `Option<&mut i32>`: `None` is the C `NULL`.
//! * `av_malloc()` failure is not observable (`Vec` allocation aborts on
//!   OOM), so the C `if (!str) return 0;` branch has no Rust counterpart.
//! * As in C, stream 0 must exist when SAUCE reports a width/height; the
//!   C code would dereference a NULL `streams[0]`, the port panics on the
//!   index.
//!
//! # Documented skips
//!
//! * None.

use crate::avio::AvioRead;
use crate::aviobuf::{SEEK_CUR, SEEK_SET};
use crate::context::AVFormatContext;
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA};
use rustmpeg_util::opt::av_dict_set;

/// `avio_read()` as the C callers see it: the byte count, or a negative
/// error code.
fn avio_read(io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
    match io.avio_read(buf) {
        Ok(n) => n as i32,
        Err(e) => e,
    }
}

/// `avio_r8()`: one byte, `AVERROR_EOF` at end of file or on a read error
/// (C ignores the `fill_buffer()` error and reports EOF).
fn avio_r8(io: &mut dyn AvioRead) -> i32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => i32::from(b[0]),
        _ => AVERROR_EOF,
    }
}

/// `avio_rl16()`: two little-endian bytes, each read through [`avio_r8`]
/// (so EOF bytes become the C `unsigned int` extension of `AVERROR_EOF`).
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let mut val = avio_r8(io) as u32;
    val |= (avio_r8(io) as u32) << 8;
    val
}

/// A C string inside a fixed-size buffer: bytes up to the first NUL,
/// decoded as UTF-8 (lossy).
fn c_buf_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// The `GET_SAUCE_META` macro: read `size` bytes; when the read succeeds and
/// the first byte is non-zero, store the NUL-terminated buffer in the
/// context metadata.
fn get_sauce_meta(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    buf: &mut [u8; 36],
    name: &str,
    size: usize,
) {
    if avio_read(io, &mut buf[..size]) == size as i32 && buf[0] != 0 {
        buf[size] = 0;
        let value = c_buf_to_string(&buf[..size]);
        av_dict_set(&mut ctx.metadata, Some(name), Some(&value), 0);
    }
}

/// `ff_sauce_read()`: parse the trailing SAUCE header, updating metadata,
/// stream 0 dimensions, and `fsize` (the file size minus SAUCE data).
///
/// Returns 0 on success, `AVERROR_INVALIDDATA` when the file is shorter than
/// the 128-byte header, or -1 when there is no SAUCE header.
pub fn ff_sauce_read(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    fsize: &mut u64,
    got_width: Option<&mut i32>,
    get_height: bool,
) -> i32 {
    let mut buf = [0u8; 36];
    let mut start_pos = io.avio_size();

    if start_pos < 128 {
        return AVERROR_INVALIDDATA;
    }

    start_pos -= 128;

    let _ = io.avio_seek(start_pos, SEEK_SET);
    if avio_read(io, &mut buf[..7]) != 7 {
        return -1;
    }
    if &buf[..7] != b"SAUCE00" {
        return -1;
    }

    get_sauce_meta(ctx, io, &mut buf, "title", 35);
    get_sauce_meta(ctx, io, &mut buf, "artist", 20);
    get_sauce_meta(ctx, io, &mut buf, "publisher", 20);
    get_sauce_meta(ctx, io, &mut buf, "date", 8);
    let _ = io.avio_seek(4, SEEK_CUR);
    let datatype = avio_r8(io);
    let filetype = avio_r8(io);
    let t1 = avio_rl16(io) as i32;
    let t2 = avio_rl16(io) as i32;
    let nb_comments = avio_r8(io);
    let _ = io.avio_seek(1, SEEK_CUR); // flags
    let _ = io.avio_seek(4, SEEK_CUR);
    get_sauce_meta(ctx, io, &mut buf, "encoder", 22);

    if let Some(got_width) = got_width {
        if datatype != 0 && filetype != 0 {
            if (datatype == 1 && filetype <= 2) || (datatype == 5 && filetype == 255) || datatype == 6
            {
                if t1 != 0 {
                    ctx.streams[0].codecpar.width = t1 << 3;
                    *got_width = 1;
                }
                if get_height && t2 != 0 {
                    ctx.streams[0].codecpar.height = t2 << 4;
                }
            } else if datatype == 5 {
                if filetype != 0 {
                    ctx.streams[0].codecpar.width = (if filetype == 1 { t1 } else { filetype }) << 4;
                    *got_width = 1;
                }
                if get_height && t2 != 0 {
                    ctx.streams[0].codecpar.height = t2 << 4;
                }
            }
        }
    }

    *fsize = fsize.wrapping_sub(128);

    if nb_comments > 0 {
        let _ = io.avio_seek(start_pos - 64 * i64::from(nb_comments) - 5, SEEK_SET);
        if avio_read(io, &mut buf[..5]) == 5 && &buf[..5] == b"COMNT" {
            let n = nb_comments as usize;
            *fsize = fsize.wrapping_sub(64 * nb_comments as u64 + 5);
            let mut str_buf = vec![0u8; 65 * n + 1];
            let mut i = 0usize;
            while i < n {
                if avio_read(io, &mut str_buf[65 * i..65 * i + 64]) != 64 {
                    break;
                }
                str_buf[65 * i + 64] = b'\n';
                i += 1;
            }
            str_buf[65 * i] = 0;
            let comment = c_buf_to_string(&str_buf[..65 * i]);
            av_dict_set(&mut ctx.metadata, Some("comment"), Some(&comment), 0);
        }
    }

    0
}
