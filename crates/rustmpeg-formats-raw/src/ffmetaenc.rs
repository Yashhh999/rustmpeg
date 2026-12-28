//! FFmetadata muxer - port of `libavformat/ffmetaenc.c` (`ff_ffmetadata_muxer`,
//! `FFmpeg` release/9.1) with the shared constants from `libavformat/ffmeta.h`.
//!
//! The `FFmetadata` format is a line-oriented text container that carries only
//! format/stream/chapter metadata (no packets). The muxer writes:
//!
//! ```text
//! ;FFMETADATA1              <- write_header: ID_STRING + '1' (version) + '\n'
//! key=value                 <- format metadata (write_trailer)
//! [STREAM]                  <- one block per AVStream
//! key=value                 <- stream metadata
//! [CHAPTER]                 <- one block per AVChapter
//! TIMEBASE=num/den          <- ch->time_base (C "%d/%d")
//! START=<int64>             <- ch->start (PRId64)
//! END=<int64>               <- ch->end (PRId64)
//! key=value                 <- chapter metadata
//! ```
//!
//! # Literal-port notes / traps
//!
//! * **Escaping.** [`write_escape_str`] prefixes exactly five bytes with a
//!   backslash: `#`, `;`, `=`, `\` and `\n`. Everything else - including
//!   `\r`, `\t`, other control bytes and multi-byte UTF-8 - is written
//!   verbatim, byte by byte.
//! * **C strings.** Keys/values are NUL-terminated upstream (`av_dict_set`
//!   duplicates with `av_strdup`), so an embedded `\0` in the crate's
//!   `String` truncates the written text at that point. A `NULL` value
//!   would crash upstream (`write_escape_str` dereferences it); `av_dict_set`
//!   never stores one (a `NULL` value removes the entry), so
//!   `AVDictionaryEntry.value` is always `Some` and `None` renders as the
//!   empty string.
//! * **Dictionary order.** `av_dict_iterate` walks the entries in insertion
//!   order; the crate's `AVDictionary` and the `Vec<(String, String)>`
//!   stream/chapter stand-ins preserve it.
//! * **`avio_printf` formats.** `TIMEBASE=%d/%d` uses the `int` fields
//!   `time_base.num`/`den`; `START=`/`END=` use `PRId64`. Rust's `format!`
//!   decimal output for `i32`/`i64` is byte-identical (including
//!   `i64::MIN` = `-9223372036854775808`).
//! * **`write_packet`** is a no-op returning 0: the muxer owns no packets.
//! * **No flush.** Upstream `av_write_trailer()` flushes `s->pb` after
//!   `write_trailer()`; the crate's sinks are unbuffered, so the port does
//!   not flush.
//! * **Flags.** `AVFMT_NOTIMESTAMPS | AVFMT_NOSTREAMS` are not modelled: the
//!   crate's `OutputFormat` trait only exposes `name`/`long_name`.
//! * **No private state.** `ff_ffmetadata_muxer` has no `priv_data` and no
//!   AVOptions; the muxer struct is a unit struct.
//!
//! # Crate conventions / documented limits
//!
//! * `AVFormatContext.metadata` is the crate's `Option<AVDictionary>`;
//!   `AVStream`/`AVChapter` metadata use the `Vec<(String, String)>`
//!   stand-in.
//! * `avio_write`/`avio_w8` return `Result` in the crate; a short write is
//!   reported as `AVERROR(EIO)` (`-5`), matching the other muxer ports.
//! * `write_header` sets `ctx.format_name`/`format_long_name` for
//!   observability (crate convention; upstream carries them on the format
//!   descriptor, not the context).
//! * The muxer is stateless, so one instance can be reused for any number of
//!   contexts (unlike upstream, where the descriptor is const).

use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::{AVDictionary, AVDictionaryEntry, AVPacket, av_dict_iterate};

/// `ID_STRING` (ffmeta.h): the probe signature / header magic.
const ID_STRING: &[u8] = b";FFMETADATA";
/// `ID_STREAM` (ffmeta.h).
const ID_STREAM: &[u8] = b"[STREAM]";
/// `ID_CHAPTER` (ffmeta.h).
const ID_CHAPTER: &[u8] = b"[CHAPTER]";

/// `AVERROR(EIO)` (errno.h): short write.
const AVERROR_EIO: i32 = -5;

// ---------------------------------------------------------------------------
// AVIO helpers (libavformat/aviobuf.c)
// ---------------------------------------------------------------------------

/// `avio_write` + short-write check. C's `avio_write` loops until the whole
/// buffer is written or the `AVIOContext.error` flag is set; the crate's
/// `AvioWrite::avio_write` returns the byte count, so a short write is
/// `AVERROR(EIO)`.
fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(AVERROR_EIO)
    }
}

/// `avio_w8`.
fn write_byte(io: &mut dyn AvioWrite, b: u8) -> Result<(), i32> {
    write_all(io, &[b])
}

// ---------------------------------------------------------------------------
// ffmetaenc.c
// ---------------------------------------------------------------------------

/// `write_escape_str` (ffmetaenc.c): write the C string `s`, prefixing every
/// `#`, `;`, `=`, `\` or `\n` with a backslash.
///
/// C strings end at the first NUL byte; the crate's `String` may contain
/// `\0`, which therefore truncates the output (such text could not have been
/// stored upstream anyway: `av_dict_set` duplicates with `av_strdup`).
pub fn write_escape_str(io: &mut dyn AvioWrite, s: &str) -> Result<(), i32> {
    let bytes = s.as_bytes();
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    for &b in &bytes[..len] {
        if matches!(b, b'#' | b';' | b'=' | b'\\' | b'\n') {
            write_byte(io, b'\\')?;
        }
        write_byte(io, b)?;
    }
    Ok(())
}

/// `write_tags` (ffmetaenc.c) for the format metadata dictionary
/// (`s->metadata`). Iterates with `av_dict_iterate` (insertion order).
pub fn write_tags(io: &mut dyn AvioWrite, m: Option<&AVDictionary>) -> Result<(), i32> {
    let mut prev: Option<&AVDictionaryEntry> = None;
    while let Some(t) = av_dict_iterate(m, prev) {
        write_escape_str(io, &t.key)?;
        write_byte(io, b'=')?;
        // A NULL value would crash upstream; av_dict_set never stores one.
        if let Some(v) = &t.value {
            write_escape_str(io, v)?;
        }
        write_byte(io, b'\n')?;
        prev = Some(t);
    }
    Ok(())
}

/// `write_tags` (ffmetaenc.c) for the crate's `Vec<(String, String)>`
/// stream/chapter metadata stand-in.
pub fn write_tags_pairs(io: &mut dyn AvioWrite, tags: &[(String, String)]) -> Result<(), i32> {
    for (key, value) in tags {
        write_escape_str(io, key)?;
        write_byte(io, b'=')?;
        write_escape_str(io, value)?;
        write_byte(io, b'\n')?;
    }
    Ok(())
}

/// FFmetadata muxer (`ff_ffmetadata_muxer`).
#[derive(Debug, Default)]
pub struct FfmetaMuxer;

impl FfmetaMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for FfmetaMuxer {
    fn name(&self) -> &'static str {
        "ffmetadata"
    }

    fn long_name(&self) -> &'static str {
        "FFmpeg metadata in text"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // avio_write(s->pb, ID_STRING, sizeof(ID_STRING) - 1);
        write_all(io, ID_STRING)?;
        // avio_w8(s->pb, '1'); // version
        write_byte(io, b'1')?;
        // avio_w8(s->pb, '\n');
        write_byte(io, b'\n')?;

        // Crate convention: expose the descriptor name on the context.
        ctx.format_name = "ffmetadata".to_string();
        ctx.format_long_name = "FFmpeg metadata in text".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
        _pkt: &AVPacket,
    ) -> Result<(), i32> {
        // static int write_packet(AVFormatContext *s, AVPacket *pkt) { return 0; }
        Ok(())
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // write_tags(s->pb, s->metadata);
        write_tags(io, ctx.metadata.as_ref())?;

        // for (i = 0; i < s->nb_streams; i++) { ... }
        for st in &ctx.streams {
            // avio_write(s->pb, ID_STREAM, sizeof(ID_STREAM) - 1);
            write_all(io, ID_STREAM)?;
            // avio_w8(s->pb, '\n');
            write_byte(io, b'\n')?;
            // write_tags(s->pb, s->streams[i]->metadata);
            write_tags_pairs(io, &st.metadata)?;
        }

        // for (i = 0; i < s->nb_chapters; i++) { ... }
        for ch in &ctx.chapters {
            // avio_write(s->pb, ID_CHAPTER, sizeof(ID_CHAPTER) - 1);
            write_all(io, ID_CHAPTER)?;
            // avio_w8(s->pb, '\n');
            write_byte(io, b'\n')?;
            // avio_printf(s->pb, "TIMEBASE=%d/%d\n",
            //             ch->time_base.num, ch->time_base.den);
            let line = format!(
                "TIMEBASE={}/{}\n",
                ch.time_base.num, ch.time_base.den
            );
            write_all(io, line.as_bytes())?;
            // avio_printf(s->pb, "START=%"PRId64"\n", ch->start);
            let line = format!("START={}\n", ch.start);
            write_all(io, line.as_bytes())?;
            // avio_printf(s->pb, "END=%"PRId64"\n", ch->end);
            let line = format!("END={}\n", ch.end);
            write_all(io, line.as_bytes())?;
            // write_tags(s->pb, ch->metadata);
            write_tags_pairs(io, &ch.metadata)?;
        }

        Ok(())
    }
}
