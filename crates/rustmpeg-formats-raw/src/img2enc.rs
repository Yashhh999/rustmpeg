//! Image2 muxer — port of `libavformat/img2enc.c` (FFmpeg release/9.1,
//! commit 08fe207).
//!
//! The image2 muxer writes every packet to its own file, named by expanding
//! `s->url`:
//!
//! * `update` (option) — always write to the literal URL (single image).
//! * `strftime` (option) — `av_bprint_strftime(url, localtime_r(now))`.
//! * `frame_pts` (option) — `ff_bprint_get_frame_filename(url, pkt->pts)`.
//! * otherwise — `ff_bprint_get_frame_filename(url, img_number)`; when the
//!   URL has no `%d` pattern the *first* frame falls back to the literal URL
//!   (with a warning) and every later frame fails with `AVERROR(EINVAL)`.
//!
//! Two registered muxers share the code:
//!
//! * `ff_image2_muxer` ("image2", flags `AVFMT_NOTIMESTAMPS |
//!   AVFMT_NODIMENSIONS | AVFMT_NOFILE`) — [`Image2Muxer`], opens one file
//!   per packet through `s->io_open`.
//! * `ff_image2pipe_muxer` ("image2pipe", flags `AVFMT_NOTIMESTAMPS |
//!   AVFMT_NODIMENSIONS`) — [`Image2PipeMuxer`], writes every packet to the
//!   pipe `s->pb` (or, for GIF/FITS/AV1 streams, through a nested sub-muxer
//!   looked up by name: `gif` / `fits` / `avif`).
//!
//! `write_header` also implements the RAWVIDEO split-planes mode: when the
//! codec is RAWVIDEO, the URL ends in `.y`, there is exactly one stream and
//! the pixel format is planar with >= 3 components, each frame is split into
//! `Y`, `U`, `V` (and `A` for 4 components) files by replacing the last
//! character of the filename with `"UVAx"[i]`.
//!
//! # Literal-port notes / traps
//!
//! * `strrchr(s->url, '.')` finds the *last* dot of the whole URL; the
//!   extension is compared with `av_strcasecmp` (ASCII-only folding), so
//!   `.Y` also enables split planes.
//! * `filename.str[filename.len - 1] = "UVAx"[i]` is an in-place write into
//!   the AVBPrint buffer. The port materializes the bytes once (the C
//!   `av_bprint_finalize` after the loop only adjusts `size`, not content)
//!   and mutates the last byte of a `Vec<u8>`.
//! * `av_dict_copy(&options, img->protocol_opts, 0)` runs *inside* the
//!   per-plane loop and `options` is not reset between iterations; a
//!   backend that leaves options unconsumed makes the `if (options)` check
//!   fail with `AVERROR(EINVAL)` (the file protocol recognizes none).
//! * `AV_CEIL_RSHIFT(a, b)` is `-((-a) >> b)` (arithmetic shift), not
//!   `(a + (1<<b) - 1) >> b` for negative `a`.
//! * `set_file_mtime` uses C truncating division: `ts_us / 1000000` and
//!   `ts_us % 1000000`, then a negative remainder borrows one second.
//! * `write_muxed_file`'s `if ((ret = a) < 0 || (ret = b) < 0 || ...)`
//!   short-circuits: the first failing stage wins and the later stages are
//!   skipped. `av_packet_ref` + `pkt2->stream_index = 0` +
//!   `avcodec_parameters_copy` + `st->id = pkt->stream_index` are mirrored.
//! * `update_filemtime` computes `frame_ts = creation_ts +
//!   av_rescale_q(pkt->pts, st->time_base, AV_TIME_BASE_Q)` with explicit
//!   `INT64_MIN/MAX` overflow guards; on overflow the mtime update is
//!   skipped (warning) but the packet still succeeds.
//!
//! # Documented divergences (safe-Rust / local-model limits)
//!
//! * `s->streams[0]` / `s->streams[pkt->stream_index]` are bounds-checked
//!   (`AVERROR(EINVAL)`) instead of dereferenced (C UB on empty/invalid
//!   indexes).
//! * `desc` (`av_pix_fmt_desc_get`) is an `Option`; the split-planes block
//!   returns `AVERROR_BUG` if it is `None` (C would dereference NULL).
//! * `av_log` is called without the `AVFormatContext` class pointer
//!   (`None`); the messages are unchanged.
//! * `localtime_r` is UTC (`tm_isdst = 0`): safe `std` has no local
//!   timezone database (same convention as `rustmpeg-util`).
//! * URLs are Rust `String`s; an embedded NUL truncates the C-string view
//!   exactly like C, and non-UTF-8 byte sequences cannot be represented.
//! * `ff_rename`/`ffurl_move` and `utimes` are implemented with
//!   `std::fs::rename` / `File::set_times` (the local `os_support`/`url`
//!   ports do not carry them). `file:` prefixes are stripped like
//!   `av_strstart(..., "file:", ...)`.
//! * The nested sub-muxer registry is [`Img2MuxerFactory`]; the builtin
//!   factory only knows `fits` (the `gif`/`avif` sub-muxers live in
//!   `libavformat/gif.c` / `movenc.c` and are not ported in this crate yet,
//!   so they yield `AVERROR_MUXER_NOT_FOUND`).
//! * `av_interleaved_write_frame`'s timestamp computation is not modelled:
//!   the nested sub-muxers reachable here (`fits`) are `AVFMT_NOTIMESTAMPS`
//!   and only consume packet data.
//! * `AVClass`/`AVOption` machinery is not modelled: the [`MUX_OPTIONS`]
//!   table is data and the private options are plain fields on
//!   [`VideoMuxData`].

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::fs::{File, FileTimes, OpenOptions};
use std::io::{Seek, Write};
use std::rc::Rc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rustmpeg_codec_core::avcodec::FF_COMPLIANCE_NORMAL;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AV1, AV_CODEC_ID_FITS, AV_CODEC_ID_GIF, AV_CODEC_ID_MJPEG, AV_CODEC_ID_NONE,
    AV_CODEC_ID_RAWVIDEO,
};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, AV_TIME_BASE_Q, OutputFormat};
use rustmpeg_format_core::format::{AVFMT_NODIMENSIONS, AVFMT_NOFILE, AVFMT_NOTIMESTAMPS};
use rustmpeg_format_core::url::{avio_find_protocol_name, UrlProtocolRegistry};
use rustmpeg_format_core::utils::{
    ff_bprint_get_frame_filename, AV_FRAME_FILENAME_FLAGS_MULTIPLE,
};
use rustmpeg_util::bprint::AVBPrint;
use rustmpeg_util::error::{AVERROR_BUG, AVERROR_MUXER_NOT_FOUND, AV_NOPTS_VALUE};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_WARNING};
use rustmpeg_util::opt::{
    av_dict_copy, av_dict_get, AVDictionary, AVOptionType, AV_OPT_FLAG_ENCODING_PARAM,
};
use rustmpeg_util::parseutils::{av_parse_time, Tm};
use rustmpeg_util::{av_rescale_q, AVPacket};

use crate::fits::FitsMuxer;
use crate::img2::{av_strcasecmp, FF_IMG_TAGS};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;
/// `AVERROR(ENOENT)`.
const AVERROR_ENOENT: i32 = -2;
/// `AVERROR(EIO)`.
const AVERROR_EIO: i32 = -5;

/// `ff_image2_muxer.p.name`.
pub const IMAGE2_NAME: &str = "image2";
/// `ff_image2_muxer.p.long_name`.
pub const IMAGE2_LONG_NAME: &str = "image2 sequence";
/// `ff_image2_muxer.p.extensions`.
pub const IMAGE2_EXTENSIONS: &str = "bmp,dpx,exr,jls,jpeg,jpg,jxs,jxl,ljpg,pam,pbm,pcx,pfm,pgm,pgmyuv,phm,png,ppm,sgi,tga,tif,tiff,jp2,j2c,j2k,xwd,sun,ras,rs,im1,im8,im24,sunras,vbn,xbm,xface,pix,y,avif,qoi,hdr,wbmp";
/// `ff_image2_muxer.p.flags`.
pub const IMAGE2_FLAGS: i32 = AVFMT_NOTIMESTAMPS | AVFMT_NODIMENSIONS | AVFMT_NOFILE;
/// `ff_image2pipe_muxer.p.name`.
pub const IMAGE2PIPE_NAME: &str = "image2pipe";
/// `ff_image2pipe_muxer.p.long_name`.
pub const IMAGE2PIPE_LONG_NAME: &str = "piped image2 sequence";
/// `ff_image2pipe_muxer.p.flags`.
pub const IMAGE2PIPE_FLAGS: i32 = AVFMT_NOTIMESTAMPS | AVFMT_NODIMENSIONS;
/// `ff_image2_muxer.p.video_codec` (and `ff_image2pipe_muxer.p.video_codec`).
pub const IMAGE2_VIDEO_CODEC: i32 = AV_CODEC_ID_MJPEG;
/// `img2mux_class.class_name`.
pub const IMG2MUX_CLASS_NAME: &str = "image2 muxer";

/// `VideoMuxData` — the C `s->priv_data` of both image2 muxers.
///
/// The C struct's first field (`const AVClass *class`) is not modelled;
/// every other field is bit-exact. `Default` applies the AVOption defaults
/// (`start_number = 1`, everything else 0/NULL).
#[derive(Debug, Clone)]
pub struct VideoMuxData {
    /// `int start_img_number` (`start_number`, default 1).
    pub start_img_number: i32,
    /// `int img_number`.
    pub img_number: i32,
    /// `int split_planes` (use independent file for each Y, U, V plane).
    pub split_planes: i32,
    /// `int update` (continuously overwrite one file).
    pub update: i32,
    /// `int use_strftime` (use strftime for filename).
    pub use_strftime: i32,
    /// `int frame_pts` (use current frame pts for filename).
    pub frame_pts: i32,
    /// `const char *muxer` (nested sub-muxer name: gif/fits/avif).
    pub muxer: Option<&'static str>,
    /// `int use_rename` (atomic_writing: temporary files and renames).
    pub use_rename: i32,
    /// `AVDictionary *protocol_opts`.
    pub protocol_opts: Option<AVDictionary>,
    /// `int update_filemtime`.
    pub update_filemtime: i32,
    /// `int64_t creation_ts` (creation_time in microseconds since epoch).
    pub creation_ts: i64,
}

impl Default for VideoMuxData {
    fn default() -> Self {
        Self {
            start_img_number: 1,
            img_number: 0,
            split_planes: 0,
            update: 0,
            use_strftime: 0,
            frame_pts: 0,
            muxer: None,
            use_rename: 0,
            protocol_opts: None,
            update_filemtime: 0,
            creation_ts: 0,
        }
    }
}

/// One row of the C `muxoptions[]` AVOption table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuxOption {
    /// `.name`.
    pub name: &'static str,
    /// `.help`.
    pub help: &'static str,
    /// `.type` (`AV_OPT_TYPE_BOOL` / `AV_OPT_TYPE_INT` / `AV_OPT_TYPE_DICT`).
    pub type_: AVOptionType,
    /// `.default_val.i64` (the union member every row initializes).
    pub default_i64: i64,
    /// `.min` (C `double`).
    pub min: f64,
    /// `.max` (C `double`).
    pub max: f64,
    /// `.flags` (`AV_OPT_FLAG_ENCODING_PARAM`).
    pub flags: i32,
}

/// `static const AVOption muxoptions[]` (img2enc.c), in source order.
pub const MUX_OPTIONS: &[MuxOption] = &[
    MuxOption {
        name: "update",
        help: "continuously overwrite one file",
        type_: AVOptionType::BOOL,
        default_i64: 0,
        min: 0.0,
        max: 1.0,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    MuxOption {
        name: "start_number",
        help: "set first number in the sequence",
        type_: AVOptionType::INT,
        default_i64: 1,
        min: 0.0,
        max: i32::MAX as f64,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    MuxOption {
        name: "strftime",
        help: "use strftime for filename",
        type_: AVOptionType::BOOL,
        default_i64: 0,
        min: 0.0,
        max: 1.0,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    MuxOption {
        name: "frame_pts",
        help: "use current frame pts for filename",
        type_: AVOptionType::BOOL,
        default_i64: 0,
        min: 0.0,
        max: 1.0,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    MuxOption {
        name: "atomic_writing",
        help: "write files atomically (using temporary files and renames)",
        type_: AVOptionType::BOOL,
        default_i64: 0,
        min: 0.0,
        max: 1.0,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    MuxOption {
        name: "protocol_opts",
        help: "specify protocol options for the opened files",
        type_: AVOptionType::DICT,
        default_i64: 0,
        min: 0.0,
        max: 0.0,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
    MuxOption {
        name: "update_filemtime",
        help: "set output file mtime from creation_time metadata plus frame offset",
        type_: AVOptionType::BOOL,
        default_i64: 0,
        min: 0.0,
        max: 1.0,
        flags: AV_OPT_FLAG_ENCODING_PARAM,
    },
];

/// `s->io_open` / `ff_format_io_close` / `ff_rename` backend.
///
/// `io_open_write` models `avio_open2(..., AVIO_FLAG_WRITE, &options)`:
/// `*options` is the in/out protocol-options dictionary. A backend that
/// recognizes options removes them; the file protocol recognizes none, so
/// the caller's `if (options)` check fires for any non-empty dictionary.
pub trait Img2Io {
    /// `s->io_open(s, &pb, filename, AVIO_FLAG_WRITE, &options)`.
    fn io_open_write(
        &mut self,
        filename: &str,
        options: &mut Option<AVDictionary>,
    ) -> Result<Box<dyn AvioWrite>, i32>;
    /// `ff_rename(oldname, newname, s)` (`ffurl_move` -> `rename(2)`).
    fn rename(&mut self, oldname: &str, newname: &str) -> i32;
}

/// `FileWriteIo`: `AVIOContext` over a `std::fs::File` opened for writing.
#[derive(Debug)]
pub struct FileWriteIo {
    file: File,
}

impl FileWriteIo {
    /// `avio_open2(path, AVIO_FLAG_WRITE, ...)` for the file protocol.
    pub fn open(path: &str) -> Result<Self, i32> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(io_error)?;
        Ok(Self { file })
    }
}

impl AvioWrite for FileWriteIo {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
        self.file
            .write_all(data)
            .map(|_| data.len())
            .map_err(|_| AVERROR_EIO)
    }

    fn avio_flush(&mut self) -> Result<(), i32> {
        self.file.flush().map_err(|_| AVERROR_EIO)
    }

    fn avio_tell(&mut self) -> i64 {
        self.file
            .stream_position()
            .ok()
            .and_then(|p| i64::try_from(p).ok())
            .unwrap_or(-1)
    }
}

impl Drop for FileWriteIo {
    fn drop(&mut self) {
        // `avio_close` flushes before closing the file descriptor.
        let _ = self.file.flush();
    }
}

/// `ffurl_move`/`file_move` error mapping: `AVERROR(errno)`.
fn io_error(e: std::io::Error) -> i32 {
    -e.raw_os_error().unwrap_or(5)
}

/// Strip the `file:` prefix like `av_strstart(filename, "file:", &filename)`.
fn strip_file_prefix(url: &str) -> &str {
    url.strip_prefix("file:").unwrap_or(url)
}

/// Default [`Img2Io`]: real files through `std::fs` (the local `file`
/// protocol).
#[derive(Debug, Default)]
pub struct StdImg2Io;

impl StdImg2Io {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl Img2Io for StdImg2Io {
    fn io_open_write(
        &mut self,
        filename: &str,
        _options: &mut Option<AVDictionary>,
    ) -> Result<Box<dyn AvioWrite>, i32> {
        // The file protocol recognizes no options: *options is left untouched.
        Ok(Box::new(FileWriteIo::open(strip_file_prefix(filename))?))
    }

    fn rename(&mut self, oldname: &str, newname: &str) -> i32 {
        // ff_rename -> ffurl_move -> file_move -> rename(2).
        match std::fs::rename(strip_file_prefix(oldname), strip_file_prefix(newname)) {
            Ok(()) => 0,
            Err(e) => io_error(e),
        }
    }
}

/// In-memory write adapter appending to a shared file map.
#[derive(Clone)]
pub struct MemWriteIo {
    files: Rc<RefCell<HashMap<String, Vec<u8>>>>,
    filename: String,
}

impl AvioWrite for MemWriteIo {
    fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
        if let Some(entry) = self.files.borrow_mut().get_mut(&self.filename) {
            entry.extend_from_slice(data);
        }
        Ok(data.len())
    }

    fn avio_flush(&mut self) -> Result<(), i32> {
        Ok(())
    }

    fn avio_tell(&mut self) -> i64 {
        self.files
            .borrow()
            .get(&self.filename)
            .map_or(0, |v| i64::try_from(v.len()).unwrap_or(i64::MAX))
    }
}

/// [`Img2Io`] over an in-memory file map (oracle tests, fully offline).
/// `rename` moves the map entry, modelling the atomic_writing tmp->target
/// dance.
#[derive(Debug, Default, Clone)]
pub struct MemImg2Io {
    files: Rc<RefCell<HashMap<String, Vec<u8>>>>,
}

impl MemImg2Io {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The map content (for assertions).
    #[must_use]
    pub fn files(&self) -> Rc<RefCell<HashMap<String, Vec<u8>>>> {
        Rc::clone(&self.files)
    }

    /// Read a whole file from the map.
    #[must_use]
    pub fn read(&self, filename: &str) -> Option<Vec<u8>> {
        self.files.borrow().get(filename).cloned()
    }
}

impl Img2Io for MemImg2Io {
    fn io_open_write(
        &mut self,
        filename: &str,
        _options: &mut Option<AVDictionary>,
    ) -> Result<Box<dyn AvioWrite>, i32> {
        self.files
            .borrow_mut()
            .insert(filename.to_string(), Vec::new());
        Ok(Box::new(MemWriteIo {
            files: Rc::clone(&self.files),
            filename: filename.to_string(),
        }))
    }

    fn rename(&mut self, oldname: &str, newname: &str) -> i32 {
        let mut files = self.files.borrow_mut();
        match files.remove(oldname) {
            Some(data) => {
                files.insert(newname.to_string(), data);
                0
            }
            None => AVERROR_ENOENT,
        }
    }
}

/// Sub-muxer factory used by [`write_muxed_file`] (C:
/// `avformat_alloc_output_context2(&fmt, NULL, img->muxer, s->url)` +
/// `avformat_new_stream`).
pub trait Img2MuxerFactory: Send {
    /// `avformat_alloc_output_context2` + `avformat_new_stream`.
    /// Returns `AVERROR_MUXER_NOT_FOUND` when the format is unavailable.
    fn create_muxer(&mut self, name: &str) -> Result<Box<dyn OutputFormat>, i32>;
}

/// Builtin [`Img2MuxerFactory`]: dispatches to the muxers ported in this
/// crate. Only `fits` exists today; `gif`/`avif` are not ported yet.
#[derive(Debug, Default)]
pub struct BuiltinImg2MuxerFactory;

impl BuiltinImg2MuxerFactory {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl Img2MuxerFactory for BuiltinImg2MuxerFactory {
    fn create_muxer(&mut self, name: &str) -> Result<Box<dyn OutputFormat>, i32> {
        match name {
            "fits" => Ok(Box::new(FitsMuxer::new())),
            // libavformat/gif.c (ff_gif_muxer) and movenc.c (ff_avif_muxer)
            // are not ported in this crate yet; C's global registry would
            // find them.
            _ => Err(AVERROR_MUXER_NOT_FOUND),
        }
    }
}

/// `query_codec` (static, img2enc.c): 1 when `id` appears in
/// [`FF_IMG_TAGS`], else `std_compliance < FF_COMPLIANCE_NORMAL` (anything
/// can be stored in img2 when not strictly compliant).
#[must_use]
pub fn query_codec(id: i32, std_compliance: i32) -> i32 {
    for tag in FF_IMG_TAGS {
        if tag.id == AV_CODEC_ID_NONE {
            break;
        }
        if tag.id == id {
            return 1;
        }
    }
    i32::from(i64::from(std_compliance) < FF_COMPLIANCE_NORMAL)
}

/// Pure part of [`set_file_mtime`]: split `ts_us` into the C `timeval`
/// fields. C integer division truncates toward zero; a negative remainder
/// borrows one second (`sec--; usec += 1000000`).
#[must_use]
pub fn split_ts_us(ts_us: i64) -> (i64, i64) {
    let mut sec = ts_us / 1_000_000;
    let mut usec = ts_us % 1_000_000;
    if usec < 0 {
        sec -= 1;
        usec += 1_000_000;
    }
    (sec, usec)
}

/// `SystemTime` from a normalized `(sec, usec)` pair (C `timeval`).
fn system_time(sec: i64, usec: i64) -> Option<SystemTime> {
    let dur = Duration::new(sec.unsigned_abs() as u64, usec as u32 * 1000);
    if sec >= 0 {
        UNIX_EPOCH.checked_add(dur)
    } else {
        UNIX_EPOCH.checked_sub(dur)
    }
}

/// `set_file_mtime` (static, img2enc.c): set both atime and mtime of
/// `path` to `ts_us` microseconds since the epoch
/// (`utimes(path, {{sec,usec},{sec,usec}})`). Failures are logged
/// (`AV_LOG_WARNING`) and swallowed, matching the C `void` return.
pub fn set_file_mtime(path: &str, ts_us: i64) {
    let (sec, usec) = split_ts_us(ts_us);
    let warn = || {
        av_log(
            None,
            AV_LOG_WARNING,
            &format!("Failed to set file modification time for {path}\n"),
        );
    };
    let Some(time) = system_time(sec, usec) else {
        warn();
        return;
    };
    let Ok(file) = File::open(path) else {
        warn();
        return;
    };
    let times = FileTimes::new().set_accessed(time).set_modified(time);
    if file.set_times(times).is_err() {
        warn();
    }
}

/// `AV_CEIL_RSHIFT(a, b)` (libavutil/common.h): `-((-a) >> b)` with an
/// arithmetic shift. `b >= 32` is C UB; the wrapping shift models the
/// defined range without panicking.
fn av_ceil_rshift(a: i32, b: i32) -> i32 {
    a.wrapping_neg()
        .wrapping_shr(b as u32)
        .wrapping_neg()
}

/// C-string view of a Rust string: truncate at the first NUL byte (C
/// `strrchr`/`av_strcasecmp`/`av_bprintf("%s")` stop there).
fn cstr(s: &str) -> &str {
    match s.as_bytes().iter().position(|&b| b == 0) {
        Some(nul) => &s[..nul],
        None => s,
    }
}

/// Days since 1970-01-01 from a civil date (Howard Hinnant's algorithm,
/// same as `rustmpeg-util`'s private copy).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `gmtime_r()` equivalent in UTC (see module docs: `localtime_r` is UTC).
fn utc_tm(secs: i64) -> Tm {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    Tm {
        tm_sec: (rem % 60) as i32,
        tm_min: ((rem / 60) % 60) as i32,
        tm_hour: (rem / 3600) as i32,
        tm_mday: d as i32,
        tm_mon: (m - 1) as i32,
        tm_year: (y - 1900) as i32,
        tm_wday: ((days + 4).rem_euclid(7)) as i32,
        tm_yday: (days - days_from_civil(y, 1, 1)) as i32,
        tm_isdst: 0,
    }
}

/// `time(NULL)` + `localtime_r(&now, &tmpbuf)` (UTC, see module docs).
fn localtime_r_now() -> Tm {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
    utc_tm(now)
}

/// `write_header` (static, img2enc.c).
///
/// Selects the nested sub-muxer (`gif`/`fits`/`avif`) from the stream
/// codec, enables RAWVIDEO split planes for a `.y` URL, resets
/// `img_number` to `start_img_number`, and validates `update_filemtime`
/// (local `file:` protocol + parseable `creation_time` metadata).
pub fn write_header(img: &mut VideoMuxData, s: &AVFormatContext) -> Result<(), i32> {
    let url = cstr(&s.url);
    // C: AVStream *st = s->streams[0]; (UB when empty; the local model
    // simply has nothing to inspect).
    let Some(st) = s.streams.first() else {
        img.img_number = img.start_img_number;
        return Ok(());
    };
    let desc = rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get(st.codecpar.format);

    if st.codecpar.codec_id == AV_CODEC_ID_GIF {
        img.muxer = Some("gif");
    } else if st.codecpar.codec_id == AV_CODEC_ID_FITS {
        img.muxer = Some("fits");
    } else if st.codecpar.codec_id == AV_CODEC_ID_AV1 {
        img.muxer = Some("avif");
    } else if st.codecpar.codec_id == AV_CODEC_ID_RAWVIDEO {
        // const char *str = strrchr(s->url, '.');
        let split = match url.as_bytes().iter().rposition(|&b| b == b'.') {
            Some(dot) => {
                let ext = &url.as_bytes()[dot + 1..];
                av_strcasecmp(ext, b"y") == 0
                    && s.streams.len() == 1
                    && desc.is_some_and(|d| {
                        d.flags & rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_PLANAR != 0
                            && d.nb_components >= 3
                    })
            }
            None => false,
        };
        img.split_planes = i32::from(split);
    }
    img.img_number = img.start_img_number;

    if img.update_filemtime != 0 {
        // const char *proto = avio_find_protocol_name(s->url);
        let registry = UrlProtocolRegistry::with_default_protocols();
        let proto = avio_find_protocol_name(url, &registry);
        if proto.is_none() || proto != Some("file") {
            av_log(
                None,
                AV_LOG_WARNING,
                "update_filemtime is only supported for local files, it will be ignored\n",
            );
            img.update_filemtime = 0;
        } else {
            // entry = av_dict_get(s->metadata, "creation_time", NULL, 0);
            let entry = av_dict_get(s.metadata.as_ref(), "creation_time", None, 0);
            let mut parsed_ts = 0i64;
            let parsed = match entry {
                Some(e) => {
                    let value = e.value.as_deref().unwrap_or("");
                    av_parse_time(&mut parsed_ts, value, false) >= 0
                }
                None => false,
            };
            if !parsed {
                av_log(
                    None,
                    AV_LOG_WARNING,
                    "No valid creation_time metadata found, update_filemtime will be ignored\n",
                );
                img.update_filemtime = 0;
            } else {
                img.creation_ts = parsed_ts;
            }
        }
    }
    Ok(())
}

/// `write_and_close` (static, img2enc.c): write, flush, then close the
/// AVIO (C `ff_format_io_close`, modelled by dropping the box).
pub fn write_and_close(pb: &mut Option<Box<dyn AvioWrite>>, buf: &[u8]) -> Result<(), i32> {
    let Some(io) = pb.as_mut() else {
        return Err(AVERROR_BUG);
    };
    io.avio_write(buf)?;
    io.avio_flush()?;
    // ff_format_io_close(s, pb): avio_close + *pb = NULL. Dropping the box
    // closes the file (FileWriteIo flushes on Drop).
    let _ = pb.take();
    Ok(())
}

/// `write_muxed_file` (static, img2enc.c): route one packet through a
/// nested sub-muxer (`avformat_alloc_output_context2` + a fresh stream +
/// `av_packet_ref` + `avcodec_parameters_copy` + write_header +
/// av_interleaved_write_frame + av_write_trailer).
///
/// The C `if ((ret = a) < 0 || (ret = b) < 0 || ...)` short-circuit is
/// reproduced: the first failing stage wins and later stages are skipped.
pub fn write_muxed_file(
    factory: &mut dyn Img2MuxerFactory,
    img: &VideoMuxData,
    s: &AVFormatContext,
    pb: &mut dyn AvioWrite,
    pkt: &AVPacket,
) -> Result<(), i32> {
    // C: img->muxer is non-NULL whenever this is called.
    let muxer_name = img.muxer.ok_or(AVERROR_BUG)?;
    // C: AVCodecParameters *par = s->streams[pkt->stream_index]->codecpar;
    let par = s
        .streams
        .get(pkt.stream_index as usize)
        .ok_or(AVERROR_EINVAL)?
        .codecpar
        .clone();

    // avformat_alloc_output_context2(&fmt, NULL, img->muxer, s->url);
    let mut fmt = AVFormatContext::new(&s.url);
    // st = avformat_new_stream(fmt, NULL); st->id = pkt->stream_index;
    let st = fmt.new_stream();
    st.id = pkt.stream_index;
    // fmt->pb = pb; (the local OutputFormat methods take the sink
    // explicitly instead of storing it on the context).
    // ret = av_packet_ref(pkt2, pkt); pkt2->stream_index = 0;
    let mut pkt2 = pkt.clone();
    pkt2.stream_index = 0;
    // avcodec_parameters_copy(st->codecpar, par).
    st.codecpar = par;

    let mut muxer = factory.create_muxer(muxer_name)?;
    let mut ret = 0;
    if let Err(e) = muxer.write_header(&mut fmt, pb) {
        ret = e;
    } else if let Err(e) = muxer.write_packet(&mut fmt, pb, &pkt2) {
        ret = e;
    } else if let Err(e) = muxer.write_trailer(&mut fmt, pb) {
        ret = e;
    }
    // av_packet_unref(pkt2); avformat_free_context(fmt);
    if ret < 0 {
        return Err(ret);
    }
    Ok(())
}

/// `write_packet_pipe` (static, img2enc.c): the image2pipe write_packet.
pub fn write_packet_pipe(
    factory: &mut dyn Img2MuxerFactory,
    img: &mut VideoMuxData,
    s: &AVFormatContext,
    pb: &mut dyn AvioWrite,
    pkt: &AVPacket,
) -> Result<(), i32> {
    if img.muxer.is_some() {
        write_muxed_file(factory, img, s, pb, pkt)?;
    } else {
        pb.avio_write(pkt.data())?;
    }
    img.img_number += 1;
    Ok(())
}

/// `write_packet` (static, img2enc.c): the image2 write_packet.
///
/// Expands the filename, opens one file per plane (or one file), writes the
/// packet (split into planes when enabled), optionally renames the
/// temporary files and/or sets the file mtime, then increments
/// `img_number`.
pub fn write_packet(
    img: &mut VideoMuxData,
    io: &mut dyn Img2Io,
    factory: &mut dyn Img2MuxerFactory,
    s: &AVFormatContext,
    pkt: &AVPacket,
) -> Result<(), i32> {
    let url = cstr(&s.url);
    // AVIOContext *pb[4] = {0}; char *target[4] = {0}; ...
    let mut pb: [Option<Box<dyn AvioWrite>>; 4] = [None, None, None, None];
    let mut target: [Option<String>; 4] = [None, None, None, None];
    let mut tmp: [Option<String>; 4] = [None, None, None, None];
    let mut filepaths: [Option<String>; 4] = [None, None, None, None];
    // C: s->streams[pkt->stream_index] (bounds-checked, see module docs).
    let par = s
        .streams
        .get(pkt.stream_index as usize)
        .ok_or(AVERROR_EINVAL)?
        .codecpar
        .clone();
    let desc = rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get(par.format);
    let mut options: Option<AVDictionary> = None;
    // av_bprint_init(&filename, 0, AV_BPRINT_SIZE_UNLIMITED);
    let mut filename = AVBPrint::default();

    if img.update != 0 {
        // av_bprintf(&filename, "%s", s->url);
        filename.av_bprintf(format_args!("{url}"));
    } else if img.use_strftime != 0 {
        // time(&now0); tm = localtime_r(&now0, &tmpbuf);
        // av_bprint_strftime(&filename, s->url, tm);
        let tm = localtime_r_now();
        filename.av_bprint_strftime(url, &tm);
    } else if img.frame_pts != 0 {
        if ff_bprint_get_frame_filename(&mut filename, url, pkt.pts, AV_FRAME_FILENAME_FLAGS_MULTIPLE)
            < 0
        {
            av_log(
                None,
                AV_LOG_ERROR,
                "Cannot write filename by pts of the frames.",
            );
            return Err(AVERROR_EINVAL);
        }
    } else if ff_bprint_get_frame_filename(
        &mut filename,
        url,
        i64::from(img.img_number),
        AV_FRAME_FILENAME_FLAGS_MULTIPLE,
    ) < 0
    {
        if img.img_number == img.start_img_number {
            av_log(
                None,
                AV_LOG_WARNING,
                &format!(
                    "The specified filename '{}' does not contain an image sequence pattern or a pattern is invalid.\n",
                    url
                ),
            );
            av_log(
                None,
                AV_LOG_WARNING,
                "Use a pattern such as %03d for an image sequence or use the -update option (with -frames:v 1 if needed) to write a single image.\n",
            );
            filename.av_bprint_clear();
            filename.av_bprintf(format_args!("{url}"));
        } else {
            av_log(
                None,
                AV_LOG_ERROR,
                "Cannot write more than one file with the same name. Are you missing the -update option or a sequence pattern?\n",
            );
            return Err(AVERROR_EINVAL);
        }
    }
    if !filename.av_bprint_is_complete() {
        return Err(AVERROR_ENOMEM);
    }
    // C calls av_bprint_finalize(&filename, NULL) only after the plane
    // loop; the loop reads filename.str/len, so materializing the bytes
    // here is observationally identical. The in-place
    // `filename.str[filename.len - 1] = "UVAx"[i]` becomes a Vec write.
    let mut fname: Vec<u8> = filename.as_bytes().to_vec();

    for i in 0..4 {
        // av_dict_copy(&options, img->protocol_opts, 0);
        av_dict_copy(&mut options, img.protocol_opts.as_ref(), 0);
        if img.use_rename != 0 {
            // tmp[i] = av_asprintf("%s.tmp", filename.str);
            // target[i] = av_strdup(filename.str);
            let name = std::str::from_utf8(&fname).map_err(|_| AVERROR_EINVAL)?;
            tmp[i] = Some(format!("{name}.tmp"));
            target[i] = Some(name.to_string());
        }
        // s->io_open(s, &pb[i], tmp[i] ? tmp[i] : filename.str,
        //            AVIO_FLAG_WRITE, &options)
        let open_url = match &tmp[i] {
            Some(t) => t.as_str(),
            None => std::str::from_utf8(&fname).map_err(|_| AVERROR_EINVAL)?,
        };
        match io.io_open_write(open_url, &mut options) {
            Ok(w) => pb[i] = Some(w),
            Err(e) => {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("Could not open file : {open_url}\n"),
                );
                return Err(e);
            }
        }
        if options.is_some() {
            av_log(
                None,
                AV_LOG_ERROR,
                "Could not recognize some protocol options\n",
            );
            return Err(AVERROR_EINVAL);
        }
        if img.update_filemtime != 0 {
            // filepaths[i] = av_strdup(filename.str);
            let name = std::str::from_utf8(&fname).map_err(|_| AVERROR_EINVAL)?;
            filepaths[i] = Some(name.to_string());
        }
        // if (!img->split_planes || i+1 >= desc->nb_components) break;
        let nb_components = desc.map_or(0, |d| d.nb_components);
        if img.split_planes == 0 || i as i32 + 1 >= nb_components {
            break;
        }
        // filename.str[filename.len - 1] = "UVAx"[i];
        if let Some(last) = fname.last_mut() {
            *last = b"UVAx"[i];
        }
    }

    if img.split_planes != 0 {
        // C dereferences desc here; split_planes implies desc != NULL.
        let desc = desc.ok_or(AVERROR_BUG)?;
        let mut ysize = i64::from(par.width) * i64::from(par.height);
        let mut usize_ = i64::from(av_ceil_rshift(par.width, desc.log2_chroma_w))
            * i64::from(av_ceil_rshift(par.height, desc.log2_chroma_h));
        if desc.comp[0].depth >= 9 {
            ysize *= 2;
            usize_ *= 2;
        }
        let data = pkt.data();
        let data_len = i64::try_from(data.len()).unwrap_or(i64::MAX);
        if par.width <= 0
            || par.height <= 0
            || ysize > data_len
            || ysize + 2 * usize_ + i64::from(desc.nb_components > 3) * ysize > data_len
        {
            return Err(AVERROR_EINVAL);
        }
        let ysize = usize::try_from(ysize).map_err(|_| AVERROR_EINVAL)?;
        let usize_ = usize::try_from(usize_).map_err(|_| AVERROR_EINVAL)?;
        // Short-circuit like the C `if ((ret = a) < 0 || (ret = b) < 0 || ...)`.
        write_and_close(&mut pb[0], &data[..ysize])?;
        write_and_close(&mut pb[1], &data[ysize..ysize + usize_])?;
        write_and_close(&mut pb[2], &data[ysize + usize_..ysize + 2 * usize_])?;
        if desc.nb_components > 3 {
            write_and_close(
                &mut pb[3],
                &data[ysize + 2 * usize_..ysize + 2 * usize_ + ysize],
            )?;
        }
    } else if img.muxer.is_some() {
        // if ((ret = write_muxed_file(s, pb[0], pkt)) < 0) goto fail;
        // ret = ff_format_io_close(s, &pb[0]);
        let pb0 = pb[0].as_deref_mut().ok_or(AVERROR_BUG)?;
        write_muxed_file(factory, img, s, pb0, pkt)?;
        pb[0] = None; // ff_format_io_close: drop the box (closes the file).
    } else {
        // ret = write_and_close(s, &pb[0], pkt->data, pkt->size);
        write_and_close(&mut pb[0], pkt.data())?;
    }

    // for (i = 0; i < 4 && tmp[i]; i++) { ff_rename(tmp[i], target[i], s); ... }
    let mut i = 0;
    while i < 4 && tmp[i].is_some() {
        let t = tmp[i].take().ok_or(AVERROR_BUG)?;
        let target = target[i].take().ok_or(AVERROR_BUG)?;
        let ret = io.rename(&t, &target);
        if ret < 0 {
            return Err(ret);
        }
        i += 1;
    }

    if img.update_filemtime != 0 {
        // AVStream *st = s->streams[pkt->stream_index];
        let st = s
            .streams
            .get(pkt.stream_index as usize)
            .ok_or(AVERROR_EINVAL)?;
        let mut frame_ts = img.creation_ts;
        let mut skip = false;
        if pkt.pts != AV_NOPTS_VALUE {
            // int64_t offset = av_rescale_q(pkt->pts, st->time_base, AV_TIME_BASE_Q);
            let offset = av_rescale_q(pkt.pts, st.time_base, AV_TIME_BASE_Q);
            if offset == i64::MIN
                || (offset > 0 && img.creation_ts > i64::MAX - offset)
                || (offset < 0 && img.creation_ts < i64::MIN - offset)
            {
                av_log(
                    None,
                    AV_LOG_WARNING,
                    "Integer overflow computing file mtime, skipping\n",
                );
                skip = true;
            } else {
                frame_ts += offset;
            }
        }
        if !skip {
            let mut i = 0;
            while i < 4 && filepaths[i].is_some() {
                set_file_mtime(filepaths[i].as_deref().unwrap_or(""), frame_ts);
                i += 1;
            }
        }
    }

    // for (i = 0; i < FF_ARRAY_ELEMS(filepaths); i++) av_freep(&filepaths[i]);
    // (dropped here)
    img.img_number += 1;
    Ok(())
}

/// `ff_image2_muxer` (`ff_image2_muxer` in img2enc.c).
pub struct Image2Muxer {
    /// `VideoMuxData *img` (the C `s->priv_data`).
    pub data: VideoMuxData,
    /// `s->io_open` / `ff_format_io_close` / `ff_rename` backend.
    pub io: Box<dyn Img2Io>,
    /// Nested sub-muxer factory (`avformat_alloc_output_context2` lookup).
    pub muxer_factory: Box<dyn Img2MuxerFactory>,
}

impl fmt::Debug for Image2Muxer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Image2Muxer")
            .field("data", &self.data)
            .finish_non_exhaustive()
    }
}

impl Default for Image2Muxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Image2Muxer {
    /// `avformat_alloc_context` + `av_mallocz(priv_data_size)` with the
    /// AVOption defaults of the image2 muxer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            data: VideoMuxData::default(),
            io: Box::new(StdImg2Io::new()),
            muxer_factory: Box::new(BuiltinImg2MuxerFactory::new()),
        }
    }

    /// Build a muxer with an in-memory IO backend (oracle tests).
    #[must_use]
    pub fn with_mem_io() -> (Self, MemImg2Io) {
        let io = MemImg2Io::new();
        let mux = Self {
            data: VideoMuxData::default(),
            io: Box::new(io.clone()),
            muxer_factory: Box::new(BuiltinImg2MuxerFactory::new()),
        };
        (mux, io)
    }

    /// `write_header`.
    pub fn write_header(&mut self, s: &AVFormatContext) -> Result<(), i32> {
        write_header(&mut self.data, s)
    }

    /// `write_packet`.
    pub fn write_packet(&mut self, s: &AVFormatContext, pkt: &AVPacket) -> Result<(), i32> {
        write_packet(
            &mut self.data,
            &mut *self.io,
            &mut *self.muxer_factory,
            s,
            pkt,
        )
    }
}

impl OutputFormat for Image2Muxer {
    fn name(&self) -> &'static str {
        IMAGE2_NAME
    }

    fn long_name(&self) -> &'static str {
        IMAGE2_LONG_NAME
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // AVFMT_NOFILE: the io argument is unused (C has no .write_header
        // io parameter either; files are opened per packet).
        write_header(&mut self.data, ctx)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        write_packet(
            &mut self.data,
            &mut *self.io,
            &mut *self.muxer_factory,
            ctx,
            pkt,
        )
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // C has no .write_trailer.
        Ok(())
    }
}

/// `ff_image2pipe_muxer` (`ff_image2pipe_muxer` in img2enc.c).
pub struct Image2PipeMuxer {
    /// `VideoMuxData *img` (the C `s->priv_data`).
    pub data: VideoMuxData,
    /// Nested sub-muxer factory (`avformat_alloc_output_context2` lookup).
    pub muxer_factory: Box<dyn Img2MuxerFactory>,
}

impl fmt::Debug for Image2PipeMuxer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Image2PipeMuxer")
            .field("data", &self.data)
            .finish_non_exhaustive()
    }
}

impl Default for Image2PipeMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Image2PipeMuxer {
    /// `avformat_alloc_context` + `av_mallocz(priv_data_size)` with the
    /// AVOption defaults of the image2pipe muxer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            data: VideoMuxData::default(),
            muxer_factory: Box::new(BuiltinImg2MuxerFactory::new()),
        }
    }

    /// `write_header`.
    pub fn write_header(&mut self, s: &AVFormatContext) -> Result<(), i32> {
        write_header(&mut self.data, s)
    }

    /// `write_packet_pipe`.
    pub fn write_packet(
        &mut self,
        s: &AVFormatContext,
        pb: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        write_packet_pipe(
            &mut *self.muxer_factory,
            &mut self.data,
            s,
            pb,
            pkt,
        )
    }
}

impl OutputFormat for Image2PipeMuxer {
    fn name(&self) -> &'static str {
        IMAGE2PIPE_NAME
    }

    fn long_name(&self) -> &'static str {
        IMAGE2PIPE_LONG_NAME
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        write_header(&mut self.data, ctx)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        write_packet_pipe(
            &mut *self.muxer_factory,
            &mut self.data,
            ctx,
            io,
            pkt,
        )
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // C has no .write_trailer.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_PPM};
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::pixfmt::{AV_PIX_FMT_GRAY8, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P};
    use rustmpeg_util::AVRational;

    #[test]
    fn split_ts_us_math() {
        assert_eq!(split_ts_us(0), (0, 0));
        assert_eq!(split_ts_us(1_500_000), (1, 500_000));
        assert_eq!(split_ts_us(-1), (-1, 999_999));
        assert_eq!(split_ts_us(-1_000_000), (-1, 0));
        assert_eq!(split_ts_us(-1_500_000), (-2, 500_000));
        assert_eq!(split_ts_us(i64::MAX), (i64::MAX / 1_000_000, i64::MAX % 1_000_000));
    }

    #[test]
    fn ceil_rshift() {
        assert_eq!(av_ceil_rshift(3, 1), 2);
        assert_eq!(av_ceil_rshift(4, 1), 2);
        assert_eq!(av_ceil_rshift(-3, 1), -1);
        assert_eq!(av_ceil_rshift(-4, 1), -2);
        assert_eq!(av_ceil_rshift(7, 2), 2);
        assert_eq!(av_ceil_rshift(0, 1), 0);
    }

    #[test]
    fn query_codec_table() {
        assert_eq!(query_codec(AV_CODEC_ID_MJPEG, 0), 1);
        assert_eq!(query_codec(AV_CODEC_ID_PPM, 0), 1);
        assert_eq!(query_codec(AV_CODEC_ID_RAWVIDEO, 0), 1);
        assert_eq!(query_codec(AV_CODEC_ID_H264, 0), 0);
        assert_eq!(query_codec(AV_CODEC_ID_H264, -1), 1);
        assert_eq!(query_codec(AV_CODEC_ID_NONE, 0), 0);
    }

    fn rawvideo_ctx(url: &str, format: i32, streams: usize) -> AVFormatContext {
        let mut ctx = AVFormatContext::new(url);
        for _ in 0..streams {
            let st = ctx.new_stream();
            st.codecpar.codec_type = rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
            st.codecpar.format = format;
            st.codecpar.width = 4;
            st.codecpar.height = 2;
            st.time_base = AVRational::new(1, 25);
        }
        ctx
    }

    #[test]
    fn header_muxer_selection() {
        let mut img = VideoMuxData::default();
        let mut ctx = AVFormatContext::new("out%03d.gif");
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_GIF;
        write_header(&mut img, &ctx).unwrap();
        assert_eq!(img.muxer, Some("gif"));

        let mut img = VideoMuxData::default();
        let mut ctx = AVFormatContext::new("out%03d.fits");
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_FITS;
        write_header(&mut img, &ctx).unwrap();
        assert_eq!(img.muxer, Some("fits"));

        let mut img = VideoMuxData::default();
        let mut ctx = AVFormatContext::new("out%03d.avif");
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_AV1;
        write_header(&mut img, &ctx).unwrap();
        assert_eq!(img.muxer, Some("avif"));

        for (url, format, streams, want) in [
            ("out%03d.y", AV_PIX_FMT_YUV420P, 1, 1),
            ("out%03d.Y", AV_PIX_FMT_YUV420P, 1, 1),
            ("out%03d.yuv", AV_PIX_FMT_YUV420P, 1, 0),
            ("out%03d", AV_PIX_FMT_YUV420P, 1, 0),
            ("out%03d.y", AV_PIX_FMT_YUV420P, 2, 0),
            ("out%03d.y", AV_PIX_FMT_RGB24, 1, 0),
            ("out%03d.y", AV_PIX_FMT_GRAY8, 1, 0),
        ] {
            let mut img = VideoMuxData::default();
            let ctx = rawvideo_ctx(url, format, streams);
            write_header(&mut img, &ctx).unwrap();
            assert_eq!(img.split_planes, want, "{url} {format} {streams}");
            assert_eq!(img.muxer, None);
        }
    }

    #[test]
    fn header_img_number_reset() {
        let mut img = VideoMuxData {
            start_img_number: 7,
            img_number: 42,
            ..VideoMuxData::default()
        };
        let ctx = rawvideo_ctx("out%03d.ppm", AV_PIX_FMT_RGB24, 1);
        write_header(&mut img, &ctx).unwrap();
        assert_eq!(img.img_number, 7);
    }

    #[test]
    fn mem_io_split_planes() {
        let (mut mux, io) = Image2Muxer::with_mem_io();
        mux.data.split_planes = 1;
        let ctx = rawvideo_ctx("out%03d.y", AV_PIX_FMT_YUV420P, 1);
        mux.write_header(&ctx).unwrap();
        // 4x2 yuv420p: Y=8, U=2, V=2.
        let frame: Vec<u8> = (0..12).collect();
        let pkt = AVPacket::new(&frame);
        mux.write_packet(&ctx, &pkt).unwrap();
        assert_eq!(io.read("out001.y"), Some(vec![0, 1, 2, 3, 4, 5, 6, 7]));
        assert_eq!(io.read("out001.U"), Some(vec![8, 9]));
        assert_eq!(io.read("out001.V"), Some(vec![10, 11]));
        assert_eq!(mux.data.img_number, 2);
    }

    #[test]
    fn mem_io_update_and_pattern() {
        let (mut mux, io) = Image2Muxer::with_mem_io();
        mux.data.update = 1;
        let ctx = rawvideo_ctx("out.ppm", AV_PIX_FMT_RGB24, 1);
        mux.write_header(&ctx).unwrap();
        let p0 = AVPacket::new(&[1, 2, 3]);
        let p1 = AVPacket::new(&[4, 5, 6]);
        mux.write_packet(&ctx, &p0).unwrap();
        mux.write_packet(&ctx, &p1).unwrap();
        assert_eq!(io.read("out.ppm"), Some(vec![4, 5, 6]));

        let (mut mux, io) = Image2Muxer::with_mem_io();
        let ctx = rawvideo_ctx("out%02d.ppm", AV_PIX_FMT_RGB24, 1);
        mux.write_header(&ctx).unwrap();
        mux.write_packet(&ctx, &p0).unwrap();
        mux.write_packet(&ctx, &p1).unwrap();
        assert_eq!(io.read("out01.ppm"), Some(vec![1, 2, 3]));
        assert_eq!(io.read("out02.ppm"), Some(vec![4, 5, 6]));
    }

    #[test]
    fn mem_io_no_pattern_errors() {
        let (mut mux, _io) = Image2Muxer::with_mem_io();
        let ctx = rawvideo_ctx("out.ppm", AV_PIX_FMT_RGB24, 1);
        mux.write_header(&ctx).unwrap();
        let p = AVPacket::new(&[1]);
        // First frame falls back to the literal URL.
        mux.write_packet(&ctx, &p).unwrap();
        // Second frame with the same name is an error.
        assert_eq!(mux.write_packet(&ctx, &p), Err(AVERROR_EINVAL));
    }

    #[test]
    fn mem_io_atomic_writing() {
        let (mut mux, io) = Image2Muxer::with_mem_io();
        mux.data.use_rename = 1;
        let ctx = rawvideo_ctx("out%03d.ppm", AV_PIX_FMT_RGB24, 1);
        mux.write_header(&ctx).unwrap();
        let p = AVPacket::new(&[1, 2, 3]);
        mux.write_packet(&ctx, &p).unwrap();
        assert_eq!(io.read("out001.ppm"), Some(vec![1, 2, 3]));
        assert_eq!(io.read("out001.ppm.tmp"), None);
    }

    #[test]
    fn mem_io_protocol_opts_error() {
        let (mut mux, _io) = Image2Muxer::with_mem_io();
        let mut opts: Option<AVDictionary> = None;
        assert_eq!(
            rustmpeg_util::opt::av_dict_set(&mut opts, Some("key"), Some("value"), 0),
            0
        );
        mux.data.protocol_opts = opts;
        let ctx = rawvideo_ctx("out%03d.ppm", AV_PIX_FMT_RGB24, 1);
        mux.write_header(&ctx).unwrap();
        let p = AVPacket::new(&[1]);
        assert_eq!(mux.write_packet(&ctx, &p), Err(AVERROR_EINVAL));
    }

    #[test]
    fn pipe_passthrough() {
        let mut mux = Image2PipeMuxer::new();
        let ctx = rawvideo_ctx("pipe:", AV_PIX_FMT_RGB24, 1);
        mux.write_header(&ctx).unwrap();
        let mut out = MemoryIo::new_writable();
        let p0 = AVPacket::new(&[1, 2, 3]);
        let p1 = AVPacket::new(&[4, 5, 6]);
        mux.write_packet(&ctx, &mut out, &p0).unwrap();
        mux.write_packet(&ctx, &mut out, &p1).unwrap();
        assert_eq!(out.into_bytes(), vec![1, 2, 3, 4, 5, 6]);
        // write_header resets img_number to start_img_number (1); two
        // write_packet calls increment it to 3.
        assert_eq!(mux.data.img_number, 3);
    }

    #[test]
    fn pipe_nested_muxer_not_found() {
        let mut mux = Image2PipeMuxer::new();
        let mut ctx = AVFormatContext::new("pipe:");
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_GIF;
        mux.write_header(&ctx).unwrap();
        let mut out = MemoryIo::new_writable();
        let p = AVPacket::new(&[1]);
        assert_eq!(
            mux.write_packet(&ctx, &mut out, &p),
            Err(AVERROR_MUXER_NOT_FOUND)
        );
    }
}