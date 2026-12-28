//! Image2 / image2pipe demuxers and the image-format probe family —
//! literal port of `libavformat/img2dec.c` (FFmpeg release/9.1, commit
//! 08fe207).
//!
//! Upstream the file provides:
//!
//! * `ff_image2_demuxer` (`image2`, `AVFMT_NOFILE`) and
//!   `ff_image2pipe_demuxer` (`image2pipe`), both driven by the shared
//!   `VideoDemuxData` private context and the `ff_img_read_header` /
//!   `ff_img_read_packet` / `img_read_seek` / `img_read_close` callbacks,
//! * the `IMAGEAUTO_DEMUXER` family: 39 `xxx_pipe` demuxers
//!   (`bmp_pipe` … `xwd_pipe`), each a `ff_img_read_header` +
//!   `ff_img_read_packet` + `raw_codec_id` + one `xxx_probe` callback,
//! * `img_read_probe` (the image2 probe) and the 39 image probes,
//! * `infer_size` / `find_image_range` / `add_filename_as_pkt_side_data`.
//!
//! # Rust model
//!
//! * [`Img2Demuxer`] carries the whole `VideoDemuxData` plus the
//!   `FFInputFormat` identity (`Img2Kind`) and the `FFStream` state the
//!   local [`AVStream`](rustmpeg_format_core::context::AVStream) cannot
//!   hold (index entries, `parser`, `need_parsing`).  Constructors:
//!   [`Img2Demuxer::new`] (`image2`), [`Img2Demuxer::new_pipe`]
//!   (`image2pipe`), [`Img2Demuxer::new_image_pipe`] (any of the 39
//!   `xxx_pipe` demuxers, see [`IMAGE_PIPE_DEMUXERS`]).
//! * `s1->pb` is modelled by the public [`Img2Demuxer::pb`] flag: when
//!   true the [`AvioRead`](rustmpeg_format_core::avio::AvioRead) passed to
//!   `read_header`/`read_packet` *is* `s1->pb`; when false it is ignored
//!   and files are opened with [`FileIo`](rustmpeg_format_core::avio::FileIo)
//!   (the `s1->io_open` path).  `image2` defaults to `pb == false`
//!   (`AVFMT_NOFILE`), `image2pipe` and the `xxx_pipe` family to
//!   `pb == true`.
//! * `s1->url` is [`AVFormatContext::url`]; `s1->flags` is
//!   [`AVFormatContext::flags`] (`AVFMT_FLAG_CUSTOM_IO` selects the
//!   seek-to-0 rewind after the header probe).
//! * `avio_check` / `glob` need the filesystem; the demuxer owns a
//!   [`UrlProtocolRegistry`] (default: built-in `file` + `mem`).
//!
//! # Upstream traps
//!
//! * Every probe reads through `AV_RB*`/`AV_RL*`/`AV_RN*` past
//!   `buf_size`; `AVProbeData.buf` guarantees `AVPROBE_PADDING_SIZE` (32)
//!   zero bytes, so all byte helpers zero-fill out-of-range reads.
//! * `AV_RN32`/`AV_RN64` are *native-endian* unaligned loads
//!   (`AV_RN32("DVCC")` is `MKTAG` on the little-endian hosts this
//!   workspace targets).
//! * `jpeg_probe` is a marker state machine with `av_fallthrough` chains
//!   (APP0→APP1→APP2…→DQT/COM) and `i += AV_RB16(&b[i+2]) + 1` segment
//!   skips; `TEM`/`JPG` and `c > TEM && c < SOF0` reject.
//! * `png_probe` walks the chunk list and returns
//!   `AVPROBE_SCORE_RETRY` (25) when the bytes after an IEND chunk do not
//!   prefix-match the PNG signature — a CDN-prepended 1x1 PNG behind an
//!   MPEG-TS segment must not outscore the TS demuxer.
//! * `xwd_probe` does *unsigned* `u32` arithmetic: `FFALIGN(width * bpp,
//!   bpad)` wraps at 32 bits before the `>> 3` compare.
//! * `qdraw_probe` reads `b + 520` (guarded by `buf_size >= 528`) but the
//!   second signature test at `b + 8` is *unguarded* (padding reads).
//! * `svg_probe` scans lines with `ff_subtitles_next_line` (a C-string
//!   `strcspn("\r\n")` scan; the probe buffer's zero padding terminates
//!   it) and needs `b < end - 5` before the 4-byte `<svg` compare.
//! * `img_read_probe` scores `AVPROBE_SCORE_MAX` for a numbered
//!   (`%d`) filename, `EXTENSION + 2` for a glob (`*?{`) filename, 0 for
//!   an empty buffer, 5 for `.raw`/`.gif`, else `EXTENSION`.
//! * `find_image_range` probes `start_number .. start_number +
//!   start_index_range` then exponentially searches the last index
//!   (`range >= 1 << 30` aborts); all index arithmetic is C `int`
//!   (wrapping).
//! * `ff_img_read_header` sets `AVFMTCTX_NOHEADER`, derives `is_pipe`
//!   from `AVFMT_NOFILE`, sets the time base from `ts_from_file`
//!   (0 → `framerate.den/framerate.num`, 1 → `1/1`, 2 → `1/1000000000`),
//!   and for `PT_DEFAULT` picks `PT_NONE` when `s1->pb` is set else
//!   `PT_SEQUENCE`.  `PT_NONE` leaves `img_first = img_last =
//!   img_number = 1` (exactly one packet).
//! * `ff_img_read_packet` loops over 3 planes (`split_planes`), reads
//!   `size[i] = avio_size()` (or `frame_size`, or 4096 when a parser is
//!   attached), rejects `(uint64_t)size[i] > INT_MAX - total_size` with
//!   `AVERROR_INVALIDDATA`, marks every packet `AV_PKT_FLAG_KEY`, and
//!   rewinds a looping pipe on `AVERROR_EOF`.
//! * `ts_from_file` stamps packets with the file `st_mtime` (seconds, or
//!   `1000000000*sec + st_mtim.tv_nsec` for level 2) and adds an index
//!   entry `(pos = img_number, timestamp = pts, AVINDEX_KEYFRAME)`.
//! * `export_path_metadata` packs the dictionary
//!   `lavf.image2dec.source_path` / `lavf.image2dec.source_basename`
//!   (insertion order, NUL-separated) into an
//!   `AV_PKT_DATA_STRINGS_METADATA` side data blob.
//! * `img_read_seek` with `ts_from_file` binary-searches the index
//!   (`av_index_search_timestamp`) and restores `img_number` from the
//!   entry's `pos`; otherwise it is pure arithmetic
//!   (`timestamp % (img_last - img_first + 1) + img_first`).
//!
//! # Documented limits
//!
//! * `s1->ctx_flags |= AVFMTCTX_NOHEADER` is a `demux.c` consumer concern
//!   (the local `AVFormatContext` has no `ctx_flags`); skipped.
//! * `s1->video_codec_id` / `s1->audio_codec_id` are `AVFormatContext`
//!   fields the local struct lacks; they are modelled as
//!   [`Img2Demuxer::video_codec_id`] / [`Img2Demuxer::audio_codec_id`].
//! * `s1->io_open` is modelled by `FileIo::open` (plain files only; no
//!   protocol whitelist / nested URLs).
//! * `ffio_rewind_with_probe_data` (non-`CUSTOM_IO` pb) is modelled by
//!   `avio_seek(0, SEEK_SET)`; for a seekable `AvioRead` the effect is
//!   identical.
//! * `avio_feof` on [`FileIo`] is always `false` upstream of this crate;
//!   pipe EOF is detected through the `Ok(0)` read instead.
//! * `glob()` is implemented for the `GLOB_NOCHECK|GLOB_BRACE|
//!   GLOB_NOMAGIC` subset used here (brace expansion, `*`/`?`/`[...]`
//!   component matching, dotfile rule, bytewise sort); no tilde,
//!   escape or `GLOB_MARK`/`GLOB_APPEND` support.
//! * Filenames are assumed valid UTF-8 (`FileIo::open` takes `&str`);
//!   the split-planes last-byte rewrite only fires for ASCII tails.
//! * `InputFormat::probe` cannot see the filename (the crate trait has no
//!   `AVProbeData.filename`), so it calls [`img_read_probe`] with
//!   `None` (always 0).  Use [`img_read_probe`] directly with the
//!   filename, like upstream `av_probe_input_format3`.
//! * `ff_jpegxl_parse_codestream_header` is ported with `meta == NULL`
//!   (the probe's only call shape); every `if (meta)` write is dead code
//!   and removed.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::too_many_lines,
    clippy::unnecessary_cast,
    clippy::unreadable_literal,
    clippy::return_self_not_must_use
)]

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ALIAS_PIX, AV_CODEC_ID_BMP, AV_CODEC_ID_CRI, AV_CODEC_ID_DDS, AV_CODEC_ID_DPX,
    AV_CODEC_ID_EXR, AV_CODEC_ID_GEM, AV_CODEC_ID_GIF, AV_CODEC_ID_JPEG2000, AV_CODEC_ID_JPEGLS,
    AV_CODEC_ID_JPEGXL, AV_CODEC_ID_JPEGXS, AV_CODEC_ID_LJPEG, AV_CODEC_ID_MJPEG,
    AV_CODEC_ID_NONE, AV_CODEC_ID_PAM, AV_CODEC_ID_PBM, AV_CODEC_ID_PCX, AV_CODEC_ID_PFM,
    AV_CODEC_ID_PGM, AV_CODEC_ID_PGMYUV, AV_CODEC_ID_PGX, AV_CODEC_ID_PHM,
    AV_CODEC_ID_PHOTOCD, AV_CODEC_ID_PICTOR, AV_CODEC_ID_PNG, AV_CODEC_ID_PPM,
    AV_CODEC_ID_PSD, AV_CODEC_ID_QDRAW, AV_CODEC_ID_QOI, AV_CODEC_ID_RADIANCE_HDR,
    AV_CODEC_ID_RAWVIDEO, AV_CODEC_ID_RW2, AV_CODEC_ID_SGI, AV_CODEC_ID_SUNRAST,
    AV_CODEC_ID_SVG, AV_CODEC_ID_TIFF, AV_CODEC_ID_VBN, AV_CODEC_ID_WEBP, AV_CODEC_ID_XBM,
    AV_CODEC_ID_XPM, AV_CODEC_ID_XWD, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::{AvioRead, FileIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::demux::need_parsing;
use rustmpeg_format_core::format::{
    AVPROBE_PADDING_SIZE, AVPROBE_SCORE_EXTENSION, AVPROBE_SCORE_MAX, AVPROBE_SCORE_RETRY,
    av_match_ext,
};
use rustmpeg_format_core::seek::{
    AVINDEX_KEYFRAME, SeekStream, av_add_index_entry, av_index_search_timestamp,
};
use rustmpeg_format_core::url::{UrlProtocolRegistry, avio_check};
use rustmpeg_format_core::utils::{av_filename_number_test, ff_bprint_get_frame_filename};
use rustmpeg_util::bprint::AVBPrint;
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA, averror};
use rustmpeg_util::opt::AVDictionary;
use rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;
use rustmpeg_util::{
    AVPacket, AVRational, av_basename, av_log, av_pix_fmt_from_name,
};

/// `AV_LOG_ERROR`.
const AV_LOG_ERROR: i32 = 16;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;
/// `PROBE_BUF_MIN` (libavformat/internal.h).
const PROBE_BUF_MIN: usize = 2048;
/// `AVIO_FLAG_READ`.
const AVIO_FLAG_READ: i32 = 1;
/// `AVFMT_FLAG_CUSTOM_IO`.
const AVFMT_FLAG_CUSTOM_IO: i32 = 0x0080;
/// `AV_PKT_DATA_STRINGS_METADATA`.
const AV_PKT_DATA_STRINGS_METADATA: i32 = 13;
/// `AV_PKT_DATA_NB`.
const AV_PKT_DATA_NB: i32 = 44;
/// `AVERROR(ERANGE)`.
const AVERROR_ERANGE: i32 = averror(34);
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOENT)`.
const AVERROR_ENOENT: i32 = averror(2);
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EIO)`.
const AVERROR_EIO: i32 = averror(5);
/// `SEEK_SET`.
const SEEK_SET: i32 = 0;
/// `SEEK_CUR`.
const SEEK_CUR: i32 = 1;

/// `enum PatternType` (libavformat/img2.h).
pub const PT_GLOB: i32 = 1;
/// `enum PatternType`.
pub const PT_SEQUENCE: i32 = 2;
/// `enum PatternType`.
pub const PT_NONE: i32 = 3;
/// `enum PatternType`.
pub const PT_DEFAULT: i32 = 4;

/// `static const int sizes[][2]` (libavformat/img2dec.c).
const SIZES: [[i32; 2]; 9] = [
    [640, 480],
    [720, 480],
    [720, 576],
    [352, 288],
    [352, 240],
    [160, 128],
    [512, 384],
    [640, 352],
    [640, 240],
];

// ---------------------------------------------------------------------------
// JPEG marker codes (libavcodec/mjpeg.h, enum JpegMarker)
// ---------------------------------------------------------------------------

const JPEG_TEM: u8 = 0x01;
const JPEG_SOF0: u8 = 0xc0;
const JPEG_SOF1: u8 = 0xc1;
const JPEG_SOF2: u8 = 0xc2;
const JPEG_SOF3: u8 = 0xc3;
const JPEG_SOF5: u8 = 0xc5;
const JPEG_SOF6: u8 = 0xc6;
const JPEG_SOF7: u8 = 0xc7;
const JPEG_JPG: u8 = 0xc8;
const JPEG_SOI: u8 = 0xd8;
const JPEG_EOI: u8 = 0xd9;
const JPEG_SOS: u8 = 0xda;
const JPEG_DQT: u8 = 0xdb;
const JPEG_APP0: u8 = 0xe0;
const JPEG_APP1: u8 = 0xe1;
const JPEG_APP2: u8 = 0xe2;
const JPEG_APP15: u8 = 0xef;
const JPEG_COM: u8 = 0xfe;

/// `PNGSIG` (libavcodec/png.h).
const PNG_SIG: u64 = 0x8950_4e47_0d0a_1a0a;
/// `FF_JPEGXL_CODESTREAM_SIGNATURE_LE` (libavcodec/jpegxl.h).
const JPEGXL_CODESTREAM_SIGNATURE_LE: u32 = 0x0aff;
/// `FF_JPEGXL_CONTAINER_SIGNATURE_LE` (libavcodec/jpegxl.h).
const JPEGXL_CONTAINER_SIGNATURE_LE: u64 = 0x204c_584a_0c00_0000;
/// `VBN_MAGIC` (libavcodec/vbn.h).
const VBN_MAGIC: u32 = 0x900d_f11e;
/// `VBN_MAJOR`.
const VBN_MAJOR: u32 = 3;
/// `VBN_MINOR`.
const VBN_MINOR: u32 = 4;
/// `XWD_VERSION` (libavcodec/xwd.h).
const XWD_VERSION: u32 = 7;
/// `XWD_HEADER_SIZE`.
const XWD_HEADER_SIZE: u32 = 100;
/// `XWD_Z_PIXMAP`.
const XWD_Z_PIXMAP: u32 = 2;

/// `AV_RN32("DVCC")` on a little-endian host.
const RN32_DVCC: u32 = u32::from_le_bytes(*b"DVCC");
/// `AV_RN32("SDPX")`.
const RN32_SDPX: u32 = u32::from_le_bytes(*b"SDPX");
/// `AV_RN32("XPDS")`.
const RN32_XPDS: u32 = u32::from_le_bytes(*b"XPDS");
/// `AV_RN32("STTT")`.
const RN32_STTT: u32 = u32::from_le_bytes(*b"STTT");
/// `AV_RN32("TIMG")`.
const RN32_TIMG: u32 = u32::from_le_bytes(*b"TIMG");
/// `AV_RN32("XIMG")`.
const RN32_XIMG: u32 = u32::from_le_bytes(*b"XIMG");
/// `MKTAG('J','F','I','F')`.
const MKTAG_JFIF: u32 = u32::from_le_bytes(*b"JFIF");
/// `MKTAG('E','x','i','f')`.
const MKTAG_EXIF: u32 = u32::from_le_bytes(*b"Exif");
/// `MKBETAG('I','E','N','D')`.
const MKBETAG_IEND: u32 = u32::from_be_bytes(*b"IEND");
/// `MKTAG('8','B','P','S')`.
const MKTAG_8BPS: u32 = u32::from_le_bytes(*b"8BPS");

// ---------------------------------------------------------------------------
// Byte helpers — AV_RB*/AV_RL*/AV_RN* with AVProbeData zero padding
// ---------------------------------------------------------------------------

/// `buf[i]`, zero past the end (the `AVPROBE_PADDING_SIZE` guarantee).
#[inline]
fn b(data: &[u8], i: usize) -> u8 {
    data.get(i).copied().unwrap_or(0)
}

/// `AV_RB16(p)`.
#[inline]
fn rb16(data: &[u8], i: usize) -> u32 {
    (u32::from(b(data, i)) << 8) | u32::from(b(data, i + 1))
}

/// `AV_RL16(p)`.
#[inline]
fn rl16(data: &[u8], i: usize) -> u32 {
    u32::from(b(data, i)) | (u32::from(b(data, i + 1)) << 8)
}

/// `AV_RB32(p)`.
#[inline]
fn rb32(data: &[u8], i: usize) -> u32 {
    (u32::from(b(data, i)) << 24)
        | (u32::from(b(data, i + 1)) << 16)
        | (u32::from(b(data, i + 2)) << 8)
        | u32::from(b(data, i + 3))
}

/// `AV_RL32(p)`.
#[inline]
fn rl32(data: &[u8], i: usize) -> u32 {
    u32::from(b(data, i))
        | (u32::from(b(data, i + 1)) << 8)
        | (u32::from(b(data, i + 2)) << 16)
        | (u32::from(b(data, i + 3)) << 24)
}

/// `AV_RB64(p)`.
#[inline]
fn rb64(data: &[u8], i: usize) -> u64 {
    let mut v = 0u64;
    for k in 0..8 {
        v = (v << 8) | u64::from(b(data, i + k));
    }
    v
}

/// `AV_RL64(p)`.
#[inline]
fn rl64(data: &[u8], i: usize) -> u64 {
    let mut v = 0u64;
    for k in 0..8 {
        v |= u64::from(b(data, i + k)) << (8 * k);
    }
    v
}

/// `AV_RN32(p)`: native-endian unaligned load (little-endian hosts).
#[inline]
fn rn32(data: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b(data, i), b(data, i + 1), b(data, i + 2), b(data, i + 3)])
}

/// `AV_RN64(p)`: native-endian unaligned load (little-endian hosts).
#[inline]
fn rn64(data: &[u8], i: usize) -> u64 {
    let mut v = [0u8; 8];
    for k in 0..8 {
        v[k] = b(data, i + k);
    }
    u64::from_le_bytes(v)
}

/// `av_popcount()` (libavutil/common.h) of a `u32`.
#[inline]
fn av_popcount(v: u32) -> i32 {
    v.count_ones() as i32
}

/// `av_isspace()` (libavutil/avstring.h) byte variant.
#[inline]
fn av_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

// ---------------------------------------------------------------------------
// ff_img_tags / ff_guess_image2_codec (upstream libavformat/img2.c)
// ---------------------------------------------------------------------------

/// `typedef struct IdStrMap { enum AVCodecID id; char str[12]; }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdStrMap {
    /// `enum AVCodecID id`.
    pub id: i32,
    /// `char str[12]`.
    pub str: &'static str,
}

/// Upstream `const IdStrMap ff_img_tags[]` — the `IMG_TAGS(TAG)` X-macro
/// expansion in source order, terminated by `{ AV_CODEC_ID_NONE, "" }`.
///
/// (Upstream this table lives in `libavformat/img2.c`; it is reproduced
/// here so the module is self-contained — the parallel `img2` module
/// carries the same table for the muxer side.)
#[rustfmt::skip]
pub const FF_IMG_TAGS: &[IdStrMap] = &[
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "jpeg" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "jpg" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "jps" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "mpo" },
    IdStrMap { id: AV_CODEC_ID_LJPEG,      str: "ljpg" },
    IdStrMap { id: AV_CODEC_ID_JPEGLS,     str: "jls" },
    IdStrMap { id: AV_CODEC_ID_PNG,        str: "png" },
    IdStrMap { id: AV_CODEC_ID_PNG,        str: "pns" },
    IdStrMap { id: AV_CODEC_ID_PNG,        str: "mng" },
    IdStrMap { id: AV_CODEC_ID_PPM,        str: "ppm" },
    IdStrMap { id: AV_CODEC_ID_PPM,        str: "pnm" },
    IdStrMap { id: AV_CODEC_ID_PGM,        str: "pgm" },
    IdStrMap { id: AV_CODEC_ID_PGMYUV,     str: "pgmyuv" },
    IdStrMap { id: AV_CODEC_ID_PBM,        str: "pbm" },
    IdStrMap { id: AV_CODEC_ID_PAM,        str: "pam" },
    IdStrMap { id: AV_CODEC_ID_PFM,        str: "pfm" },
    IdStrMap { id: AV_CODEC_ID_PHM,        str: "phm" },
    IdStrMap { id: AV_CODEC_ID_CRI,        str: "cri" },
    IdStrMap { id: AV_CODEC_ID_ALIAS_PIX,  str: "pix" },
    IdStrMap { id: AV_CODEC_ID_DDS,        str: "dds" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "mpg1-img" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "mpg2-img" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "mpg4-img" },
    IdStrMap { id: AV_CODEC_ID_RAWVIDEO,   str: "y" },
    IdStrMap { id: AV_CODEC_ID_RAWVIDEO,   str: "raw" },
    IdStrMap { id: AV_CODEC_ID_BMP,        str: "bmp" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "tga" },
    IdStrMap { id: AV_CODEC_ID_TIFF,       str: "tiff" },
    IdStrMap { id: AV_CODEC_ID_TIFF,       str: "tif" },
    IdStrMap { id: AV_CODEC_ID_TIFF,       str: "dng" },
    IdStrMap { id: AV_CODEC_ID_RW2,        str: "rw2" },
    IdStrMap { id: AV_CODEC_ID_SGI,        str: "sgi" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "ptx" },
    IdStrMap { id: AV_CODEC_ID_PHOTOCD,    str: "pcd" },
    IdStrMap { id: AV_CODEC_ID_PCX,        str: "pcx" },
    IdStrMap { id: AV_CODEC_ID_QDRAW,      str: "pic" },
    IdStrMap { id: AV_CODEC_ID_QDRAW,      str: "pct" },
    IdStrMap { id: AV_CODEC_ID_QDRAW,      str: "pict" },
    IdStrMap { id: AV_CODEC_ID_SUNRAST,    str: "sun" },
    IdStrMap { id: AV_CODEC_ID_SUNRAST,    str: "ras" },
    IdStrMap { id: AV_CODEC_ID_SUNRAST,    str: "rs" },
    IdStrMap { id: AV_CODEC_ID_SUNRAST,    str: "im1" },
    IdStrMap { id: AV_CODEC_ID_SUNRAST,    str: "im8" },
    IdStrMap { id: AV_CODEC_ID_SUNRAST,    str: "im24" },
    IdStrMap { id: AV_CODEC_ID_SUNRAST,    str: "im32" },
    IdStrMap { id: AV_CODEC_ID_SUNRAST,    str: "sunras" },
    IdStrMap { id: AV_CODEC_ID_SVG,        str: "svg" },
    IdStrMap { id: AV_CODEC_ID_SVG,        str: "svgz" },
    IdStrMap { id: AV_CODEC_ID_JPEG2000,   str: "j2c" },
    IdStrMap { id: AV_CODEC_ID_JPEG2000,   str: "jp2" },
    IdStrMap { id: AV_CODEC_ID_JPEG2000,   str: "jpc" },
    IdStrMap { id: AV_CODEC_ID_JPEG2000,   str: "j2k" },
    IdStrMap { id: AV_CODEC_ID_DPX,        str: "dpx" },
    IdStrMap { id: AV_CODEC_ID_EXR,        str: "exr" },
    IdStrMap { id: AV_CODEC_ID_PICTOR,     str: "pic" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "yuv10" },
    IdStrMap { id: AV_CODEC_ID_WEBP,       str: "webp" },
    IdStrMap { id: AV_CODEC_ID_XBM,        str: "xbm" },
    IdStrMap { id: AV_CODEC_ID_XPM,        str: "xpm" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "xface" },
    IdStrMap { id: AV_CODEC_ID_XWD,        str: "xwd" },
    IdStrMap { id: AV_CODEC_ID_GEM,        str: "img" },
    IdStrMap { id: AV_CODEC_ID_GEM,        str: "ximg" },
    IdStrMap { id: AV_CODEC_ID_GEM,        str: "timg" },
    IdStrMap { id: AV_CODEC_ID_VBN,        str: "vbn" },
    IdStrMap { id: AV_CODEC_ID_JPEGXL,     str: "jxl" },
    IdStrMap { id: AV_CODEC_ID_JPEGXS,     str: "jxs" },
    IdStrMap { id: AV_CODEC_ID_QOI,        str: "qoi" },
    IdStrMap { id: AV_CODEC_ID_RADIANCE_HDR, str: "hdr" },
    IdStrMap { id: AV_CODEC_ID_MJPEG,      str: "wbmp" },
    // TAG(NONE, ) — the terminator row: { AV_CODEC_ID_NONE, "" }.
    IdStrMap { id: AV_CODEC_ID_NONE,       str: "" },
];

/// `av_tolower()` (libavutil/avstring.h): ASCII-only `A`..`Z` folding.
#[inline]
fn av_tolower(c: u8) -> u8 {
    if (b'A'..=b'Z').contains(&c) {
        c ^ 0x20
    } else {
        c
    }
}

/// `av_strcasecmp()` (libavutil/avstring.c), C-string semantics.
#[must_use]
pub fn av_strcasecmp(a: &[u8], b: &[u8]) -> i32 {
    let mut i = 0usize;
    loop {
        let c1 = av_tolower(a.get(i).copied().unwrap_or(0));
        let c2 = av_tolower(b.get(i).copied().unwrap_or(0));
        if c1 == 0 || c1 != c2 {
            return i32::from(c1) - i32::from(c2);
        }
        i += 1;
    }
}

/// `static enum AVCodecID str2id(const IdStrMap *tags, const char *str)`.
fn str2id(tags: &[IdStrMap], filename: &[u8]) -> i32 {
    let Some(dot) = filename.iter().rposition(|&byte| byte == b'.') else {
        return AV_CODEC_ID_NONE;
    };
    let ext = &filename[dot + 1..];
    for tag in tags {
        if tag.id == AV_CODEC_ID_NONE {
            break;
        }
        if av_strcasecmp(ext, tag.str.as_bytes()) == 0 {
            return tag.id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `enum AVCodecID ff_guess_image2_codec(const char *filename)`
/// (libavformat/img2.c, declared in internal.h).
///
/// `filename` is a C string: the first NUL byte terminates it.  The
/// extension after the *last* `.` is matched case-insensitively against
/// [`FF_IMG_TAGS`] in table order; the first match wins (so `pic` is
/// `AV_CODEC_ID_QDRAW`, never `AV_CODEC_ID_PICTOR`).
#[must_use]
pub fn ff_guess_image2_codec(filename: &[u8]) -> i32 {
    let filename = match filename.iter().position(|&byte| byte == 0) {
        Some(nul) => &filename[..nul],
        None => filename,
    };
    str2id(FF_IMG_TAGS, filename)
}

// ---------------------------------------------------------------------------
// infer_size / find_image_range
// ---------------------------------------------------------------------------

/// `static int infer_size(int *width_ptr, int *height_ptr, int size)`.
///
/// Matches `size` against the `sizes[][2]` table (first row wins) and
/// writes the dimensions.  Returns 0 on match, -1 otherwise.
#[must_use]
pub fn infer_size(width_ptr: &mut i32, height_ptr: &mut i32, size: i32) -> i32 {
    for s in &SIZES {
        // C int multiplication; the table products are small (no overflow).
        if s[0] * s[1] == size {
            *width_ptr = s[0];
            *height_ptr = s[1];
            return 0;
        }
    }
    -1
}

/// `static int find_image_range(int *pfirst_index, int *plast_index,
/// const char *path, int start_index, int start_index_range)`.
///
/// Finds the first existing frame in
/// `start_index .. start_index + start_index_range` (C `int` wrapping
/// arithmetic), then exponentially searches the last existing frame
/// (`range >= 1 << 30` aborts with `AVERROR(EINVAL)`).  Returns
/// `Ok((first, last))` or `Err(AVERROR(EINVAL))`.
///
/// `avio_check` is resolved through `registry` (the built-in `file`
/// protocol by default).
pub fn find_image_range(
    path: &str,
    start_index: i32,
    start_index_range: i32,
    registry: &UrlProtocolRegistry,
) -> Result<(i32, i32), i32> {
    let mut filename = AVBPrint::default();
    // find the first image
    let mut first_index = start_index;
    let end = start_index.wrapping_add(start_index_range);
    while first_index != end {
        filename.av_bprint_clear();
        let ret = ff_bprint_get_frame_filename(&mut filename, path, i64::from(first_index), 0);
        if ret < 0 {
            return Err(ret);
        }
        let name = filename.to_string_lossy();
        if avio_check(&name, AVIO_FLAG_READ, registry) > 0 {
            break;
        }
        first_index = first_index.wrapping_add(1);
    }
    if first_index == end {
        return Err(AVERROR_EINVAL);
    }

    // find the last image
    let mut last_index = first_index;
    loop {
        let mut range: i32 = 0;
        loop {
            let range1 = if range == 0 { 1 } else { range.wrapping_mul(2) };
            filename.av_bprint_clear();
            let ret = ff_bprint_get_frame_filename(
                &mut filename,
                path,
                i64::from(last_index.wrapping_add(range1)),
                0,
            );
            if ret < 0 {
                return Err(ret);
            }
            let name = filename.to_string_lossy();
            if avio_check(&name, AVIO_FLAG_READ, registry) <= 0 {
                break;
            }
            range = range1;
            // just in case...
            if range >= (1 << 30) {
                return Err(AVERROR_EINVAL);
            }
        }
        // we are sure than image last_index + range exists
        if range == 0 {
            break;
        }
        last_index = last_index.wrapping_add(range);
    }
    Ok((first_index, last_index))
}

// ---------------------------------------------------------------------------
// img_read_probe
// ---------------------------------------------------------------------------

/// `static int img_read_probe(const AVProbeData *p)` — the `image2`
/// demuxer probe.
///
/// `filename` is a C string (the first NUL terminates it).  Scores:
/// `AVPROBE_SCORE_MAX` for a numbered (`%d`) name, `EXTENSION + 2` for a
/// glob (`*?{`) name, 0 for an empty buffer, 5 for `.raw`/`.gif`,
/// `EXTENSION` otherwise, 0 when the extension is not an image tag.
#[must_use]
pub fn img_read_probe(data: &[u8], filename: Option<&str>) -> i32 {
    let Some(filename) = filename else {
        return 0;
    };
    // C-string semantics.
    let filename = match filename.as_bytes().iter().position(|&byte| byte == 0) {
        Some(nul) => &filename[..nul],
        None => filename,
    };
    if ff_guess_image2_codec(filename.as_bytes()) != 0 {
        if av_filename_number_test(Some(filename)) != 0 {
            return AVPROBE_SCORE_MAX;
        }
        // p->filename[strcspn(p->filename, "*?{")] — nonzero iff the name
        // contains one of '*', '?', '{'.
        if filename.contains(['*', '?', '{']) {
            return AVPROBE_SCORE_EXTENSION + 2;
        }
        if data.is_empty() {
            return 0;
        }
        if av_match_ext(Some(filename), "raw") != 0 || av_match_ext(Some(filename), "gif") != 0 {
            return 5;
        }
        return AVPROBE_SCORE_EXTENSION;
    }
    0
}

// ---------------------------------------------------------------------------
// The 39 image probes
// ---------------------------------------------------------------------------

/// `static int bmp_probe(const AVProbeData *p)`.
#[must_use]
pub fn bmp_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb16(data, 0) != 0x424d {
        return 0;
    }
    let ihsize = rl32(data, 14) as i32;
    if ihsize < 12 || ihsize > 255 {
        return 0;
    }
    if rn32(data, 6) == 0 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    AVPROBE_SCORE_EXTENSION / 4
}

/// `static int cri_probe(const AVProbeData *p)`.
#[must_use]
pub fn cri_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rl32(data, 0) == 1 && rl32(data, 4) == 4 && rn32(data, 8) == RN32_DVCC {
        return AVPROBE_SCORE_MAX - 1;
    }
    0
}

/// `static int dds_probe(const AVProbeData *p)`.
#[must_use]
pub fn dds_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb64(data, 0) == 0x4444_5320_7c00_0000 && rl32(data, 8) != 0 && rl32(data, 12) != 0 {
        return AVPROBE_SCORE_MAX - 1;
    }
    0
}

/// `static int dpx_probe(const AVProbeData *p)`.
#[must_use]
pub fn dpx_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    let is_big = rn32(data, 0) == RN32_SDPX;
    if data.len() < 0x304 + 8 {
        return 0;
    }
    let w = if is_big { rb32(data, 0x304) } else { rl32(data, 0x304) } as i32;
    let h = if is_big { rb32(data, 0x308) } else { rl32(data, 0x308) } as i32;
    if w <= 0 || h <= 0 {
        return 0;
    }
    if is_big || rn32(data, 0) == RN32_XPDS {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// `static int exr_probe(const AVProbeData *p)`.
#[must_use]
pub fn exr_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rl32(data, 0) == 20000630 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// `static int j2k_probe(const AVProbeData *p)`.
#[must_use]
pub fn j2k_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb64(data, 0) == 0x0000_000c_6a50_2020 || rb32(data, 0) == 0xff4f_ff51 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// `static int jpeg_probe(const AVProbeData *p)` — the JPEG marker
/// state machine (see module docs for the fallthrough chains).
#[must_use]
pub fn jpeg_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb16(data, 0) != 0xffd8 || rb32(data, 0) == 0xffd8_fff7 {
        return 0;
    }
    let mut state: u8 = JPEG_SOI;
    let mut got_header = false;
    let mut i: i32 = 0;
    // b = p->buf + 2; for (i = 0; i < p->buf_size - 3; i++)
    let n = data.len() as i32 - 3;
    while i < n {
        let bi = (i + 2) as usize;
        if b(data, bi) != 0xff {
            i += 1;
            continue;
        }
        let c = b(data, bi + 1);
        match c {
            JPEG_SOI => return 0,
            JPEG_SOF0 | JPEG_SOF1 | JPEG_SOF2 | JPEG_SOF3 | JPEG_SOF5 | JPEG_SOF6
            | JPEG_SOF7 => {
                i = i.wrapping_add(rb16(data, bi + 2) as i32).wrapping_add(1);
                if state != JPEG_SOI {
                    return 0;
                }
                state = JPEG_SOF0;
            }
            JPEG_SOS => {
                i = i.wrapping_add(rb16(data, bi + 2) as i32).wrapping_add(1);
                if state != JPEG_SOF0 && state != JPEG_SOS {
                    return 0;
                }
                state = JPEG_SOS;
            }
            JPEG_EOI => {
                if state != JPEG_SOS {
                    return 0;
                }
                state = JPEG_EOI;
            }
            JPEG_APP0 => {
                if rn32(data, bi + 4) == MKTAG_JFIF {
                    got_header = true;
                }
                // av_fallthrough
                i = i.wrapping_add(rb16(data, bi + 2) as i32).wrapping_add(1);
            }
            JPEG_APP1 => {
                if rn32(data, bi + 4) == MKTAG_EXIF {
                    got_header = true;
                }
                // av_fallthrough
                i = i.wrapping_add(rb16(data, bi + 2) as i32).wrapping_add(1);
            }
            JPEG_APP2..=JPEG_APP15 | JPEG_DQT | JPEG_COM => {
                i = i.wrapping_add(rb16(data, bi + 2) as i32).wrapping_add(1);
            }
            _ => {
                if (c > JPEG_TEM && c < JPEG_SOF0) || c == JPEG_JPG {
                    return 0;
                }
            }
        }
        i += 1;
    }
    if state == JPEG_EOI {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    if state == JPEG_SOS {
        return AVPROBE_SCORE_EXTENSION / 2 + i32::from(got_header);
    }
    AVPROBE_SCORE_EXTENSION / 8 + 1
}

/// `static int jpegls_probe(const AVProbeData *p)`.
#[must_use]
pub fn jpegls_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb32(data, 0) == 0xffd8_fff7 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// `static int jpegxl_probe(const AVProbeData *p)`.
#[must_use]
pub fn jpegxl_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    // ISOBMFF-based container: 0x4a584c20 == "JXL "
    if rl64(data, 0) == JPEGXL_CONTAINER_SIGNATURE_LE {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    // Raw codestreams all start with 0xff0a
    if rl16(data, 0) != JPEGXL_CODESTREAM_SIGNATURE_LE {
        return 0;
    }
    // CONFIG_IMAGE_JPEGXL_PIPE_DEMUXER
    if jpegxl_parse_codestream_header(data, 5).is_ok() {
        return AVPROBE_SCORE_MAX - 2;
    }
    0
}

/// `static int jpegxs_probe(const AVProbeData *p)`.
#[must_use]
pub fn jpegxs_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb32(data, 0) == 0xff10_ff50 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// `static int pcx_probe(const AVProbeData *p)`.
#[must_use]
pub fn pcx_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if data.len() < 128
        || b(data, 0) != 10
        || b(data, 1) > 5
        || b(data, 2) > 1
        || av_popcount(u32::from(b(data, 3))) != 1
        || b(data, 3) > 8
        || rl16(data, 4) > rl16(data, 8)
        || rl16(data, 6) > rl16(data, 10)
        || b(data, 64) != 0
    {
        return 0;
    }
    // b += 73; while (++b < p->buf + 128) if (*b) ...
    let mut i = 74usize;
    while i < 128 {
        if b(data, i) != 0 {
            return AVPROBE_SCORE_EXTENSION / 4;
        }
        i += 1;
    }
    AVPROBE_SCORE_EXTENSION + 1
}

/// `static int qdraw_probe(const AVProbeData *p)`.
#[must_use]
pub fn qdraw_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if data.len() >= 528
        && (rb64(data, 520) & 0xffff_ffff_ffff) == 0x0011_02ff_0c00
        && rb16(data, 520) != 0
        && rb16(data, 518) != 0
    {
        return AVPROBE_SCORE_MAX * 3 / 4;
    }
    if (rb64(data, 8) & 0xffff_ffff_ffff) == 0x0011_02ff_0c00
        && rb16(data, 8) != 0
        && rb16(data, 6) != 0
    {
        return AVPROBE_SCORE_EXTENSION / 4;
    }
    0
}

/// `static int pictor_probe(const AVProbeData *p)`.
#[must_use]
pub fn pictor_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rl16(data, 0) == 0x1234 {
        return AVPROBE_SCORE_EXTENSION / 4;
    }
    0
}

/// `static int png_probe(const AVProbeData *p)`.
#[must_use]
pub fn png_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    let size = data.len() as i32;
    let mut pos: i32 = 8;
    if rb64(data, 0) != PNG_SIG {
        return 0;
    }
    // png_pipe demuxes a sequence of images, so the bytes after a whole
    // image in the buffer have to match another signature as far as the
    // buffer goes.  Anything else is an unrelated payload behind a PNG.
    while size - pos >= 12 {
        let len = rb32(data, pos as usize);
        let tag = rb32(data, pos as usize + 4);
        if len > (size - pos - 12) as u32 {
            break;
        }
        pos = pos.wrapping_add(12).wrapping_add(len as i32);
        if tag == MKBETAG_IEND {
            let n = (size - pos).min(8);
            if n > 0 && ((rb64(data, pos as usize) ^ PNG_SIG) >> (64 - 8 * n as u32)) != 0 {
                return AVPROBE_SCORE_RETRY;
            }
            pos += n;
        }
    }
    AVPROBE_SCORE_MAX - 1
}

/// `static int psd_probe(const AVProbeData *p)`.
#[must_use]
pub fn psd_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    let mut ret = 0;
    if rl32(data, 0) == MKTAG_8BPS {
        ret += 1;
    } else {
        return 0;
    }
    if b(data, 4) == 0 && b(data, 5) == 1 {
        // version 1 is PSD, version 2 is PSB
        ret += 1;
    } else {
        return 0;
    }
    if rl32(data, 6) == 0 && rl16(data, 10) == 0 {
        // reserved must be 0
        ret += 1;
    }
    let color_mode = rb16(data, 24);
    if color_mode <= 9 && color_mode != 5 && color_mode != 6 {
        ret += 1;
    }
    AVPROBE_SCORE_EXTENSION + ret
}

/// `static int sgi_probe(const AVProbeData *p)`.
#[must_use]
pub fn sgi_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb16(data, 0) == 474
        && (b(data, 2) & !1) == 0
        && (b(data, 3) & !3) == 0
        && b(data, 3) != 0
        && (rb16(data, 4) & !7) == 0
        && rb16(data, 4) != 0
    {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// `static int sunrast_probe(const AVProbeData *p)`.
#[must_use]
pub fn sunrast_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb32(data, 0) == 0x59a6_6a95 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// `ff_subtitles_next_line()` (libavformat/subtitles.h) on the probe
/// buffer: a C-string `strcspn(ptr, "\r\n")` scan (the zero padding
/// terminates it), then skip `\r`s and one `\n`.
fn subtitles_next_line(data: &[u8], start: usize) -> usize {
    let mut n = 0usize;
    while start + n < data.len() {
        let c = data[start + n];
        if c == b'\r' || c == b'\n' || c == 0 {
            break;
        }
        n += 1;
    }
    let mut p = start + n;
    while p < data.len() && data[p] == b'\r' {
        p += 1;
        n += 1;
    }
    if p < data.len() && data[p] == b'\n' {
        n += 1;
    }
    n
}

/// `static int svg_probe(const AVProbeData *p)`.
#[must_use]
pub fn svg_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    let end = data.len();
    let mut bi = 0usize;
    while bi < end && av_isspace(b(data, bi)) {
        bi += 1;
    }
    if bi + 5 >= end {
        return 0;
    }
    if data[bi..bi + 4] == *b"<svg" {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    if !(data.starts_with(b"<?xml") || data[bi..bi + 4] == *b"<!--") {
        return 0;
    }
    while bi < end {
        let inc = subtitles_next_line(data, bi);
        if inc == 0 {
            break;
        }
        bi += inc;
        if bi + 4 >= end {
            return 0;
        }
        if data[bi..bi + 4] == *b"<svg" {
            return AVPROBE_SCORE_EXTENSION + 1;
        }
    }
    0
}

/// `static int tiff_probe(const AVProbeData *p)`.
#[must_use]
pub fn tiff_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb32(data, 0) == 0x4949_2a00 || rb32(data, 0) == 0x4d4d_002a {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// `static int rw2_probe(const AVProbeData *p)`.
#[must_use]
pub fn rw2_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb32(data, 0) == 0x4949_5500 && rl32(data, 4) >= 8 {
        return AVPROBE_SCORE_MAX;
    }
    0
}

/// `static int webp_probe(const AVProbeData *p)`.
#[must_use]
pub fn webp_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb32(data, 0) == 0x5249_4646 && rb32(data, 8) == 0x5745_4250 {
        return AVPROBE_SCORE_MAX - 1;
    }
    0
}

/// `static int pnm_magic_check(const AVProbeData *p, int magic)`.
#[must_use]
fn pnm_magic_check(data: &[u8], magic: i32) -> bool {
    b(data, 0) == b'P' && i32::from(b(data, 1)) == magic + i32::from(b'0')
}

/// `static inline int pnm_probe(const AVProbeData *p)`.
#[must_use]
fn pnm_probe(data: &[u8]) -> i32 {
    let mut i = 0usize;
    while b(data, i + 2) == b'\r' {
        i += 1;
    }
    if b(data, i + 2) == b'\n'
        && (b(data, i + 3) == b'#' || (b(data, i + 3) >= b'0' && b(data, i + 3) <= b'9'))
    {
        return AVPROBE_SCORE_EXTENSION + 2;
    }
    0
}

/// `static int pbm_probe(const AVProbeData *p)`.
#[must_use]
pub fn pbm_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if pnm_magic_check(data, 1) || pnm_magic_check(data, 4) {
        return pnm_probe(data);
    }
    0
}

/// `static int pfm_probe(const AVProbeData *p)`.
#[must_use]
pub fn pfm_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if pnm_magic_check(data, i32::from(b'F') - i32::from(b'0'))
        || pnm_magic_check(data, i32::from(b'f') - i32::from(b'0'))
    {
        return pnm_probe(data);
    }
    0
}

/// `static int phm_probe(const AVProbeData *p)`.
#[must_use]
pub fn phm_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if pnm_magic_check(data, i32::from(b'H') - i32::from(b'0'))
        || pnm_magic_check(data, i32::from(b'h') - i32::from(b'0'))
    {
        return pnm_probe(data);
    }
    0
}

/// `static inline int pgmx_probe(const AVProbeData *p)`.
#[must_use]
fn pgmx_probe(data: &[u8]) -> i32 {
    if pnm_magic_check(data, 2) || pnm_magic_check(data, 5) {
        return pnm_probe(data);
    }
    0
}

/// `static int pgm_probe(const AVProbeData *p)` — custom FFmpeg format
/// recognized by file extension.
#[must_use]
pub fn pgm_probe(data: &[u8], filename: Option<&str>) -> i32 {
    let ret = pgmx_probe(data);
    if ret != 0 && av_match_ext(filename, "pgmyuv") == 0 {
        return ret;
    }
    0
}

/// `static int pgmyuv_probe(const AVProbeData *p)`.
#[must_use]
pub fn pgmyuv_probe(data: &[u8], filename: Option<&str>) -> i32 {
    let ret = pgmx_probe(data);
    if ret != 0 && av_match_ext(filename, "pgmyuv") != 0 {
        return ret;
    }
    0
}

/// `static int pgx_probe(const AVProbeData *p)`.
#[must_use]
pub fn pgx_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if data.starts_with(b"PG ML ") {
        return AVPROBE_SCORE_EXTENSION + 1;
    }
    0
}

/// `static int ppm_probe(const AVProbeData *p)`.
#[must_use]
pub fn ppm_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if pnm_magic_check(data, 3) || pnm_magic_check(data, 6) {
        return pnm_probe(data);
    }
    0
}

/// `static int pam_probe(const AVProbeData *p)`.
#[must_use]
pub fn pam_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if pnm_magic_check(data, 7) {
        return pnm_probe(data);
    }
    0
}

/// `static int hdr_probe(const AVProbeData *p)`.
#[must_use]
pub fn hdr_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if data.starts_with(b"#?RADIANCE\n") || data.starts_with(b"#?RGBE\n") {
        return AVPROBE_SCORE_MAX;
    }
    0
}

/// `static int xbm_probe(const AVProbeData *p)`.
#[must_use]
pub fn xbm_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if data.starts_with(b"/* XBM X10 format */") {
        return AVPROBE_SCORE_MAX;
    }
    if data.starts_with(b"#define") {
        return AVPROBE_SCORE_MAX - 1;
    }
    0
}

/// `static int xpm_probe(const AVProbeData *p)`.
#[must_use]
pub fn xpm_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb64(data, 0) == 0x2f2a_2058_504d_202a && b(data, 8) == b'/' {
        return AVPROBE_SCORE_MAX - 1;
    }
    0
}

/// `static int xwd_probe(const AVProbeData *p)` — unsigned `u32`
/// arithmetic throughout (see module docs).
#[must_use]
pub fn xwd_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if data.len() < XWD_HEADER_SIZE as usize
        || rb32(data, 0) < XWD_HEADER_SIZE
        || rb32(data, 4) != XWD_VERSION
        || rb32(data, 8) != XWD_Z_PIXMAP
        || rb32(data, 12) > 32
        || rb32(data, 12) == 0
        || rb32(data, 16) == 0
        || rb32(data, 20) == 0
        || rb32(data, 28) > 1
        || (rb32(data, 32) & !56u32) != 0
        || av_popcount(rb32(data, 32)) != 1
        || rb32(data, 36) > 1
        || (rb32(data, 40) & !56u32) != 0
        || av_popcount(rb32(data, 40)) != 1
        || rb32(data, 44) > 32
        || rb32(data, 44) == 0
        || rb32(data, 68) > 256
    {
        return 0;
    }
    let width = rb32(data, 16);
    let bpad = rb32(data, 40);
    let bpp = rb32(data, 44);
    let lsize = rb32(data, 48);
    // FFALIGN(width * bpp, bpad) >> 3 with 32-bit unsigned wrapping.
    let align = width
        .wrapping_mul(bpp)
        .wrapping_add(bpad.wrapping_sub(1))
        & !(bpad - 1);
    if lsize < align >> 3 {
        return 0;
    }
    AVPROBE_SCORE_MAX / 2 + 1
}

/// `static int gif_probe(const AVProbeData *p)`.
#[must_use]
pub fn gif_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    // check magick
    if !data.starts_with(b"GIF87a") && !data.starts_with(b"GIF89a") {
        return 0;
    }
    // width or height contains zero?
    if rl16(data, 6) == 0 || rl16(data, 8) == 0 {
        return 0;
    }
    AVPROBE_SCORE_MAX - 1
}

/// `static int photocd_probe(const AVProbeData *p)`.
#[must_use]
pub fn photocd_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if data.starts_with(b"PCD_OPA") {
        return AVPROBE_SCORE_MAX - 1;
    }
    if data.len() < 0x807 || &data[0x800..0x807] != b"PCD_IPI" {
        return 0;
    }
    AVPROBE_SCORE_MAX - 1
}

/// `static int qoi_probe(const AVProbeData *p)`.
#[must_use]
pub fn qoi_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if !data.starts_with(b"qoif") {
        return 0;
    }
    if rb32(data, 4) == 0 || rb32(data, 8) == 0 {
        return 0;
    }
    if b(data, 12) != 3 && b(data, 12) != 4 {
        return 0;
    }
    if b(data, 13) > 1 {
        return 0;
    }
    AVPROBE_SCORE_MAX - 1
}

/// `static int gem_probe(const AVProbeData *p)`.
#[must_use]
pub fn gem_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rb16(data, 0) >= 1
        && rb16(data, 0) <= 3
        && rb16(data, 2) >= 8
        && rb16(data, 2) <= 779
        && rb16(data, 4) > 0
        && rb16(data, 4) <= 32
        && rb16(data, 6) > 0
        && rb16(data, 6) <= 8
        && rb16(data, 8) != 0
        && rb16(data, 10) != 0
        && rb16(data, 12) != 0
        && rb16(data, 14) != 0
    {
        if rn32(data, 16) == RN32_STTT || rn32(data, 16) == RN32_TIMG || rn32(data, 16) == RN32_XIMG
        {
            return AVPROBE_SCORE_EXTENSION + 1;
        }
        return AVPROBE_SCORE_EXTENSION / 4;
    }
    0
}

/// `static int vbn_probe(const AVProbeData *p)`.
#[must_use]
pub fn vbn_probe(data: &[u8], _filename: Option<&str>) -> i32 {
    if rl32(data, 0) == VBN_MAGIC && rl32(data, 4) == VBN_MAJOR && rl32(data, 8) == VBN_MINOR {
        return AVPROBE_SCORE_MAX - 1;
    }
    0
}

// ---------------------------------------------------------------------------
// JPEG XL codestream header parser (libavcodec/jpegxl_parse.c)
//
// Ported with meta == NULL (the only shape jpegxl_probe uses): every
// `if (meta)` write is dead code and removed.  The bitstream is the
// little-endian checked-mode GetBitContext (BITSTREAM_READER_LE,
// UNCHECKED_BITSTREAM_READER 0).
// ---------------------------------------------------------------------------

/// `JPEGXL_CT_ALPHA` etc. (libavcodec/jpegxl.h).
const JPEGXL_CT_ALPHA: u32 = 0;
const JPEGXL_CT_SPOT_COLOR: u32 = 2;
const JPEGXL_CT_BLACK: u32 = 4;
const JPEGXL_CT_CFA: u32 = 5;
const JPEGXL_CS_RGB: i32 = 0;
const JPEGXL_CS_GRAY: i32 = 1;
const JPEGXL_CS_XYB: i32 = 2;
const JPEGXL_WP_D65: i32 = 1;
const JPEGXL_WP_CUSTOM: i32 = 2;
const JPEGXL_PR_SRGB: i32 = 1;
const JPEGXL_PR_CUSTOM: i32 = 2;
const JPEGXL_TR_SRGB: i32 = 13;

/// LE `get_bits()`.
#[inline]
fn jxl_get_bits(gb: &mut GetBitContext<'_>, n: i32) -> u32 {
    gb.get_bits_le(n)
}

/// LE `get_bits1()`.
#[inline]
fn jxl_get_bits1(gb: &mut GetBitContext<'_>) -> u32 {
    gb.get_bits_le(1)
}

/// LE `get_bits_long()`.
#[inline]
fn jxl_get_bits_long(gb: &mut GetBitContext<'_>, n: i32) -> u32 {
    gb.get_bits_le(n)
}

/// `jxl_u32()`: read a `U32(c_i + u(u_i))`.
#[allow(clippy::too_many_arguments)]
fn jxl_u32(
    gb: &mut GetBitContext<'_>,
    c0: u32,
    c1: u32,
    c2: u32,
    c3: u32,
    u0: u32,
    u1: u32,
    u2: u32,
    u3: u32,
) -> u32 {
    let constants = [c0, c1, c2, c3];
    let ubits = [u0, u1, u2, u3];
    let choice = jxl_get_bits(gb, 2) as usize;
    let mut ret = constants[choice];
    if ubits[choice] != 0 {
        ret = ret.wrapping_add(jxl_get_bits_long(gb, ubits[choice] as i32));
    }
    ret
}

/// `jxl_enum()`.
fn jxl_enum(gb: &mut GetBitContext<'_>) -> u32 {
    jxl_u32(gb, 0, 1, 2, 18, 0, 0, 4, 6)
}

/// `jxl_u64()`.
fn jxl_u64(gb: &mut GetBitContext<'_>) -> u64 {
    let mut shift: u32 = 12;
    match jxl_get_bits(gb, 2) {
        1 => 1 + u64::from(jxl_get_bits(gb, 4)),
        2 => 17 + u64::from(jxl_get_bits(gb, 8)),
        3 => {
            let mut r = u64::from(jxl_get_bits(gb, 12));
            while jxl_get_bits1(gb) != 0 {
                if shift < 60 {
                    r |= u64::from(jxl_get_bits(gb, 8)) << shift;
                    shift += 8;
                } else {
                    r |= u64::from(jxl_get_bits(gb, 4)) << shift;
                    break;
                }
            }
            r
        }
        _ => 0,
    }
}

/// `jpegxl_width_from_ratio()`.
fn jpegxl_width_from_ratio(height: u32, ratio: i32) -> u32 {
    let height64 = u64::from(height);
    match ratio {
        1 => height,
        2 => ((height64 * 12) / 10) as u32,
        3 => ((height64 * 4) / 3) as u32,
        4 => ((height64 * 3) / 2) as u32,
        5 => ((height64 * 16) / 9) as u32,
        6 => ((height64 * 5) / 4) as u32,
        7 => (height64 * 2) as u32,
        _ => 0,
    }
}

/// `jpegxl_read_size_header()` (meta writes removed).
fn jpegxl_read_size_header(gb: &mut GetBitContext<'_>, validate: i32) -> Result<(), i32> {
    let mut width;
    let height;
    if jxl_get_bits1(gb) != 0 {
        // small size header
        height = (jxl_get_bits(gb, 5) + 1) << 3;
        width = jpegxl_width_from_ratio(height, jxl_get_bits(gb, 3) as i32);
        if width == 0 {
            width = (jxl_get_bits(gb, 5) + 1) << 3;
        }
    } else {
        // large size header
        height = 1u32.wrapping_add(jxl_u32(gb, 0, 0, 0, 0, 9, 13, 18, 30));
        width = jpegxl_width_from_ratio(height, jxl_get_bits(gb, 3) as i32);
        if width == 0 {
            width = 1u32.wrapping_add(jxl_u32(gb, 0, 0, 0, 0, 9, 13, 18, 30));
        }
    }
    if validate != 0
        && (width > (1 << 18)
            || height > (1 << 18)
            || (width >> 4).wrapping_mul(height >> 4) > (1 << 20))
    {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `jpegxl_read_preview_header()` (meta writes removed).
fn jpegxl_read_preview_header(gb: &mut GetBitContext<'_>, validate: i32) -> Result<(), i32> {
    let mut width;
    let height;
    if jxl_get_bits1(gb) != 0 {
        // coded height and width divided by eight
        height = jxl_u32(gb, 16, 32, 1, 33, 0, 0, 5, 9).wrapping_shl(3);
        width = jpegxl_width_from_ratio(height, jxl_get_bits(gb, 3) as i32);
        if width == 0 {
            width = jxl_u32(gb, 16, 32, 1, 33, 0, 0, 5, 9).wrapping_shl(3);
        }
    } else {
        // full height and width coded
        height = jxl_u32(gb, 1, 65, 321, 1345, 6, 8, 10, 12);
        width = jpegxl_width_from_ratio(height, jxl_get_bits(gb, 3) as i32);
        if width == 0 {
            width = jxl_u32(gb, 1, 65, 321, 1345, 6, 8, 10, 12);
        }
    }
    if validate != 0 && (width > 4096 || height > 4096) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `jpegxl_get_bit_depth()` (meta writes removed).
fn jpegxl_get_bit_depth(gb: &mut GetBitContext<'_>) {
    if jxl_get_bits1(gb) != 0 {
        // float samples
        let _bit_depth = jxl_u32(gb, 32, 16, 24, 1, 0, 0, 0, 6); // mantissa
        gb.skip_bits_long(4); // exponent
    } else {
        // integer samples
        let _bit_depth = jxl_u32(gb, 8, 10, 12, 1, 0, 0, 0, 6);
    }
}

/// `jpegxl_read_extra_channel_info()` (meta writes removed).
fn jpegxl_read_extra_channel_info(gb: &mut GetBitContext<'_>, validate: i32) -> Result<(), i32> {
    let default_alpha = jxl_get_bits1(gb);
    let mut alpha_associated = 0;
    let ch_type: u32;
    let mut name_len: u32 = 0;

    if default_alpha == 0 {
        let t = jxl_enum(gb);
        if validate != 0 && t > 63 {
            return Err(AVERROR_INVALIDDATA); // enum types cannot be 64+
        }
        if validate != 0 && validate < 10 && t == JPEGXL_CT_BLACK {
            return Err(AVERROR_INVALIDDATA);
        }
        jpegxl_get_bit_depth(gb);
        jxl_u32(gb, 0, 3, 4, 1, 0, 0, 0, 3); // dim-shift
        // max of name_len is 1071 = 48 + 2^10 - 1
        name_len = 8u32.wrapping_mul(jxl_u32(gb, 0, 0, 16, 48, 0, 4, 5, 10));
        ch_type = t;
    } else {
        ch_type = JPEGXL_CT_ALPHA;
    }

    // C compares `int get_bits_left()` with `uint32_t name_len`: the int is
    // converted to unsigned, so a negative bits_left never triggers this.
    if (gb.bits_left() as u32) < name_len {
        return Err(rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL);
    }

    // skip over the name
    gb.skip_bits_long(name_len as i32);

    if default_alpha == 0 && ch_type == JPEGXL_CT_ALPHA {
        alpha_associated = jxl_get_bits1(gb) as i32;
    }
    let _ = alpha_associated;

    if ch_type == JPEGXL_CT_SPOT_COLOR {
        gb.skip_bits_long(16 * 4);
    }

    if ch_type == JPEGXL_CT_CFA {
        jxl_u32(gb, 1, 0, 3, 19, 0, 2, 4, 8);
    }
    Ok(())
}

/// `jpegxl_skip_extensions()`.
fn jpegxl_skip_extensions(gb: &mut GetBitContext<'_>) -> Result<(), i32> {
    let extensions = jxl_u64(gb);
    let mut extensions_len: u64 = 0;

    if gb.bits_left() <= 0 {
        return Err(rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL);
    }
    if extensions == 0 {
        return Ok(());
    }
    for i in 0..64 {
        if extensions & (1u64 << i) != 0 {
            extensions_len = extensions_len.wrapping_add(jxl_u64(gb));
        }
        if gb.bits_left() <= 0 {
            return Err(rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL);
        }
    }
    // C: int bits_left converted to uint64_t in the comparison.
    if extensions_len > i32::MAX as u64 || (gb.bits_left() as i64 as u64) <= extensions_len {
        return Err(rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL);
    }
    gb.skip_bits_long(extensions_len as i32);
    Ok(())
}

/// `ff_jpegxl_parse_codestream_header(buf, buflen, NULL, validate)`:
/// returns the number of bits consumed, or an `AVERROR`.
fn jpegxl_parse_codestream_header(buf: &[u8], validate: i32) -> Result<i32, i32> {
    // `init_get_bits8` rejects buffers larger than INT_MAX/8 bits.
    if buf.len() > i32::MAX as usize / 8 {
        return Err(AVERROR_EINVAL);
    }
    let mut gb = GetBitContext::init_get_bits(buf);

    let mut extra_fields = 0;
    let mut xyb_encoded = 1;
    let mut have_icc_profile = 0;
    let mut animation_offset = 0;
    let mut have_timecodes = 0;

    let mut primaries: i32 = JPEGXL_PR_SRGB;
    let mut trc: i32 = JPEGXL_TR_SRGB + (1 << 24);
    let mut white_point: i32 = JPEGXL_WP_D65;
    let mut color_space: i32 = JPEGXL_CS_RGB;
    let mut tb = (0i32, 0i32);
    let mut num_extra_channels: u32 = 0;

    if jxl_get_bits(&mut gb, 16) != JPEGXL_CODESTREAM_SIGNATURE_LE && validate != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    jpegxl_read_size_header(&mut gb, validate)?;

    let all_default = jxl_get_bits1(&mut gb);
    if all_default == 0 {
        extra_fields = jxl_get_bits1(&mut gb) as i32;
    }

    if extra_fields != 0 {
        let orientation = jxl_get_bits(&mut gb, 3);
        let _ = orientation; // meta == NULL: the FFSWAP is dead

        // intrinsic size: any size header here is valid, but as it is
        // variable length we have to read it
        if jxl_get_bits1(&mut gb) != 0 {
            jpegxl_read_size_header(&mut gb, 0)?;
        }

        // preview header
        if jxl_get_bits1(&mut gb) != 0 {
            jpegxl_read_preview_header(&mut gb, 0)?;
        }

        // animation header
        if jxl_get_bits1(&mut gb) != 0 {
            animation_offset = gb.get_bits_count();
            tb.1 = jxl_u32(&mut gb, 100, 1000, 1, 1, 0, 0, 10, 30) as i32;
            tb.0 = jxl_u32(&mut gb, 1, 1001, 1, 1, 0, 0, 8, 10) as i32;
            jxl_u32(&mut gb, 0, 0, 0, 0, 0, 3, 16, 32);
            have_timecodes = jxl_get_bits1(&mut gb) as i32;
        }
    }
    let _ = (animation_offset, have_timecodes, tb); // meta == NULL

    if gb.bits_left() <= 0 {
        return Err(rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL);
    }

    if all_default == 0 {
        jpegxl_get_bit_depth(&mut gb);

        // modular_16bit_buffers must equal 1
        if jxl_get_bits1(&mut gb) == 0 && validate != 0 && validate < 10 {
            return Err(AVERROR_INVALIDDATA);
        }

        num_extra_channels = jxl_u32(&mut gb, 0, 1, 2, 1, 0, 0, 4, 12);
        if num_extra_channels > 4 && validate != 0 && validate < 10 {
            return Err(AVERROR_INVALIDDATA);
        }
        for _ in 0..num_extra_channels {
            jpegxl_read_extra_channel_info(&mut gb, validate)?;
            if gb.bits_left() <= 0 {
                return Err(rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL);
            }
        }

        xyb_encoded = jxl_get_bits1(&mut gb) as i32;

        // color encoding bundle
        if jxl_get_bits1(&mut gb) == 0 {
            have_icc_profile = jxl_get_bits1(&mut gb) as i32;
            color_space = jxl_enum(&mut gb) as i32;
            if color_space > 63 && validate != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if have_icc_profile == 0 {
                if color_space != JPEGXL_CS_XYB {
                    white_point = jxl_enum(&mut gb) as i32;
                    if white_point > 63 && validate != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if white_point == JPEGXL_WP_CUSTOM {
                        // ux and uy values
                        jxl_u32(&mut gb, 0, 524288, 1048576, 2097152, 19, 19, 20, 21);
                        jxl_u32(&mut gb, 0, 524288, 1048576, 2097152, 19, 19, 20, 21);
                    }
                    if color_space != JPEGXL_CS_GRAY {
                        // primaries
                        primaries = jxl_enum(&mut gb) as i32;
                        if primaries > 63 && validate != 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if primaries == JPEGXL_PR_CUSTOM {
                            // ux/uy values for r,g,b
                            for _ in 0..6 {
                                jxl_u32(&mut gb, 0, 524288, 1048576, 2097152, 19, 19, 20, 21);
                                if gb.bits_left() <= 0 {
                                    return Err(
                                        rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL
                                    );
                                }
                            }
                        }
                    }
                }

                // transfer characteristics
                if jxl_get_bits1(&mut gb) != 0 {
                    // gamma
                    trc = jxl_get_bits(&mut gb, 24) as i32;
                } else {
                    // transfer function
                    trc = jxl_enum(&mut gb) as i32;
                    if trc > 63 && validate != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    trc += 1 << 24;
                }

                // rendering intent
                if jxl_enum(&mut gb) > 63 && validate != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }

        // tone mapping bundle
        if extra_fields != 0 && jxl_get_bits1(&mut gb) == 0 {
            gb.skip_bits_long(16 + 16 + 1 + 16);
        }

        jpegxl_skip_extensions(&mut gb)?;
    }

    let _ = (xyb_encoded, have_icc_profile, color_space, primaries, white_point, trc);
    let _ = num_extra_channels;

    // default transform
    if jxl_get_bits1(&mut gb) == 0 {
        // opsin inverse matrix
        if xyb_encoded != 0 && jxl_get_bits1(&mut gb) == 0 {
            gb.skip_bits_long(16 * 16);
        }
        // cw_mask and default weights
        if jxl_get_bits1(&mut gb) != 0 {
            gb.skip_bits_long(16 * 15);
        }
        if jxl_get_bits1(&mut gb) != 0 {
            gb.skip_bits_long(16 * 55);
        }
        if jxl_get_bits1(&mut gb) != 0 {
            gb.skip_bits_long(16 * 210);
        }
    }

    if have_icc_profile == 0 {
        let bits_remaining = 7 - ((gb.get_bits_count() - 1) & 0x7);
        if bits_remaining != 0 && jxl_get_bits(&mut gb, bits_remaining) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
    }

    if gb.bits_left() < 0 {
        return Err(rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL);
    }

    Ok(gb.get_bits_count())
}

// ---------------------------------------------------------------------------
// glob() — the GLOB_NOCHECK|GLOB_BRACE|GLOB_NOMAGIC subset used by
// pattern_type = PT_GLOB (see module docs for the limits).
// ---------------------------------------------------------------------------

/// `glob()` with `GLOB_NOCHECK|GLOB_BRACE|GLOB_NOMAGIC`: expand the
/// pattern and return the sorted (bytewise, like the C locale) matches;
/// when nothing matches, return the original pattern (NOCHECK).
fn glob_image2(pattern: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for alt in expand_braces(pattern) {
        if !has_magic(&alt) {
            // GLOB_NOMAGIC: no magic characters, add as-is.
            out.push(alt);
        } else {
            out.extend(glob_walk(&alt));
        }
    }
    if out.is_empty() {
        // GLOB_NOCHECK: return the original pattern.
        out.push(pattern.to_string());
    }
    out.sort();
    out
}

/// `glob_pattern_p()`-style magic test: `*`, `?` or `[`.
fn has_magic(s: &str) -> bool {
    s.bytes().any(|c| matches!(c, b'*' | b'?' | b'['))
}

/// Recursive `{a,b[,c]}` brace expansion (GLOB_BRACE).  Unbalanced
/// braces are kept literal.
fn expand_braces(pattern: &str) -> Vec<String> {
    let Some(open) = pattern.find('{') else {
        return vec![pattern.to_string()];
    };
    // Find the matching close brace at depth 1 and the top-level commas.
    let bytes = pattern.as_bytes();
    let mut depth = 0i32;
    let mut close = None;
    let mut commas: Vec<usize> = Vec::new();
    for (i, &c) in bytes.iter().enumerate().skip(open) {
        match c {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            }
            b',' if depth == 1 => commas.push(i),
            _ => {}
        }
    }
    let Some(close) = close else {
        return vec![pattern.to_string()];
    };
    let prefix = &pattern[..open];
    let suffix = &pattern[close + 1..];
    let mut alts: Vec<String> = Vec::new();
    let mut start = open + 1;
    for &comma in commas.iter().chain(std::iter::once(&close)) {
        let inner = &pattern[start..comma];
        for expanded in expand_braces(inner) {
            let mut full = String::with_capacity(prefix.len() + expanded.len() + suffix.len());
            full.push_str(prefix);
            full.push_str(&expanded);
            full.push_str(suffix);
            // The remainder may contain more braces.
            alts.extend(expand_braces(&full));
        }
        start = comma + 1;
    }
    alts
}

/// One pathname component matched against a directory entry name
/// (`fnmatch` without FNM_PATHNAME): `*`, `?`, `[...]`, `[!...]`,
/// backslash escape.
fn fnmatch_component(pat: &[u8], name: &[u8]) -> bool {
    let mut pi = 0usize;
    let mut ni = 0usize;
    // Backtracking state for '*'.
    let mut star: Option<(usize, usize)> = None;
    while ni < name.len() {
        if pi < pat.len() {
            match pat[pi] {
                b'?' => {
                    pi += 1;
                    ni += 1;
                    continue;
                }
                b'*' => {
                    star = Some((pi + 1, ni));
                    pi += 1;
                    continue;
                }
                b'[' => {
                    if let Some((matched, next)) = match_class(pat, pi, name[ni]) {
                        if matched {
                            pi = next;
                            ni += 1;
                            continue;
                        }
                    } else if name[ni] == b'[' {
                        // Unterminated '[' is a literal.
                        pi += 1;
                        ni += 1;
                        continue;
                    }
                }
                b'\\' if pi + 1 < pat.len() => {
                    if name[ni] == pat[pi + 1] {
                        pi += 2;
                        ni += 1;
                        continue;
                    }
                }
                c => {
                    if c == name[ni] {
                        pi += 1;
                        ni += 1;
                        continue;
                    }
                }
            }
        }
        // Mismatch: backtrack to the last '*'.
        if let Some((sp, sn)) = star {
            pi = sp;
            ni = sn + 1;
            star = Some((sp, ni));
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

/// `[...]` character class at `pat[pi] == b'['`.  Returns
/// `Some((matched, index_after_class))`, or `None` when unterminated.
fn match_class(pat: &[u8], pi: usize, c: u8) -> Option<(bool, usize)> {
    let mut i = pi + 1;
    let negate = i < pat.len() && (pat[i] == b'!' || pat[i] == b'^');
    if negate {
        i += 1;
    }
    let mut matched = false;
    let mut first = true;
    while i < pat.len() {
        if pat[i] == b']' && !first {
            return Some((matched ^ negate, i + 1));
        }
        first = false;
        let lo = if pat[i] == b'\\' && i + 1 < pat.len() {
            i += 1;
            pat[i]
        } else {
            pat[i]
        };
        if i + 2 < pat.len() && pat[i + 1] == b'-' && pat[i + 2] != b']' {
            let hi = if pat[i + 2] == b'\\' && i + 3 < pat.len() {
                pat[i + 3]
            } else {
                pat[i + 2]
            };
            if lo <= c && c <= hi {
                matched = true;
            }
            i += if hi == pat[i + 2] && pat[i + 2] == b'\\' {
                4
            } else {
                3
            };
        } else {
            if c == lo {
                matched = true;
            }
            i += 1;
        }
    }
    None
}

/// Join a directory base and a name like the C pathname walk.
fn join_path(base: &str, name: &str) -> String {
    if base.is_empty() {
        name.to_string()
    } else if base.ends_with('/') {
        format!("{base}{name}")
    } else {
        format!("{base}/{name}")
    }
}

/// Filesystem walk for one brace-expanded pattern.
fn glob_walk(pattern: &str) -> Vec<String> {
    let absolute = pattern.starts_with('/');
    let components: Vec<&str> = pattern.split('/').filter(|c| !c.is_empty()).collect();
    let mut paths: Vec<String> = vec![if absolute { "/".to_string() } else { String::new() }];
    for comp in components {
        let mut next: Vec<String> = Vec::new();
        for base in &paths {
            if has_magic(comp) {
                let dir = if base.is_empty() { "." } else { base.as_str() };
                if let Ok(rd) = std::fs::read_dir(dir) {
                    let mut names: Vec<String> = rd
                        .filter_map(|e| e.ok())
                        .map(|e| e.file_name().to_string_lossy().into_owned())
                        .collect();
                    names.sort();
                    for name in names {
                        // A leading dot must be matched by an explicit dot.
                        if name.starts_with('.') && !comp.starts_with('.') {
                            continue;
                        }
                        if fnmatch_component(comp.as_bytes(), name.as_bytes()) {
                            next.push(join_path(base, &name));
                        }
                    }
                }
            } else {
                let joined = join_path(base, comp);
                if std::path::Path::new(&joined).exists() {
                    next.push(joined);
                }
            }
        }
        paths = next;
    }
    paths
}

// ---------------------------------------------------------------------------
// The demuxer
// ---------------------------------------------------------------------------

/// One `IMAGEAUTO_DEMUXER` descriptor (the `xxx_pipe` family).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImagePipeDesc {
    /// `ff_image_xxx_pipe_demuxer.p.name` (e.g. `"bmp_pipe"`).
    pub name: &'static str,
    /// `p.long_name` (e.g. `"piped bmp sequence"`).
    pub long_name: &'static str,
    /// `read_probe` callback.
    pub probe: fn(&[u8], Option<&str>) -> i32,
    /// `raw_codec_id`.
    pub raw_codec_id: i32,
}

/// The 39 `IMAGEAUTO_DEMUXER` instantiations, in `demuxer_list.c`
/// registration order (the order the `av_demuxer_iterate` probe loops
/// observe).
pub const IMAGE_PIPE_DEMUXERS: &[ImagePipeDesc] = &[
    ImagePipeDesc { name: "bmp_pipe",     long_name: "piped bmp sequence",     probe: bmp_probe,     raw_codec_id: AV_CODEC_ID_BMP },
    ImagePipeDesc { name: "cri_pipe",     long_name: "piped cri sequence",     probe: cri_probe,     raw_codec_id: AV_CODEC_ID_CRI },
    ImagePipeDesc { name: "dds_pipe",     long_name: "piped dds sequence",     probe: dds_probe,     raw_codec_id: AV_CODEC_ID_DDS },
    ImagePipeDesc { name: "dpx_pipe",     long_name: "piped dpx sequence",     probe: dpx_probe,     raw_codec_id: AV_CODEC_ID_DPX },
    ImagePipeDesc { name: "exr_pipe",     long_name: "piped exr sequence",     probe: exr_probe,     raw_codec_id: AV_CODEC_ID_EXR },
    ImagePipeDesc { name: "gem_pipe",     long_name: "piped gem sequence",     probe: gem_probe,     raw_codec_id: AV_CODEC_ID_GEM },
    ImagePipeDesc { name: "gif_pipe",     long_name: "piped gif sequence",     probe: gif_probe,     raw_codec_id: AV_CODEC_ID_GIF },
    ImagePipeDesc { name: "hdr_pipe",     long_name: "piped hdr sequence",     probe: hdr_probe,     raw_codec_id: AV_CODEC_ID_RADIANCE_HDR },
    ImagePipeDesc { name: "j2k_pipe",     long_name: "piped j2k sequence",     probe: j2k_probe,     raw_codec_id: AV_CODEC_ID_JPEG2000 },
    ImagePipeDesc { name: "jpeg_pipe",    long_name: "piped jpeg sequence",    probe: jpeg_probe,    raw_codec_id: AV_CODEC_ID_MJPEG },
    ImagePipeDesc { name: "jpegls_pipe",  long_name: "piped jpegls sequence",  probe: jpegls_probe,  raw_codec_id: AV_CODEC_ID_JPEGLS },
    ImagePipeDesc { name: "jpegxl_pipe",  long_name: "piped jpegxl sequence",  probe: jpegxl_probe,  raw_codec_id: AV_CODEC_ID_JPEGXL },
    ImagePipeDesc { name: "jpegxs_pipe",  long_name: "piped jpegxs sequence",  probe: jpegxs_probe,  raw_codec_id: AV_CODEC_ID_JPEGXS },
    ImagePipeDesc { name: "pam_pipe",     long_name: "piped pam sequence",     probe: pam_probe,     raw_codec_id: AV_CODEC_ID_PAM },
    ImagePipeDesc { name: "pbm_pipe",     long_name: "piped pbm sequence",     probe: pbm_probe,     raw_codec_id: AV_CODEC_ID_PBM },
    ImagePipeDesc { name: "pcx_pipe",     long_name: "piped pcx sequence",     probe: pcx_probe,     raw_codec_id: AV_CODEC_ID_PCX },
    ImagePipeDesc { name: "pfm_pipe",     long_name: "piped pfm sequence",     probe: pfm_probe,     raw_codec_id: AV_CODEC_ID_PFM },
    ImagePipeDesc { name: "pgmyuv_pipe",  long_name: "piped pgmyuv sequence",  probe: pgmyuv_probe,  raw_codec_id: AV_CODEC_ID_PGMYUV },
    ImagePipeDesc { name: "pgm_pipe",     long_name: "piped pgm sequence",     probe: pgm_probe,     raw_codec_id: AV_CODEC_ID_PGM },
    ImagePipeDesc { name: "pgx_pipe",     long_name: "piped pgx sequence",     probe: pgx_probe,     raw_codec_id: AV_CODEC_ID_PGX },
    ImagePipeDesc { name: "phm_pipe",     long_name: "piped phm sequence",     probe: phm_probe,     raw_codec_id: AV_CODEC_ID_PHM },
    ImagePipeDesc { name: "photocd_pipe", long_name: "piped photocd sequence", probe: photocd_probe, raw_codec_id: AV_CODEC_ID_PHOTOCD },
    ImagePipeDesc { name: "pictor_pipe",  long_name: "piped pictor sequence",  probe: pictor_probe,  raw_codec_id: AV_CODEC_ID_PICTOR },
    ImagePipeDesc { name: "png_pipe",     long_name: "piped png sequence",     probe: png_probe,     raw_codec_id: AV_CODEC_ID_PNG },
    ImagePipeDesc { name: "ppm_pipe",     long_name: "piped ppm sequence",     probe: ppm_probe,     raw_codec_id: AV_CODEC_ID_PPM },
    ImagePipeDesc { name: "psd_pipe",     long_name: "piped psd sequence",     probe: psd_probe,     raw_codec_id: AV_CODEC_ID_PSD },
    ImagePipeDesc { name: "qdraw_pipe",   long_name: "piped qdraw sequence",   probe: qdraw_probe,   raw_codec_id: AV_CODEC_ID_QDRAW },
    ImagePipeDesc { name: "qoi_pipe",     long_name: "piped qoi sequence",     probe: qoi_probe,     raw_codec_id: AV_CODEC_ID_QOI },
    ImagePipeDesc { name: "rw2_pipe",     long_name: "piped rw2 sequence",     probe: rw2_probe,     raw_codec_id: AV_CODEC_ID_RW2 },
    ImagePipeDesc { name: "sgi_pipe",     long_name: "piped sgi sequence",     probe: sgi_probe,     raw_codec_id: AV_CODEC_ID_SGI },
    ImagePipeDesc { name: "svg_pipe",     long_name: "piped svg sequence",     probe: svg_probe,     raw_codec_id: AV_CODEC_ID_SVG },
    ImagePipeDesc { name: "sunrast_pipe", long_name: "piped sunrast sequence", probe: sunrast_probe, raw_codec_id: AV_CODEC_ID_SUNRAST },
    ImagePipeDesc { name: "tiff_pipe",    long_name: "piped tiff sequence",    probe: tiff_probe,    raw_codec_id: AV_CODEC_ID_TIFF },
    ImagePipeDesc { name: "vbn_pipe",     long_name: "piped vbn sequence",     probe: vbn_probe,     raw_codec_id: AV_CODEC_ID_VBN },
    ImagePipeDesc { name: "webp_pipe",    long_name: "piped webp sequence",    probe: webp_probe,    raw_codec_id: AV_CODEC_ID_WEBP },
    ImagePipeDesc { name: "xbm_pipe",     long_name: "piped xbm sequence",     probe: xbm_probe,     raw_codec_id: AV_CODEC_ID_XBM },
    ImagePipeDesc { name: "xpm_pipe",     long_name: "piped xpm sequence",     probe: xpm_probe,     raw_codec_id: AV_CODEC_ID_XPM },
    ImagePipeDesc { name: "xwd_pipe",     long_name: "piped xwd sequence",     probe: xwd_probe,     raw_codec_id: AV_CODEC_ID_XWD },
];

/// `av_demuxer_iterate` lookup by name over [`IMAGE_PIPE_DEMUXERS`].
#[must_use]
pub fn image_pipe_demuxer(name: &str) -> Option<ImagePipeDesc> {
    IMAGE_PIPE_DEMUXERS
        .iter()
        .find(|d| d.name == name)
        .copied()
}

/// `FFInputFormat` identity of an [`Img2Demuxer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Img2Kind {
    /// `ff_image2_demuxer` (`image2`, `AVFMT_NOFILE`, no `raw_codec_id`).
    Image2,
    /// `ff_image2pipe_demuxer` (`image2pipe`, no `AVFMT_NOFILE`).
    Image2Pipe,
    /// One of the `IMAGEAUTO_DEMUXER` family (`xxx_pipe`).
    ImagePipe(ImagePipeDesc),
}

impl Img2Kind {
    /// `p.name`.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Image2 => "image2",
            Self::Image2Pipe => "image2pipe",
            Self::ImagePipe(d) => d.name,
        }
    }

    /// `p.long_name`.
    #[must_use]
    pub fn long_name(&self) -> &'static str {
        match self {
            Self::Image2 => "image2 sequence",
            Self::Image2Pipe => "piped image2 sequence",
            Self::ImagePipe(d) => d.long_name,
        }
    }

    /// `p.flags & AVFMT_NOFILE`.
    #[must_use]
    pub fn nofile(&self) -> bool {
        matches!(self, Self::Image2)
    }

    /// `ffifmt(p)->raw_codec_id` (0 = `AV_CODEC_ID_NONE`).
    #[must_use]
    pub fn raw_codec_id(&self) -> i32 {
        match self {
            Self::Image2 | Self::Image2Pipe => AV_CODEC_ID_NONE,
            Self::ImagePipe(d) => d.raw_codec_id,
        }
    }
}

/// `VideoDemuxData` (libavformat/img2.h) + the `FFInputFormat` identity
/// and the `FFStream` state the local
/// [`AVStream`](rustmpeg_format_core::context::AVStream) cannot hold.
///
/// Construct with [`Img2Demuxer::new`] (`image2`),
/// [`Img2Demuxer::new_pipe`] (`image2pipe`) or
/// [`Img2Demuxer::new_image_pipe`] (any `xxx_pipe` demuxer).
pub struct Img2Demuxer {
    /// `FFInputFormat` identity (name / long_name / flags / raw_codec_id).
    pub kind: Img2Kind,

    // ---- VideoDemuxData (libavformat/img2.h) ----
    /// `img_first`.
    pub img_first: i32,
    /// `img_last`.
    pub img_last: i32,
    /// `img_number`.
    pub img_number: i32,
    /// `pts`.
    pub pts: i64,
    /// `img_count`.
    pub img_count: i32,
    /// `is_pipe`.
    pub is_pipe: bool,
    /// `split_planes`: use independent file for each Y, U, V plane.
    pub split_planes: bool,
    /// `pixel_format` (private option).
    pub pixel_format: Option<String>,
    /// `width` (private option).
    pub width: i32,
    /// `height` (private option).
    pub height: i32,
    /// `framerate` (private option, default 25/1).
    pub framerate: AVRational,
    /// `loop` (private option).
    pub loop_: bool,
    /// `pattern_type` (private option, `PT_*`).
    pub pattern_type: i32,
    /// `use_glob`.
    pub use_glob: bool,
    /// `start_number` (private option).
    pub start_number: i32,
    /// `start_number_range` (private option, default 5).
    pub start_number_range: i32,
    /// `frame_size` (private option, image2pipe only).
    pub frame_size: i32,
    /// `ts_from_file` (private option, 0/1/2).
    pub ts_from_file: i32,
    /// `export_path_metadata` (private option).
    pub export_path_metadata: bool,

    // ---- modelled FFInputFormat / AVFormatContext / FFStream state ----
    /// `s1->pb != NULL`: the [`AvioRead`] passed to `read_header` /
    /// `read_packet` *is* `s1->pb`.  When false the io is ignored and
    /// files are opened with `FileIo` (the `s1->io_open` path).
    pub pb: bool,
    /// `s1->video_codec_id` (the local `AVFormatContext` lacks it).
    pub video_codec_id: i32,
    /// `s1->audio_codec_id`.
    pub audio_codec_id: i32,
    /// `ffstream(st)->need_parsing` (`AVSTREAM_PARSE_*`).
    pub need_parsing: i32,
    /// `ffstream(st)` index entries / `parser` presence (`ts_from_file`
    /// seek).  `parser` models `ffstream(st)->parser != NULL`.
    pub ffstream: SeekStream,
    /// `globstate.gl_pathv` (PT_GLOB); `use_glob` is the C flag.
    pub glob_paths: Vec<String>,
    /// Protocol registry for `avio_check` (built-in `file` + `mem`).
    pub url_registry: UrlProtocolRegistry,
}

impl Default for Img2Demuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Img2Demuxer {
    /// `ff_image2_demuxer` (zeroed `VideoDemuxData`, AVOption defaults:
    /// `framerate = 25`, `start_number_range = 5`, `pattern_type =
    /// PT_DEFAULT`, `loop = 0`, `ts_from_file = 0`,
    /// `export_path_metadata = 0`, `frame_size = 0`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_kind(Img2Kind::Image2)
    }

    /// `ff_image2pipe_demuxer`.
    #[must_use]
    pub fn new_pipe() -> Self {
        Self::with_kind(Img2Kind::Image2Pipe)
    }

    /// One of the `xxx_pipe` demuxers ([`IMAGE_PIPE_DEMUXERS`]).
    #[must_use]
    pub fn new_image_pipe(desc: ImagePipeDesc) -> Self {
        Self::with_kind(Img2Kind::ImagePipe(desc))
    }

    fn with_kind(kind: Img2Kind) -> Self {
        let mut ffstream = SeekStream::new(0);
        ffstream.pts_wrap_bits = 64;
        Self {
            kind,
            img_first: 0,
            img_last: 0,
            img_number: 0,
            pts: 0,
            img_count: 0,
            is_pipe: false,
            split_planes: false,
            pixel_format: None,
            width: 0,
            height: 0,
            framerate: AVRational::new(25, 1),
            loop_: false,
            pattern_type: PT_DEFAULT,
            use_glob: false,
            start_number: 0,
            start_number_range: 5,
            frame_size: 0,
            ts_from_file: 0,
            export_path_metadata: false,
            pb: !kind.nofile(),
            video_codec_id: AV_CODEC_ID_NONE,
            audio_codec_id: AV_CODEC_ID_NONE,
            need_parsing: need_parsing::NONE,
            ffstream,
            glob_paths: Vec::new(),
            url_registry: UrlProtocolRegistry::with_default_protocols(),
        }
    }

    /// `img_read_close()` (the `read_close` callback): frees the glob
    /// state.  Returns 0.
    #[must_use]
    pub fn img_read_close(&mut self) -> i32 {
        if self.use_glob {
            self.glob_paths.clear();
        }
        0
    }

    /// `ff_img_read_header()` — the `read_header` callback.
    pub fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let mut first_index: i32 = 1;
        let mut last_index: i32 = 1;
        // Clone the context fields read while the stream borrow is live.
        let url = ctx.url.clone();
        let ctx_flags = ctx.flags;

        // s1->ctx_flags |= AVFMTCTX_NOHEADER; — demux.c consumer concern
        // (the local AVFormatContext has no ctx_flags); skipped.

        let st = ctx.new_stream();
        let mut pix_fmt = AV_PIX_FMT_NONE;

        if let Some(pixel_format) = &self.pixel_format {
            pix_fmt = av_pix_fmt_from_name(pixel_format).unwrap_or(AV_PIX_FMT_NONE);
            if pix_fmt == AV_PIX_FMT_NONE {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("No such pixel format: {pixel_format}.\n"),
                );
                return Err(AVERROR_EINVAL);
            }
        }

        self.img_number = 0;
        self.img_count = 0;

        // find format
        if self.kind.nofile() {
            self.is_pipe = false;
        } else {
            self.is_pipe = true;
            self.need_parsing = need_parsing::FULL;
        }

        if self.ts_from_file == 2 {
            // HAVE_STRUCT_STAT_ST_MTIM_TV_NSEC
            avpriv_set_pts_info(st, 64, 1, 1_000_000_000);
        } else if self.ts_from_file != 0 {
            avpriv_set_pts_info(st, 64, 1, 1);
        } else {
            avpriv_set_pts_info(
                st,
                64,
                self.framerate.den as u32,
                self.framerate.num as u32,
            );
            st.avg_frame_rate = self.framerate;
            st.r_frame_rate = self.framerate;
        }

        if self.width != 0 && self.height != 0 {
            st.codecpar.width = self.width;
            st.codecpar.height = self.height;
        }

        if !self.is_pipe {
            if self.pattern_type == PT_DEFAULT {
                if self.pb {
                    self.pattern_type = PT_NONE;
                } else {
                    self.pattern_type = PT_SEQUENCE;
                }
            }
            if self.pattern_type == PT_SEQUENCE {
                match find_image_range(
                    &url,
                    self.start_number,
                    self.start_number_range,
                    &self.url_registry,
                ) {
                    Ok((first, last)) => {
                        first_index = first;
                        last_index = last;
                    }
                    Err(_) => {
                        if self.pb
                            || avio_check(&url, AVIO_FLAG_READ, &self.url_registry) > 0
                        {
                            // Fallback to normal mode
                            self.pattern_type = PT_NONE;
                        } else {
                            av_log(
                                None,
                                AV_LOG_ERROR,
                                &format!(
                                    "Could find no file or sequence with path '{}' and index in the range {}-{}\n",
                                    url,
                                    self.start_number,
                                    self.start_number
                                        .wrapping_add(self.start_number_range)
                                        .wrapping_sub(1)
                                ),
                            );
                            return Err(AVERROR_ENOENT);
                        }
                    }
                }
            } else if self.pattern_type == PT_GLOB {
                // HAVE_GLOB
                self.glob_paths = glob_image2(&url);
                first_index = 0;
                last_index = self.glob_paths.len() as i32 - 1;
                self.use_glob = true;
            } else if self.pattern_type != PT_NONE {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Unknown value '{}' for pattern_type option\n",
                        self.pattern_type
                    ),
                );
                return Err(AVERROR_EINVAL);
            }
            self.img_first = first_index;
            self.img_last = last_index;
            self.img_number = first_index;
            // compute duration
            if self.ts_from_file == 0 {
                st.start_time = 0;
                st.duration = i64::from(last_index.wrapping_sub(first_index).wrapping_add(1));
            }
        }

        let raw_codec_id = self.kind.raw_codec_id();
        if self.video_codec_id != AV_CODEC_ID_NONE {
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = self.video_codec_id;
        } else if self.audio_codec_id != AV_CODEC_ID_NONE {
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = self.audio_codec_id;
        } else if raw_codec_id != AV_CODEC_ID_NONE {
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = raw_codec_id;
        } else {
            let split_planes = url
                .rfind('.')
                .is_some_and(|pos| av_strcasecmp(url[pos + 1..].as_bytes(), b"y") == 0);
            self.split_planes = split_planes;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            if self.pb {
                let probe_buffer_size = PROBE_BUF_MIN;
                let mut probe_buffer = vec![0u8; probe_buffer_size + AVPROBE_PADDING_SIZE];
                let mut fmt_codec_id = AV_CODEC_ID_NONE;

                let n = io.avio_read(&mut probe_buffer[..probe_buffer_size])?;
                // memset(probe_buffer + probe_buffer_size, 0, AVPROBE_PADDING_SIZE)
                // — the tail is already zero.
                let pd_buf = &probe_buffer[..n];

                // while ((fmt = av_demuxer_iterate(&fmt_iter))) {
                //     if (fmt2->read_header != ff_img_read_header ||
                //         !fmt2->read_probe || (fmt->flags & AVFMT_NOFILE) ||
                //         !fmt2->raw_codec_id) continue;
                //     if (fmt2->read_probe(&pd) > 0) { codec_id = raw_codec_id; break; } }
                for desc in IMAGE_PIPE_DEMUXERS {
                    if (desc.probe)(pd_buf, Some(&url)) > 0 {
                        fmt_codec_id = desc.raw_codec_id;
                        break;
                    }
                }
                if ctx_flags & AVFMT_FLAG_CUSTOM_IO != 0 {
                    io.avio_seek(0, SEEK_SET)?;
                } else {
                    // ffio_rewind_with_probe_data: for a seekable AvioRead
                    // the effect is identical to seeking back to 0.
                    io.avio_seek(0, SEEK_SET)?;
                }
                st.codecpar.codec_id = fmt_codec_id;
            }
            if st.codecpar.codec_id == AV_CODEC_ID_NONE {
                st.codecpar.codec_id = ff_guess_image2_codec(url.as_bytes());
            }
            if st.codecpar.codec_id == AV_CODEC_ID_LJPEG {
                st.codecpar.codec_id = AV_CODEC_ID_MJPEG;
            }
            if st.codecpar.codec_id == AV_CODEC_ID_ALIAS_PIX {
                // we cannot distinguish this from BRENDER_PIX
                st.codecpar.codec_id = AV_CODEC_ID_NONE;
            }
        }
        if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO && pix_fmt != AV_PIX_FMT_NONE {
            st.codecpar.format = pix_fmt;
        }

        Ok(())
    }

    /// `add_filename_as_pkt_side_data()`: pack the source path / basename
    /// dictionary into an `AV_PKT_DATA_STRINGS_METADATA` side data blob.
    fn add_filename_as_pkt_side_data(filename: &str, pkt: &mut AVPacket) -> i32 {
        let mut d: Option<AVDictionary> = None;
        // av_dict_set(&d, "lavf.image2dec.source_path", filename, 0);
        let _ = rustmpeg_util::opt::av_dict_set(
            &mut d,
            Some("lavf.image2dec.source_path"),
            Some(filename),
            0,
        );
        // av_dict_set(&d, "lavf.image2dec.source_basename", av_basename(filename), 0);
        let _ = rustmpeg_util::opt::av_dict_set(
            &mut d,
            Some("lavf.image2dec.source_basename"),
            Some(av_basename(Some(filename))),
            0,
        );

        // av_packet_pack_dictionary(): insertion-order key\0value\0 pairs.
        let mut packed_metadata: Vec<u8> = Vec::new();
        if let Some(dict) = &d {
            for e in dict.entries() {
                packed_metadata.extend_from_slice(e.key.as_bytes());
                packed_metadata.push(0);
                match &e.value {
                    Some(v) => {
                        packed_metadata.extend_from_slice(v.as_bytes());
                        packed_metadata.push(0);
                    }
                    None => packed_metadata.push(0),
                }
            }
        }
        if packed_metadata.is_empty() {
            // av_packet_pack_dictionary returns NULL for an empty dict.
            return AVERROR_ENOMEM;
        }

        // av_packet_add_side_data(pkt, AV_PKT_DATA_STRINGS_METADATA, ...).
        let elems = pkt.side_data.len();
        if let Some(slot) = pkt
            .side_data
            .iter_mut()
            .find(|(ty, _)| *ty == AV_PKT_DATA_STRINGS_METADATA)
        {
            slot.1 = packed_metadata;
        } else {
            if elems.wrapping_add(1) > AV_PKT_DATA_NB as usize {
                return AVERROR_ERANGE;
            }
            pkt.side_data
                .push((AV_PKT_DATA_STRINGS_METADATA, packed_metadata));
        }
        0
    }

    /// `ff_img_read_packet()` — the `read_packet` callback.
    pub fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut ret = [0i32; 3];
        let mut size = [0i64; 3];
        // f[i]: None = not open; Some(None) = s1->pb; Some(Some(_)) = file.
        let mut f: [Option<Option<FileIo>>; 3] = [None, None, None];
        let (mut par_width, mut par_height, mut par_codec_id) = {
            let par = &ctx.streams[0].codecpar;
            (par.width, par.height, par.codec_id)
        };
        let mut filename: Vec<u8> = Vec::new();
        let mut pkt_pos: i64 = -1;
        let mut pkt_pts = rustmpeg_util::AV_NOPTS_VALUE;

        if !self.is_pipe {
            // loop over input
            if self.loop_ && self.img_number > self.img_last {
                self.img_number = self.img_first;
            }
            if self.img_number > self.img_last {
                return Err(AVERROR_EOF);
            }
            if self.pattern_type == PT_NONE {
                filename.extend_from_slice(ctx.url.as_bytes());
            } else if self.use_glob {
                // HAVE_GLOB
                if let Some(p) = self.glob_paths.get(self.img_number as usize) {
                    filename.extend_from_slice(p.as_bytes());
                }
            } else {
                let mut bp = AVBPrint::default();
                let r = ff_bprint_get_frame_filename(
                    &mut bp,
                    &ctx.url,
                    i64::from(self.img_number),
                    0,
                );
                if r < 0 {
                    return Err(r);
                }
                if !bp.av_bprint_is_complete() {
                    return Err(AVERROR_ENOMEM);
                }
                filename.extend_from_slice(bp.as_bytes());
            }

            for i in 0..3 {
                let is_pb = self.pb
                    && filename == ctx.url.as_bytes()
                    && !self.loop_
                    && !self.split_planes;
                if is_pb {
                    f[i] = Some(None);
                } else {
                    // s1->io_open(s1, &f[i], filename.str, AVIO_FLAG_READ, NULL)
                    let name = String::from_utf8_lossy(&filename).into_owned();
                    match FileIo::open(&name) {
                        Ok(file) => f[i] = Some(Some(file)),
                        Err(e) => {
                            let res = if e.kind() == std::io::ErrorKind::NotFound {
                                AVERROR_ENOENT
                            } else {
                                AVERROR_EIO
                            };
                            if i >= 1 {
                                break;
                            }
                            av_log(
                                None,
                                AV_LOG_ERROR,
                                &format!("Could not open file : {name}\n"),
                            );
                            return Err(res);
                        }
                    }
                }
                size[i] = match &f[i] {
                    Some(Some(file)) => file.avio_size(),
                    Some(None) => io.avio_size(),
                    None => 0,
                };

                if !self.split_planes {
                    break;
                }
                // filename.str[filename.len - 1] = 'U' + i;
                if let Some(last) = filename.last_mut() {
                    *last = b'U' + i as u8;
                }
            }

            if par_codec_id == AV_CODEC_ID_NONE {
                // AVProbeData pd = { 0 };
                let mut header = [0u8; PROBE_BUF_MIN + AVPROBE_PADDING_SIZE];
                let mut score_max = 0;

                // ret = avio_read(f[0], header, PROBE_BUF_MIN);
                let n = match &mut f[0] {
                    Some(Some(file)) => file.avio_read(&mut header[..PROBE_BUF_MIN]),
                    Some(None) => io.avio_read(&mut header[..PROBE_BUF_MIN]),
                    None => Ok(0),
                };
                let n = match n {
                    Ok(n) => n,
                    Err(e) => return Err(e),
                };
                // memset(header + ret, 0, sizeof(header) - ret) — already zero.
                // avio_skip(f[0], -ret)
                match &mut f[0] {
                    Some(Some(file)) => {
                        file.avio_seek(-(n as i64), SEEK_CUR)?;
                    }
                    Some(None) => {
                        io.avio_seek(-(n as i64), SEEK_CUR)?;
                    }
                    None => {}
                }
                let pd_buf = &header[..n];

                // Only consider image demuxers, so that other formats
                // claiming the same file don't shadow them.
                for desc in IMAGE_PIPE_DEMUXERS {
                    let score = (desc.probe)(pd_buf, Some(&ctx.url));
                    if score > score_max {
                        score_max = score;
                        par_codec_id = desc.raw_codec_id;
                    } else if score == score_max {
                        par_codec_id = AV_CODEC_ID_NONE;
                    }
                }
            }

            if par_codec_id == AV_CODEC_ID_RAWVIDEO && par_width == 0 {
                infer_size(&mut par_width, &mut par_height, size[0] as i32);
            }
        } else {
            f[0] = Some(None);
            if io.avio_eof() && self.loop_ && self.is_pipe {
                io.avio_seek(0, SEEK_SET)?;
            }
            if io.avio_eof() {
                return Err(AVERROR_EOF);
            }
            if self.frame_size > 0 {
                size[0] = i64::from(self.frame_size);
            } else if !self.ffstream.parser {
                size[0] = io.avio_size();
            } else {
                size[0] = 4096;
            }
        }

        let mut total_size: i32 = 0;
        for i in 0..3 {
            if (size[i] as u64) > (i32::MAX.wrapping_sub(total_size)) as u64 {
                return Err(AVERROR_INVALIDDATA);
            }
            total_size = total_size.wrapping_add(size[i] as i32);
        }

        // res = av_new_packet(pkt, total_size);
        if total_size < 0
            || total_size as usize >= i32::MAX as usize - AV_INPUT_BUFFER_PADDING_SIZE
        {
            return Err(AVERROR_EINVAL);
        }

        if self.is_pipe {
            pkt_pos = io.avio_tell();
        }
        if self.ts_from_file != 0 {
            // av_assert0(!s->is_pipe): the ts_from_file option is not
            // supported by piped input demuxers.
            debug_assert!(!self.is_pipe);
            // struct stat img_stat; stat(filename.str, &img_stat)
            let name = String::from_utf8_lossy(&filename).into_owned();
            let meta = match std::fs::metadata(&name) {
                Ok(m) => m,
                Err(e) => {
                    return Err(if e.kind() == std::io::ErrorKind::NotFound {
                        AVERROR_ENOENT
                    } else {
                        AVERROR_EIO
                    });
                }
            };
            let (sec, nsec) = file_mtime(&meta);
            pkt_pts = sec;
            if self.ts_from_file == 2 {
                pkt_pts = 1_000_000_000_i64.wrapping_mul(pkt_pts).wrapping_add(nsec);
            }
            // av_add_index_entry(s1->streams[0], s->img_number, pkt->pts,
            //                    0, 0, AVINDEX_KEYFRAME)
            let _ = av_add_index_entry(
                &mut self.ffstream,
                i64::from(self.img_number),
                pkt_pts,
                0,
                0,
                AVINDEX_KEYFRAME,
            );
        } else if !self.is_pipe {
            pkt_pts = self.pts;
        }

        // Read the planes into the packet payload.
        let mut data: Vec<u8> = Vec::with_capacity(total_size as usize);
        for i in 0..3 {
            if let Some(fi) = &mut f[i] {
                let mut buf = vec![0u8; size[i].max(0) as usize];
                let mut r = read_plane(fi, io, &mut buf);
                if self.loop_ && self.is_pipe && r == AVERROR_EOF {
                    if seek_start(fi, io).is_ok() {
                        pkt_pos = 0;
                        r = read_plane(fi, io, &mut buf);
                    }
                }
                // if (!s->is_pipe && f[i] != s1->pb) ff_format_io_close(...)
                // — Rust Drop closes the FileIo.
                if r > 0 {
                    data.extend_from_slice(&buf[..r as usize]);
                }
                ret[i] = r;
            }
        }

        if ret[0] <= 0 || ret[1] < 0 || ret[2] < 0 {
            let res = if ret[0] < 0 {
                ret[0]
            } else if ret[1] < 0 {
                ret[1]
            } else if ret[2] < 0 {
                ret[2]
            } else {
                AVERROR_EOF
            };
            // fail: close any file we opened (Rust Drop does it).
            return Err(res);
        }

        // memset(pkt->data + pkt->size, 0, AV_INPUT_BUFFER_PADDING_SIZE)
        // — the packet buffer is rebuilt below with the exact size.
        let mut pkt = AVPacket::new(&data);
        pkt.stream_index = 0;
        pkt.flags |= rustmpeg_util::frame::pkt_flag::KEY;
        pkt.pos = pkt_pos;
        pkt.pts = pkt_pts;

        // export_path_metadata must be explicitly enabled via command line
        // options for path metadata to be exported as packet side_data.
        if !self.is_pipe && self.export_path_metadata {
            let name = String::from_utf8_lossy(&filename).into_owned();
            let res = Self::add_filename_as_pkt_side_data(&name, &mut pkt);
            if res < 0 {
                return Err(res);
            }
        }

        // The C code mutates par->width/height/codec_id in place.
        ctx.streams[0].codecpar.width = par_width;
        ctx.streams[0].codecpar.height = par_height;
        ctx.streams[0].codecpar.codec_id = par_codec_id;

        self.img_count += 1;
        self.img_number += 1;
        self.pts += 1;
        Ok(pkt)
    }

    /// `static int img_read_seek(AVFormatContext *s, int stream_index,
    /// int64_t timestamp, int flags)` (the `stream_index` argument is
    /// unused upstream).  Returns 0 on success, -1 on failure.
    #[must_use]
    pub fn img_read_seek(&mut self, timestamp: i64, flags: i32) -> i32 {
        if self.ts_from_file != 0 {
            let index = av_index_search_timestamp(&self.ffstream, timestamp, flags);
            if index < 0 {
                return -1;
            }
            let pos = self.ffstream.index_entries[index as usize].pos;
            self.img_number = pos as i32;
            return 0;
        }

        if timestamp < 0 || (!self.loop_ && timestamp > i64::from(self.img_last - self.img_first))
        {
            return -1;
        }
        let span = i64::from(self.img_last.wrapping_sub(self.img_first).wrapping_add(1));
        self.img_number =
            (timestamp % span + i64::from(self.img_first)) as i32;
        self.pts = timestamp;
        0
    }
}

/// `ret[i] = avio_read(f[i], pkt->data + pkt->size, size[i])`: the crate's
/// `AvioRead` returns `Ok(0)` at EOF where C returns `AVERROR_EOF`.
fn read_plane(fi: &mut Option<FileIo>, io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
    let r = match fi {
        Some(file) => file.avio_read(buf),
        None => io.avio_read(buf),
    };
    match r {
        Ok(n) if n > 0 => n as i32,
        Ok(_) => AVERROR_EOF,
        Err(e) => e,
    }
}

/// `avio_seek(f[i], 0, SEEK_SET)` for the looping-pipe rewind.
fn seek_start(fi: &mut Option<FileIo>, io: &mut dyn AvioRead) -> Result<i64, i32> {
    match fi {
        Some(file) => file.avio_seek(0, SEEK_SET),
        None => io.avio_seek(0, SEEK_SET),
    }
}

/// `stat()` mtime as `(st_mtime, st_mtim.tv_nsec)`.
fn file_mtime(meta: &std::fs::Metadata) -> (i64, i64) {
    match meta.modified() {
        Ok(t) => match t.duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => (d.as_secs() as i64, d.subsec_nanos() as i64),
            Err(e) => {
                // Pre-epoch: time_t is negative; tv_nsec stays in [0, 1e9).
                let d = e.duration();
                let secs = d.as_secs() as i64;
                let nsecs = d.subsec_nanos() as i64;
                if nsecs == 0 {
                    (-secs, 0)
                } else {
                    (-secs - 1, 1_000_000_000 - nsecs)
                }
            }
        },
        Err(_) => (0, 0),
    }
}

impl InputFormat for Img2Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        // The crate trait has no AVProbeData.filename; upstream
        // av_probe_input_format3 passes it.  See module docs.
        match self.kind {
            Img2Kind::Image2 => img_read_probe(data, None),
            Img2Kind::Image2Pipe => 0,
            Img2Kind::ImagePipe(d) => (d.probe)(data, None),
        }
    }

    fn name(&self) -> &'static str {
        self.kind.name()
    }

    fn long_name(&self) -> &'static str {
        self.kind.long_name()
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.read_header(ctx, io)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.read_packet(ctx, io)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // The C callback returns -1 on failure (not an AVERROR).
        if self.img_read_seek(ts, 0) == 0 {
            Ok(())
        } else {
            Err(-1)
        }
    }

    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.img_read_close();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_size_table() {
        let mut w = 0;
        let mut h = 0;
        assert_eq!(infer_size(&mut w, &mut h, 640 * 480), 0);
        assert_eq!((w, h), (640, 480));
        assert_eq!(infer_size(&mut w, &mut h, 720 * 576), 0);
        assert_eq!((w, h), (720, 576));
        assert_eq!(infer_size(&mut w, &mut h, 1), -1);
        assert_eq!(infer_size(&mut w, &mut h, 0), -1);
    }

    #[test]
    fn guess_codec_extensions() {
        assert_eq!(ff_guess_image2_codec(b"a.png"), AV_CODEC_ID_PNG);
        assert_eq!(ff_guess_image2_codec(b"a.PNG"), AV_CODEC_ID_PNG);
        // Duplicate extensions resolve to the FIRST table row: both "pic"
        // and "pict" are QDRAW (the PICTOR "pic" row is shadowed).
        assert_eq!(ff_guess_image2_codec(b"a.pic"), AV_CODEC_ID_QDRAW);
        assert_eq!(ff_guess_image2_codec(b"a.pict"), AV_CODEC_ID_QDRAW);
        assert_eq!(ff_guess_image2_codec(b"a.pct"), AV_CODEC_ID_QDRAW);
        assert_eq!(ff_guess_image2_codec(b"a"), AV_CODEC_ID_NONE);
        assert_eq!(ff_guess_image2_codec(b"a."), AV_CODEC_ID_NONE);
        assert_eq!(ff_guess_image2_codec(b"dir.d/a"), AV_CODEC_ID_NONE);
        assert_eq!(ff_guess_image2_codec(b"dir.d/a.png"), AV_CODEC_ID_PNG);
        assert_eq!(ff_guess_image2_codec(b"a.png\0junk"), AV_CODEC_ID_PNG);
    }

    #[test]
    fn probes_smoke() {
        assert_eq!(
            bmp_probe(b"BM\0\0\0\0\x01\0\0\0\x36\0\0\0\x28\0\0\0", None),
            AVPROBE_SCORE_EXTENSION / 4
        );
        assert_eq!(
            bmp_probe(b"BM\0\0\0\0\0\0\0\0\x36\0\0\0\x28\0\0\0", None),
            AVPROBE_SCORE_EXTENSION + 1
        );
        assert_eq!(gif_probe(b"GIF89a\x10\0\x10\0", None), AVPROBE_SCORE_MAX - 1);
        assert_eq!(gif_probe(b"GIF89a\0\0\x10\0", None), 0);
        assert_eq!(
            png_probe(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a], None),
            AVPROBE_SCORE_MAX - 1
        );
        assert_eq!(jpg_probe_smoke(), AVPROBE_SCORE_EXTENSION + 1);
        assert_eq!(
            ppm_probe(b"P6\n1 1\n255\n", None),
            AVPROBE_SCORE_EXTENSION + 2
        );
        assert_eq!(
            pgm_probe(b"P5\n1 1\n255\n", Some("a.pgm")),
            AVPROBE_SCORE_EXTENSION + 2
        );
        assert_eq!(pgm_probe(b"P5\n1 1\n255\n", Some("a.pgmyuv")), 0);
        assert_eq!(
            pgmyuv_probe(b"P5\n1 1\n255\n", Some("a.pgmyuv")),
            AVPROBE_SCORE_EXTENSION + 2
        );
        assert_eq!(hdr_probe(b"#?RADIANCE\n", None), AVPROBE_SCORE_MAX);
        assert_eq!(xbm_probe(b"#define x 1", None), AVPROBE_SCORE_MAX - 1);
        assert_eq!(xpm_probe(b"/* XPM */", None), AVPROBE_SCORE_MAX - 1);
        assert_eq!(
            qoi_probe(b"qoif\0\0\0\x10\0\0\0\x10\x03\x00", None),
            AVPROBE_SCORE_MAX - 1
        );
        assert_eq!(
            vbn_probe(&[0x1e, 0xf1, 0x0d, 0x90, 3, 0, 0, 0, 4, 0, 0, 0], None),
            AVPROBE_SCORE_MAX - 1
        );
        assert_eq!(
            webp_probe(b"RIFF\0\0\0\0WEBP", None),
            AVPROBE_SCORE_MAX - 1
        );
        assert_eq!(tiff_probe(b"II*\0", None), AVPROBE_SCORE_EXTENSION + 1);
        assert_eq!(tiff_probe(b"MM\0*", None), AVPROBE_SCORE_EXTENSION + 1);
        assert_eq!(
            sunrast_probe(&[0x59, 0xa6, 0x6a, 0x95], None),
            AVPROBE_SCORE_EXTENSION + 1
        );
        assert_eq!(
            sgi_probe(&[0x01, 0xda, 0, 1, 0, 1], None),
            AVPROBE_SCORE_EXTENSION + 1
        );
        assert_eq!(
            pictor_probe(&[0x34, 0x12], None),
            AVPROBE_SCORE_EXTENSION / 4
        );
        assert_eq!(rw2_probe(b"IIU\0\x08\0\0\0", None), AVPROBE_SCORE_MAX);
        assert_eq!(
            exr_probe(&[0x76, 0x2f, 0x31, 0x01], None),
            AVPROBE_SCORE_EXTENSION + 1
        );
        assert_eq!(
            j2k_probe(&[0, 0, 0, 0x0c, b'j', b'P', b' ', b' '], None),
            AVPROBE_SCORE_EXTENSION + 1
        );
        assert_eq!(
            jpegxs_probe(&[0xff, 0x10, 0xff, 0x50], None),
            AVPROBE_SCORE_EXTENSION + 1
        );
        assert_eq!(
            jpegls_probe(&[0xff, 0xd8, 0xff, 0xf7], None),
            AVPROBE_SCORE_EXTENSION + 1
        );
        assert_eq!(
            dds_probe(
                &[b'D', b'D', b'S', b' ', 0x7c, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
                None
            ),
            AVPROBE_SCORE_MAX - 1
        );
        assert_eq!(
            cri_probe(&[1, 0, 0, 0, 4, 0, 0, 0, b'D', b'V', b'C', b'C'], None),
            AVPROBE_SCORE_MAX - 1
        );
        assert_eq!(pcx_probe(&[10, 5, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], None), 0);
        assert_eq!(
            pbm_probe(b"P1\n1 1\n1", None),
            AVPROBE_SCORE_EXTENSION + 2
        );
        assert_eq!(
            pfm_probe(b"PF\n1 1\n-1.0\n", None),
            AVPROBE_SCORE_EXTENSION + 2
        );
        assert_eq!(
            phm_probe(b"PH\n1 1\n255\n", None),
            AVPROBE_SCORE_EXTENSION + 2
        );
        assert_eq!(pam_probe(b"P7\nWIDTH 1\n", None), 0);
        assert_eq!(pgx_probe(b"PG ML \0", None), AVPROBE_SCORE_EXTENSION + 1);
        assert_eq!(photocd_probe(b"PCD_OPA", None), AVPROBE_SCORE_MAX - 1);
        assert_eq!(
            gem_probe(
                &[0, 1, 0, 8, 0, 3, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, b'S', b'T', b'T', b'T'],
                None
            ),
            AVPROBE_SCORE_EXTENSION + 1
        );
        assert_eq!(svg_probe(b"<svg></svg>", None), AVPROBE_SCORE_EXTENSION + 1);
        assert_eq!(
            svg_probe(b"<?xml version=\"1.0\"?>\n<svg></svg>", None),
            AVPROBE_SCORE_EXTENSION + 1
        );
        assert_eq!(img_read_probe(b"BM", Some("a.bmp")), AVPROBE_SCORE_EXTENSION);
        assert_eq!(
            img_read_probe(b"BM", Some("a%03d.bmp")),
            AVPROBE_SCORE_MAX
        );
        assert_eq!(
            img_read_probe(b"BM", Some("a*.bmp")),
            AVPROBE_SCORE_EXTENSION + 2
        );
        assert_eq!(img_read_probe(b"", Some("a.bmp")), 0);
        assert_eq!(img_read_probe(b"BM", Some("a.raw")), 5);
        // Upstream quirk: "gif" is NOT in ff_img_tags, so the
        // av_match_ext(..., "gif") branch of img_read_probe is dead code
        // (both lookups use the last dot).
        assert_eq!(img_read_probe(b"BM", Some("a.gif")), 0);
        assert_eq!(img_read_probe(b"BM", Some("a.xyz")), 0);
        assert_eq!(img_read_probe(b"BM", None), 0);
    }

    fn jpg_probe_smoke() -> i32 {
        // SOI + SOF0 (len 11) + SOS (len 8) + EOI: state machine ends at
        // EOI (EOI is only accepted after SOS).
        let mut v = vec![0xff, 0xd8];
        v.extend_from_slice(&[0xff, 0xc0, 0x00, 0x0b, 8, 0, 1, 0, 1, 1, 1, 0x11, 0]);
        v.extend_from_slice(&[0xff, 0xda, 0x00, 0x08, 1, 1, 0, 0, 0x3f, 0]);
        v.extend_from_slice(&[0xff, 0xd9]);
        jpeg_probe(&v, None)
    }
}
