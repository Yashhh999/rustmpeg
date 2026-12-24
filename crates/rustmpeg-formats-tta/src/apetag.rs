//! `APEv2` tag reader/writer — port of `libavformat/apetag.c` (release/9.1).
//!
//! `tta.c` calls `ff_ape_parse_tag()` after reading the seek table (upstream
//! only when the input is seekable) and `ttaenc.c` calls `ff_ape_write_tag()`
//! at the end of `write_trailer()`.  Text fields land in
//! `AVFormatContext::metadata` with `av_dict_set` semantics; the writer
//! serialises that dictionary as an `APEv2` tag (header + items + footer).
//!
//! Binary APE items (cover art, ...) behave like upstream
//! `ape_tag_read_field`: every binary field creates a stream whose metadata
//! holds the stored filename; image filenames (the `ff_guess_image2_codec`
//! extension table) become attached-picture streams
//! (`AV_DISPOSITION_ATTACHED_PIC`, payload in `AVStream::attached_pic`),
//! everything else becomes an attachment stream with the payload in
//! `codecpar.extradata`.
//!
//! Documented limits (no `todo!()`):
//! * `AVDictionary` values are Rust `String`s; the C code keeps raw bytes in
//!   the dictionary (`av_dict_set` stops at the first NUL either way).
//! * `ape_parse_tag` itself parses a tag whenever the given bytes end with a
//!   valid APE footer; `TtaDemuxer::read_header` gates the call on
//!   `TtaDemuxer::seekable` (upstream gates it on
//!   `pb->seekable & AVIO_SEEKABLE_NORMAL`).

use std::fmt::Write as _;

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_ATTACHMENT, AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_ALIAS_PIX,
    AV_CODEC_ID_BMP, AV_CODEC_ID_CRI, AV_CODEC_ID_DDS, AV_CODEC_ID_DPX, AV_CODEC_ID_EXR,
    AV_CODEC_ID_GEM, AV_CODEC_ID_JPEG2000, AV_CODEC_ID_JPEGLS, AV_CODEC_ID_JPEGXL,
    AV_CODEC_ID_JPEGXS, AV_CODEC_ID_LJPEG, AV_CODEC_ID_MJPEG, AV_CODEC_ID_MPEG1VIDEO,
    AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4, AV_CODEC_ID_NONE, AV_CODEC_ID_PAM,
    AV_CODEC_ID_PBM, AV_CODEC_ID_PCX, AV_CODEC_ID_PFM, AV_CODEC_ID_PGM, AV_CODEC_ID_PGMYUV,
    AV_CODEC_ID_PHOTOCD, AV_CODEC_ID_PHM, AV_CODEC_ID_PICTOR, AV_CODEC_ID_PNG, AV_CODEC_ID_PPM,
    AV_CODEC_ID_PTX, AV_CODEC_ID_QDRAW, AV_CODEC_ID_QOI, AV_CODEC_ID_RADIANCE_HDR,
    AV_CODEC_ID_RAWVIDEO, AV_CODEC_ID_RW2, AV_CODEC_ID_SGI, AV_CODEC_ID_SUNRAST,
    AV_CODEC_ID_SVG, AV_CODEC_ID_TARGA, AV_CODEC_ID_TIFF, AV_CODEC_ID_V210X, AV_CODEC_ID_VBN,
    AV_CODEC_ID_WBMP, AV_CODEC_ID_WEBP, AV_CODEC_ID_XBM, AV_CODEC_ID_XFACE, AV_CODEC_ID_XPM,
    AV_CODEC_ID_XWD,
};
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{disposition, AVFormatContext, AVStream};
use rustmpeg_util::opt::{AVDictionary, av_dict_get, av_dict_set};
use rustmpeg_util::{av_parse_time, pkt_flag, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational};

/// `APE_TAG_PREAMBLE`.
pub const APE_TAG_PREAMBLE: &[u8; 8] = b"APETAGEX";
/// `APE_TAG_VERSION`.
pub const APE_TAG_VERSION: u32 = 2000;
/// `APE_TAG_FOOTER_BYTES`.
pub const APE_TAG_FOOTER_BYTES: i64 = 32;
/// `APE_TAG_HEADER_BYTES`.
pub const APE_TAG_HEADER_BYTES: i64 = 32;

const APE_TAG_FLAG_CONTAINS_HEADER: u32 = 1 << 31;
const APE_TAG_FLAG_IS_HEADER: u32 = 1 << 29;
const APE_TAG_FLAG_IS_BINARY: u32 = 1 << 1;

const APE_TAG_MAX_SIZE: u32 = 1024 * 1024 * 16;
const APE_TAG_MAX_FIELDS: u32 = 65536;
const APE_TAG_KEY_MAX: usize = 1024;
/// `filename[1024]` in `ape_tag_read_field`.
const APE_TAG_FILENAME_MAX: usize = 1024;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h, 9.1).
const AV_INPUT_BUFFER_PADDING_SIZE: i64 = 64;

/// Minimal reader over the fully loaded file bytes with `AVIOContext`
/// semantics: reads past EOF return short counts / zero bytes.
struct SliceIo<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceIo<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// `avio_r8()`: 0 at EOF.
    fn r8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let c = self.data[self.pos];
            self.pos += 1;
            c
        } else {
            0
        }
    }

    /// `avio_rl32()`.
    fn rl32(&mut self) -> u32 {
        u32::from(self.r8())
            | u32::from(self.r8()) << 8
            | u32::from(self.r8()) << 16
            | u32::from(self.r8()) << 24
    }

    /// `avio_read()`: may return a short count at EOF.
    fn read(&mut self, buf: &mut [u8]) -> usize {
        let n = buf.len().min(self.data.len().saturating_sub(self.pos));
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        n
    }

    /// `avio_seek(..., SEEK_SET)`; seeking past EOF is allowed.
    fn seek(&mut self, pos: u64) {
        self.pos = usize::try_from(pos).unwrap_or(usize::MAX);
    }

    /// `avio_tell()`.
    fn tell(&self) -> i64 {
        self.pos as i64
    }
}

/// `av_dict_set(dict, key, value, 0)` over the `Vec<(String, String)>` model
/// used by `AVStream::metadata`: an existing key is swapped with the last
/// entry (exactly `*tag = m->elems[--m->count]`) and the new value is
/// appended, so a replaced key moves to the end.
fn dict_set(dict: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(i) = dict.iter().position(|(k, _)| k.eq_ignore_ascii_case(key)) {
        dict.swap_remove(i);
    }
    dict.push((key.to_string(), value.to_string()));
}

/// `ff_img_tags[]` from `libavformat/img2.c` (release/9.1), in upstream order.
/// `ff_guess_image2_codec` matches a filename extension case-insensitively
/// against this table.
const IMG_TAGS: &[(&str, i32)] = &[
    ("jpeg", AV_CODEC_ID_MJPEG),
    ("jpg", AV_CODEC_ID_MJPEG),
    ("jps", AV_CODEC_ID_MJPEG),
    ("mpo", AV_CODEC_ID_MJPEG),
    ("ljpg", AV_CODEC_ID_LJPEG),
    ("jls", AV_CODEC_ID_JPEGLS),
    ("png", AV_CODEC_ID_PNG),
    ("pns", AV_CODEC_ID_PNG),
    ("mng", AV_CODEC_ID_PNG),
    ("ppm", AV_CODEC_ID_PPM),
    ("pnm", AV_CODEC_ID_PPM),
    ("pgm", AV_CODEC_ID_PGM),
    ("pgmyuv", AV_CODEC_ID_PGMYUV),
    ("pbm", AV_CODEC_ID_PBM),
    ("pam", AV_CODEC_ID_PAM),
    ("pfm", AV_CODEC_ID_PFM),
    ("phm", AV_CODEC_ID_PHM),
    ("cri", AV_CODEC_ID_CRI),
    ("pix", AV_CODEC_ID_ALIAS_PIX),
    ("dds", AV_CODEC_ID_DDS),
    ("mpg1-img", AV_CODEC_ID_MPEG1VIDEO),
    ("mpg2-img", AV_CODEC_ID_MPEG2VIDEO),
    ("mpg4-img", AV_CODEC_ID_MPEG4),
    ("y", AV_CODEC_ID_RAWVIDEO),
    ("raw", AV_CODEC_ID_RAWVIDEO),
    ("bmp", AV_CODEC_ID_BMP),
    ("tga", AV_CODEC_ID_TARGA),
    ("tiff", AV_CODEC_ID_TIFF),
    ("tif", AV_CODEC_ID_TIFF),
    ("dng", AV_CODEC_ID_TIFF),
    ("rw2", AV_CODEC_ID_RW2),
    ("sgi", AV_CODEC_ID_SGI),
    ("ptx", AV_CODEC_ID_PTX),
    ("pcd", AV_CODEC_ID_PHOTOCD),
    ("pcx", AV_CODEC_ID_PCX),
    ("pic", AV_CODEC_ID_QDRAW),
    ("pct", AV_CODEC_ID_QDRAW),
    ("pict", AV_CODEC_ID_QDRAW),
    ("sun", AV_CODEC_ID_SUNRAST),
    ("ras", AV_CODEC_ID_SUNRAST),
    ("rs", AV_CODEC_ID_SUNRAST),
    ("im1", AV_CODEC_ID_SUNRAST),
    ("im8", AV_CODEC_ID_SUNRAST),
    ("im24", AV_CODEC_ID_SUNRAST),
    ("im32", AV_CODEC_ID_SUNRAST),
    ("sunras", AV_CODEC_ID_SUNRAST),
    ("svg", AV_CODEC_ID_SVG),
    ("svgz", AV_CODEC_ID_SVG),
    ("j2c", AV_CODEC_ID_JPEG2000),
    ("jp2", AV_CODEC_ID_JPEG2000),
    ("jpc", AV_CODEC_ID_JPEG2000),
    ("j2k", AV_CODEC_ID_JPEG2000),
    ("dpx", AV_CODEC_ID_DPX),
    ("exr", AV_CODEC_ID_EXR),
    ("pic", AV_CODEC_ID_PICTOR),
    ("yuv10", AV_CODEC_ID_V210X),
    ("webp", AV_CODEC_ID_WEBP),
    ("xbm", AV_CODEC_ID_XBM),
    ("xpm", AV_CODEC_ID_XPM),
    ("xface", AV_CODEC_ID_XFACE),
    ("xwd", AV_CODEC_ID_XWD),
    ("img", AV_CODEC_ID_GEM),
    ("ximg", AV_CODEC_ID_GEM),
    ("timg", AV_CODEC_ID_GEM),
    ("vbn", AV_CODEC_ID_VBN),
    ("jxl", AV_CODEC_ID_JPEGXL),
    ("jxs", AV_CODEC_ID_JPEGXS),
    ("qoi", AV_CODEC_ID_QOI),
    ("hdr", AV_CODEC_ID_RADIANCE_HDR),
    ("wbmp", AV_CODEC_ID_WBMP),
];

/// `str2id(ff_img_tags, filename)` + `ff_guess_image2_codec`: take the
/// extension after the last `.` and match it case-insensitively. Works on raw
/// bytes because the stored filename is a C string, not necessarily UTF-8.
fn ff_guess_image2_codec(filename: &[u8]) -> i32 {
    let Some(dot) = filename.iter().rposition(|&b| b == b'.') else {
        return AV_CODEC_ID_NONE;
    };
    let ext = &filename[dot + 1..];
    // av_strcasecmp on a C string: stop at the first NUL.
    let ext = match ext.iter().position(|&b| b == 0) {
        Some(n) => &ext[..n],
        None => ext,
    };
    for (str_, id) in IMG_TAGS {
        if ext.len() == str_.len()
            && ext
                .iter()
                .zip(str_.bytes())
                .all(|(a, b)| a.eq_ignore_ascii_case(&b))
        {
            return *id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `avio_get_str(pb, maxlen, buf, buflen)`: read a NUL-terminated string of at
/// most `maxlen` bytes into `buf`. Returns the number of bytes consumed
/// (including the terminator when one was found).
fn avio_get_str(r: &mut SliceIo<'_>, maxlen: i64, buf: &mut [u8]) -> i32 {
    if buf.is_empty() {
        return -22; // AVERROR(EINVAL)
    }
    // Reserve one byte for the terminating 0: buflen = FFMIN(buflen - 1, maxlen).
    let buflen = ((buf.len() - 1) as i64).min(maxlen).max(0);
    let mut i = 0i64;
    while i < buflen {
        let c = r.r8();
        buf[i as usize] = c;
        if c == 0 {
            return (i + 1) as i32;
        }
        i += 1;
    }
    buf[i as usize] = 0;
    // After the buffer is full the C code keeps consuming bytes up to
    // maxlen looking for the terminator.
    while i < maxlen {
        if r.r8() == 0 {
            return (i + 1) as i32;
        }
        i += 1;
    }
    maxlen as i32
}

/// `av_get_packet(pb, pkt, size)`: fill a packet with up to `size` bytes.
/// A read that returns nothing at EOF is `AVERROR_EOF` (avio_read checks
/// avio_feof even for a zero-size request); a short read keeps the bytes
/// read (`av_append_packet` shrinks the packet and `av_get_packet` only
/// fails on the error path).
fn av_get_packet(r: &mut SliceIo<'_>, size: i64) -> Result<AVPacket, i32> {
    let size = usize::try_from(size).map_err(|_| -22i32)?;
    let pos = r.tell();
    let mut data = Vec::new();
    data.try_reserve_exact(size).map_err(|_| -12i32)?; // AVERROR(ENOMEM)
    data.resize(size, 0);
    let n = r.read(&mut data);
    data.truncate(n);
    if n == 0 && r.pos >= r.data.len() {
        return Err(AVERROR_EOF);
    }
    let mut pkt = AVPacket::new(&data);
    pkt.pos = pos;
    if n < size {
        // append_packet_chunked: `if (size > 0) pkt->flags |= AV_PKT_FLAG_CORRUPT;`
        pkt.flags |= pkt_flag::CORRUPT;
    }
    Ok(pkt)
}

/// `ff_add_attached_pic(s, st, pb, NULL, size)` for the always-non-NULL `st`
/// case: read the picture into `st.attached_pic`, mark the stream as an
/// attached picture and give the packet its stream index/key flag.
fn ff_add_attached_pic(st: &mut AVStream, r: &mut SliceIo<'_>, size: i64) -> i32 {
    let mut pkt = match av_get_packet(r, size) {
        Ok(pkt) => pkt,
        Err(e) => return e,
    };
    st.disposition |= disposition::ATTACHED_PIC;
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    pkt.stream_index = st.index;
    pkt.flags |= pkt_flag::KEY;
    st.attached_pic = Some(pkt);
    0
}

/// `ff_get_extradata(s, par, pb, size)`: read exactly `size` bytes into
/// `par.extradata`; a short read is an error (upstream frees the buffer).
fn ff_get_extradata(r: &mut SliceIo<'_>, st: &mut AVStream, size: i64) -> i32 {
    // ff_alloc_extradata: size < 0 || size > INT_MAX - AV_INPUT_BUFFER_PADDING_SIZE.
    if size < 0 || size > i64::from(i32::MAX) - AV_INPUT_BUFFER_PADDING_SIZE {
        return -22; // AVERROR(EINVAL)
    }
    let size_usize = size as usize;
    let mut data = Vec::new();
    if data.try_reserve_exact(size_usize).is_err() {
        return -12; // AVERROR(ENOMEM)
    }
    data.resize(size_usize, 0);
    let n = r.read(&mut data);
    if n != size_usize {
        // ffio_read_size() shortfall: ff_get_extradata() frees the buffer
        // it just allocated (extradata = NULL, size 0) and returns the
        // error (AVERROR_INVALIDDATA even at EOF).
        st.codecpar.extradata = Vec::new();
        return AVERROR_INVALIDDATA;
    }
    st.codecpar.extradata = data;
    size as i32
}

/// Port of `ape_tag_read_field`.
///
/// Text fields are stored in `metadata` (`av_dict_set` semantics).  Binary
/// fields create a stream (filename in its metadata) that becomes an
/// attached picture or an attachment.  Returns a negative `AVERROR` on the
/// same conditions as upstream.
fn ape_tag_read_field(r: &mut SliceIo<'_>, ctx: &mut AVFormatContext) -> i32 {
    let size = i64::from(r.rl32()); // field size
    let flags = i64::from(r.rl32()); // field flags
    let mut key = String::new();
    let mut c = 0u8;
    for _ in 0..APE_TAG_KEY_MAX - 1 {
        c = r.r8();
        if !(0x20..=0x7e).contains(&c) {
            break;
        }
        key.push(c as char);
    }
    if c != 0 {
        return -1;
    }
    if size > i64::from(i32::MAX) - AV_INPUT_BUFFER_PADDING_SIZE {
        return AVERROR_INVALIDDATA;
    }
    if flags & i64::from(APE_TAG_FLAG_IS_BINARY) != 0 {
        // AVStream *st = avformat_new_stream(s, NULL);
        let st = ctx.new_stream();
        // avformat_new_stream defaults for input formats: an MPEG-like
        // 1/90000 time base (avpriv_set_pts_info(st, 33, 1, 90000); the
        // local AVStream::new only sets pts_wrap_bits) and a codecpar whose
        // codec_type is AVMEDIA_TYPE_UNKNOWN (avcodec_parameters_alloc;
        // the local AVCodecParameters defaults to 0).
        st.time_base = AVRational::new(1, 90000);
        st.codecpar.codec_type = AVMEDIA_TYPE_UNKNOWN;
        let mut filename = [0u8; APE_TAG_FILENAME_MAX];
        let ret = avio_get_str(r, size, &mut filename);
        if ret < 0 {
            return ret;
        }
        if size <= i64::from(ret) {
            // Quirk: the stream created above stays in the stream list even
            // though the field only held a filename.
            return 0;
        }
        let payload_size = size - i64::from(ret);
        let name_end = filename.iter().position(|&b| b == 0).unwrap_or(filename.len());
        let filename_str = String::from_utf8_lossy(&filename[..name_end]).into_owned();
        dict_set(&mut st.metadata, &key, &filename_str);

        let id = ff_guess_image2_codec(&filename[..name_end]);
        if id != AV_CODEC_ID_NONE {
            let ret = ff_add_attached_pic(st, r, payload_size);
            if ret < 0 {
                return ret;
            }
            st.codecpar.codec_id = id;
        } else {
            let ret = ff_get_extradata(r, st, payload_size);
            if ret < 0 {
                return ret;
            }
            st.codecpar.codec_type = AVMEDIA_TYPE_ATTACHMENT;
        }
    } else {
        let Ok(size_usize) = usize::try_from(size) else {
            return AVERROR_INVALIDDATA;
        };
        let mut value = Vec::new();
        if value.try_reserve_exact(size_usize).is_err() {
            return -12; // AVERROR(ENOMEM)
        }
        value.resize(size_usize, 0);
        let n = r.read(&mut value);
        if n == 0 && r.pos >= r.data.len() {
            // avio_read() at EOF: the C code returns the error and the
            // field is not stored.
            return AVERROR_EOF;
        }
        // C: value[c] = 0; av_dict_set(..., DONT_STRDUP_VAL) -> strlen.
        let end = value[..n].iter().position(|&b| b == 0).unwrap_or(n);
        let value = String::from_utf8_lossy(&value[..end]).into_owned();
        av_dict_set(&mut ctx.metadata, Some(&key), Some(&value), 0);
    }
    0
}

/// Port of `ff_ape_parse_tag()` over the already loaded file bytes: parses
/// the trailing `APEv2` tag into `ctx.metadata` and returns the offset where
/// the tag starts (0 when there is no tag).
pub fn ape_parse_tag(data: &[u8], ctx: &mut AVFormatContext) -> i64 {
    let file_size = data.len() as i64;
    if file_size < APE_TAG_FOOTER_BYTES {
        return 0;
    }
    let mut r = SliceIo::new(data);
    r.seek((file_size - APE_TAG_FOOTER_BYTES) as u64);

    let mut buf = [0u8; 8];
    if r.read(&mut buf) != 8 {
        return 0;
    }
    if &buf != APE_TAG_PREAMBLE {
        return 0;
    }
    let val = r.rl32(); // APE tag version
    if val > APE_TAG_VERSION {
        return 0;
    }

    // C: tag_bytes - APE_TAG_FOOTER_BYTES is unsigned arithmetic.
    let mut tag_bytes = r.rl32(); // tag size
    if tag_bytes.wrapping_sub(APE_TAG_FOOTER_BYTES as u32) > APE_TAG_MAX_SIZE {
        return 0;
    }
    if i64::from(tag_bytes) > file_size - APE_TAG_FOOTER_BYTES {
        return 0;
    }

    let fields = r.rl32(); // number of fields
    if fields > APE_TAG_MAX_FIELDS {
        return 0;
    }

    let val = r.rl32(); // flags
    if val & APE_TAG_FLAG_IS_HEADER != 0 {
        return 0;
    }

    r.seek((file_size - i64::from(tag_bytes)) as u64);

    if val & APE_TAG_FLAG_CONTAINS_HEADER != 0 {
        tag_bytes = tag_bytes.wrapping_add(APE_TAG_HEADER_BYTES as u32);
    }

    let tag_start = file_size - i64::from(tag_bytes);

    for _ in 0..fields {
        if ape_tag_read_field(&mut r, ctx) < 0 {
            break;
        }
    }

    tag_start
}

fn wl32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// `string_is_ascii()`.
fn string_is_ascii(s: &str) -> bool {
    s.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

/// `strlen()` on a Rust string: stop at the first NUL, as the C string would.
fn c_str(s: &str) -> &str {
    &s[..s.find('\0').unwrap_or(s.len())]
}

/// Days since 1970-01-01 -> (year, month, day) (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// `gmtime_r()` fields for a Unix second count.
fn gmtime(seconds: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = seconds.div_euclid(86_400);
    let secs = seconds.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    (
        y,
        m,
        d,
        (secs / 3600) as u32,
        ((secs % 3600) / 60) as u32,
        (secs % 60) as u32,
    )
}

/// Port of `ff_dict_set_timestamp()` (libavformat/utils.c): store
/// `%Y-%m-%dT%H:%M:%S.%06dZ` in UTC.
fn set_timestamp(metadata: &mut Option<AVDictionary>, key: &str, timestamp: i64) -> i32 {
    let microsecs = (timestamp % 1_000_000) as i32;
    let seconds = timestamp / 1_000_000 - i64::from(microsecs < 0);
    let (y, mo, d, h, mi, s) = gmtime(seconds);
    let year = if y < 0 {
        format!("-{:04}", -y)
    } else {
        format!("{y:04}")
    };
    let mut text = format!("{year}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}");
    let usec = microsecs + i32::from(microsecs < 0) * 1_000_000;
    let _ = write!(text, ".{usec:06}Z");
    av_dict_set(metadata, Some(key), Some(&text), 0)
}

/// Port of `ff_standardize_creation_time()`: re-format an existing
/// `creation_time` value as ISO-8601.  Returns 0 when absent, the
/// `av_parse_time` error on a bad value, or the `av_dict_set` result.
fn standardize_creation_time(metadata: &mut Option<AVDictionary>) -> i32 {
    let Some(dict) = metadata.as_ref() else {
        return 0;
    };
    let Some(entry) = av_dict_get(Some(dict), "creation_time", None, 0) else {
        return 0;
    };
    let value = entry.value.clone().unwrap_or_default();
    let mut timestamp = 0i64;
    let ret = av_parse_time(&mut timestamp, &value, false);
    if ret < 0 {
        return ret;
    }
    set_timestamp(metadata, "creation_time", timestamp)
}

/// Port of `ff_ape_write_tag()`: serialise `ctx.metadata` as an `APEv2` tag
/// (header + items + footer) into `io`.  Writes nothing when the dictionary
/// is empty or every key is skipped as non-ASCII.
///
/// As in C, `creation_time` is first canonicalised in place.
///
/// # Errors
/// Returns the error code reported by `io` when writing the tag bytes fails.
pub fn ape_write_tag(ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
    let _ = standardize_creation_time(&mut ctx.metadata);

    let mut items: Vec<u8> = Vec::new();
    let mut count = 0u32;
    if let Some(dict) = ctx.metadata.as_ref() {
        for e in dict.entries() {
            let key = c_str(&e.key);
            if !string_is_ascii(key) {
                continue;
            }
            let value = c_str(e.value.as_deref().unwrap_or(""));
            wl32(&mut items, value.len() as u32); // value length
            wl32(&mut items, 0); // item flags
            items.extend_from_slice(key.as_bytes());
            items.push(0); // avio_put_str
            items.extend_from_slice(value.as_bytes());
            count += 1;
        }
    }
    if count == 0 {
        return Ok(());
    }

    let size = items.len() as u32 + APE_TAG_FOOTER_BYTES as u32;
    // header
    io.avio_write(APE_TAG_PREAMBLE)?; // id
    io.avio_write(&APE_TAG_VERSION.to_le_bytes())?; // version
    io.avio_write(&size.to_le_bytes())?;
    io.avio_write(&count.to_le_bytes())?;
    // flags
    io.avio_write(&(APE_TAG_FLAG_CONTAINS_HEADER | APE_TAG_FLAG_IS_HEADER).to_le_bytes())?;
    io.avio_write(&[0u8; 8])?; // reserved

    io.avio_write(&items)?;

    // footer
    io.avio_write(APE_TAG_PREAMBLE)?; // id
    io.avio_write(&APE_TAG_VERSION.to_le_bytes())?; // version
    io.avio_write(&size.to_le_bytes())?; // size
    io.avio_write(&count.to_le_bytes())?; // tag count
    io.avio_write(&APE_TAG_FLAG_CONTAINS_HEADER.to_le_bytes())?; // flags
    io.avio_write(&[0u8; 8])?; // reserved
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::opt::av_dict_count;

    fn dict(pairs: &[(&str, &str)]) -> Option<AVDictionary> {
        let mut d = None;
        for (k, v) in pairs {
            av_dict_set(&mut d, Some(k), Some(v), 0);
        }
        d
    }

    fn entry_value(d: &Option<AVDictionary>, key: &str) -> Option<String> {
        av_dict_get(d.as_ref(), key, None, 0).and_then(|e| e.value.clone())
    }

    fn ctx_with_metadata(pairs: &[(&str, &str)]) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("t.tta");
        ctx.metadata = dict(pairs);
        ctx
    }

    #[test]
    fn write_empty_dictionary_is_no_op() {
        let mut ctx = AVFormatContext::new("o.tta");
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        assert!(io.into_bytes().is_empty());
    }

    #[test]
    fn write_skips_non_ascii_keys() {
        let mut ctx = ctx_with_metadata(&[("t\u{AD}tle", "x")]);
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        assert!(io.into_bytes().is_empty());

        let mut ctx = ctx_with_metadata(&[("title", "x"), ("t\u{AD}tle", "y")]);
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        // one item only: 4+4+5+1+1 = 15 item bytes + 64 header/footer
        assert_eq!(io.into_bytes().len(), 15 + 64);
    }

    #[test]
    fn write_uses_strlen_semantics() {
        let mut ctx = ctx_with_metadata(&[("title", "ab\0cd")]);
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        let tag = io.into_bytes();
        // "ab" only
        assert_eq!(tag.len(), 4 + 4 + 5 + 1 + 2 + 64);
        // header(32) + item: size(4) flags(4) key+NUL(6) value
        assert_eq!(&tag[32 + 14..32 + 16], b"ab");
    }

    #[test]
    fn write_canonicalizes_creation_time() {
        let mut ctx = ctx_with_metadata(&[("creation_time", "2020-01-01T00:00:00Z")]);
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        assert_eq!(
            entry_value(&ctx.metadata, "creation_time").as_deref(),
            Some("2020-01-01T00:00:00.000000Z")
        );
        let tag = io.into_bytes();
        let needle = b"2020-01-01T00:00:00.000000Z";
        assert!(tag.windows(needle.len()).any(|w| w == needle));
    }

    #[test]
    fn write_keeps_creation_time_order_and_roundtrips() {
        let mut ctx = ctx_with_metadata(&[
            ("title", "Hello"),
            ("creation_time", "2020-01-01T00:00:00Z"),
        ]);
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        let tag = io.into_bytes();
        let mut parsed = AVFormatContext::new("p.tta");
        assert_eq!(ape_parse_tag(&tag, &mut parsed), 0);
        assert_eq!(av_dict_count(parsed.metadata.as_ref()), 2);
        assert_eq!(
            entry_value(&parsed.metadata, "title").as_deref(),
            Some("Hello")
        );
        assert_eq!(
            entry_value(&parsed.metadata, "creation_time").as_deref(),
            Some("2020-01-01T00:00:00.000000Z")
        );
    }

    #[test]
    fn parse_rejects_garbage() {
        let mut ctx = AVFormatContext::new("t.tta");
        assert_eq!(ape_parse_tag(b"", &mut ctx), 0);
        assert_eq!(ape_parse_tag(&[0u8; 64], &mut ctx), 0);
        assert!(ctx.metadata.is_none());
    }

    #[test]
    fn parse_materialises_binary_fields_as_streams() {
        // header + one binary item + one text item + footer
        let mut items = Vec::new();
        let filename = b"cover.png\0";
        let picture = b"\x89PNG\r\n";
        wl32(&mut items, (filename.len() + picture.len()) as u32);
        wl32(&mut items, APE_TAG_FLAG_IS_BINARY);
        items.extend_from_slice(b"Cover\0");
        items.extend_from_slice(filename);
        items.extend_from_slice(picture);
        wl32(&mut items, 2);
        wl32(&mut items, 0);
        items.extend_from_slice(b"title\0hi");
        let size = items.len() as u32 + 32;
        let mut tag = Vec::new();
        tag.extend_from_slice(APE_TAG_PREAMBLE);
        wl32(&mut tag, APE_TAG_VERSION);
        wl32(&mut tag, size);
        wl32(&mut tag, 2);
        wl32(&mut tag, APE_TAG_FLAG_CONTAINS_HEADER);
        tag.extend_from_slice(&[0u8; 8]);
        tag.extend_from_slice(&items);
        tag.extend_from_slice(APE_TAG_PREAMBLE);
        wl32(&mut tag, APE_TAG_VERSION);
        wl32(&mut tag, size);
        wl32(&mut tag, 2);
        wl32(&mut tag, APE_TAG_FLAG_CONTAINS_HEADER);
        tag.extend_from_slice(&[0u8; 8]);
        let mut ctx = AVFormatContext::new("t.tta");
        assert_eq!(ape_parse_tag(&tag, &mut ctx), 0);
        assert_eq!(entry_value(&ctx.metadata, "title").as_deref(), Some("hi"));
        // Binary items become streams: the image is an attached picture.
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.index, 0);
        assert_eq!(st.disposition & rustmpeg_format_core::context::disposition::ATTACHED_PIC, rustmpeg_format_core::context::disposition::ATTACHED_PIC);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.metadata, vec![("Cover".to_string(), "cover.png".to_string())]);
        let pic = st.attached_pic.as_ref().expect("attached picture");
        assert_eq!(pic.data(), picture);
        assert_eq!(pic.stream_index, 0);
        assert_ne!(pic.flags & pkt_flag::KEY, 0);
    }

    #[test]
    fn parse_non_image_binary_is_attachment() {
        let mut items = Vec::new();
        let filename = b"notes.txt\0";
        let payload = b"hello";
        wl32(&mut items, (filename.len() + payload.len()) as u32);
        wl32(&mut items, APE_TAG_FLAG_IS_BINARY);
        items.extend_from_slice(b"Data\0");
        items.extend_from_slice(filename);
        items.extend_from_slice(payload);
        let size = items.len() as u32 + 32;
        let mut tag = Vec::new();
        tag.extend_from_slice(APE_TAG_PREAMBLE);
        wl32(&mut tag, APE_TAG_VERSION);
        wl32(&mut tag, size);
        wl32(&mut tag, 1);
        wl32(&mut tag, APE_TAG_FLAG_CONTAINS_HEADER);
        tag.extend_from_slice(&[0u8; 8]);
        tag.extend_from_slice(&items);
        tag.extend_from_slice(APE_TAG_PREAMBLE);
        wl32(&mut tag, APE_TAG_VERSION);
        wl32(&mut tag, size);
        wl32(&mut tag, 1);
        wl32(&mut tag, APE_TAG_FLAG_CONTAINS_HEADER);
        tag.extend_from_slice(&[0u8; 8]);
        let mut ctx = AVFormatContext::new("t.tta");
        assert_eq!(ape_parse_tag(&tag, &mut ctx), 0);
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_ATTACHMENT);
        assert_eq!(st.codecpar.extradata, payload);
        assert_eq!(st.metadata, vec![("Data".to_string(), "notes.txt".to_string())]);
        assert!(st.attached_pic.is_none());
    }

    #[test]
    fn parse_filename_only_binary_keeps_empty_stream() {
        // Upstream creates the stream before reading the filename and keeps
        // it when the field has no payload (`size <= ret`).
        let mut items = Vec::new();
        let filename = b"empty.png\0";
        wl32(&mut items, filename.len() as u32);
        wl32(&mut items, APE_TAG_FLAG_IS_BINARY);
        items.extend_from_slice(b"Cover\0");
        items.extend_from_slice(filename);
        let size = items.len() as u32 + 32;
        let mut tag = Vec::new();
        tag.extend_from_slice(APE_TAG_PREAMBLE);
        wl32(&mut tag, APE_TAG_VERSION);
        wl32(&mut tag, size);
        wl32(&mut tag, 1);
        wl32(&mut tag, APE_TAG_FLAG_CONTAINS_HEADER);
        tag.extend_from_slice(&[0u8; 8]);
        tag.extend_from_slice(&items);
        tag.extend_from_slice(APE_TAG_PREAMBLE);
        wl32(&mut tag, APE_TAG_VERSION);
        wl32(&mut tag, size);
        wl32(&mut tag, 1);
        wl32(&mut tag, APE_TAG_FLAG_CONTAINS_HEADER);
        tag.extend_from_slice(&[0u8; 8]);
        let mut ctx = AVFormatContext::new("t.tta");
        assert_eq!(ape_parse_tag(&tag, &mut ctx), 0);
        assert_eq!(ctx.streams.len(), 1);
        assert!(ctx.streams[0].attached_pic.is_none());
        assert!(ctx.streams[0].metadata.is_empty());
    }

    #[test]
    fn avio_get_str_scans_past_the_buffer() {
        // 4-byte buffer -> buflen 3; the C code keeps reading up to maxlen
        // looking for the NUL and returns its offset + 1.
        let mut r = SliceIo::new(b"abcdef\0rest");
        let mut buf = [0u8; 4];
        assert_eq!(avio_get_str(&mut r, 10, &mut buf), 7);
        assert_eq!(r.tell(), 7);
        assert_eq!(&buf, b"abc\0");
        // No NUL within maxlen: maxlen bytes are consumed and returned.
        let mut r = SliceIo::new(b"abcdefghij");
        let mut buf = [0u8; 4];
        assert_eq!(avio_get_str(&mut r, 6, &mut buf), 6);
        assert_eq!(r.tell(), 6);
    }

    #[test]
    fn av_get_packet_zero_size_at_eof_is_eof() {
        // avio_read() checks avio_feof() even for a zero-size request.
        let mut r = SliceIo::new(b"");
        assert_eq!(av_get_packet(&mut r, 0).unwrap_err(), AVERROR_EOF);
        let mut r = SliceIo::new(b"x");
        assert_eq!(av_get_packet(&mut r, 0).unwrap().size(), 0);
    }

    #[test]
    fn get_extradata_short_read_clears() {
        let mut ctx = AVFormatContext::new("t.tta");
        let st = ctx.new_stream();
        st.codecpar.extradata = vec![9, 9];
        let mut r = SliceIo::new(b"ab");
        assert_eq!(ff_get_extradata(&mut r, st, 5), AVERROR_INVALIDDATA);
        assert!(st.codecpar.extradata.is_empty());
    }

    #[test]
    fn read_field_text_value_at_eof_is_eof() {
        // size 4, flags 0, key "K", no value bytes left.
        let mut items = Vec::new();
        wl32(&mut items, 4);
        wl32(&mut items, 0);
        items.extend_from_slice(b"K\0");
        let mut ctx = AVFormatContext::new("t.tta");
        let mut r = SliceIo::new(&items);
        assert_eq!(ape_tag_read_field(&mut r, &mut ctx), AVERROR_EOF);
        assert!(ctx.metadata.is_none());
    }
}
