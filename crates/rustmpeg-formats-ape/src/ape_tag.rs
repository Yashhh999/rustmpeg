//! APE tag reader and tag-payload streams — port of `libavformat/apetag.c`
//! (release/9.1).
//!
//! `ff_ape_parse_tag` reads the trailing APEv2 tag: text fields are stored in
//! [`AVFormatContext::metadata`] with `av_dict_set` semantics, and every
//! binary field creates a stream whose metadata holds the stored filename.
//! Image filenames (the `ff_guess_image2_codec` extension table) become
//! attached-picture streams (`AV_DISPOSITION_ATTACHED_PIC`, payload in
//! `AVStream::attached_pic`), everything else becomes an attachment stream
//! with the payload in `codecpar.extradata`.
//!
//! The same text fields are also returned through [`ApeTagFields`] so the
//! demuxer can keep exposing them on `ApeDemuxer::tags()`.
//!
//! [`ape_write_tag`] is the literal port of `ff_ape_write_tag`: it serialises
//! `AVFormatContext::metadata` as an APEv2 tag (header + items + footer) into
//! an [`AvioWrite`], after canonicalising `creation_time` exactly like
//! `ff_standardize_creation_time` (see [`crate::mux::ApeMuxer`] for the
//! minimal muxer path that calls it from `write_trailer`).
//!
//! # Documented limits and mappings
//!
//! * `ff_ape_write_tag`'s `avio_write` calls return `void` in C and latch the
//!   first error in `AVIOContext.error`; the Rust port models that latch
//!   (`LatchedAvioWrite`) so later writes are dropped and [`ape_write_tag`]
//!   returns the first [`AvioWrite`] error.
//! * `strftime("%Y")`/`gmtime_r` are reimplemented for the proleptic Gregorian
//!   calendar; years before 0 or outside `i32` seconds are not exercised.
//! * `AVDictionary` values are Rust `String`s, so a non-UTF-8 filename stored
//!   in a binary tag field is converted lossily in `AVStream::metadata`
//!   (upstream keeps raw bytes). Extension matching is done on the raw bytes,
//!   and the exact raw bytes are returned by [`ape_parse_tag_with_filenames`]
//!   / [`crate::ApeDemuxer::tag_filenames`] as [`ApeBinaryTagFilename`].
//! * `ByteReader` latches the first hard `AvioRead` error like
//!   `AVIOContext.error` and surfaces it from `avio_read`-style calls
//!   (`ff_get_extradata` propagates it instead of turning it into
//!   `AVERROR_INVALIDDATA`); raw `avio_r8`-style reads still return zero.
//! * ape.c only parses tags when `pb->seekable & AVIO_SEEKABLE_NORMAL`.
//!   `AvioRead` has no seekability query, so [`crate::ApeDemuxer`] carries
//!   the flag ([`crate::ApeDemuxer::set_seekable`], default seekable like
//!   file/memory IO). [`ape_parse_tag`] itself is the unguarded C function.
//! * Binary tag fields are never re-emitted by [`ape_write_tag`]: see its
//!   documentation (upstream iterates only `AVFormatContext::metadata`).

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
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{disposition, AVFormatContext, AVStream};
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA};
use rustmpeg_util::opt::{av_dict_get, av_dict_set, AVDictionary};
use rustmpeg_util::{av_parse_time, pkt_flag, AVPacket, AVRational};

use crate::bytes::ByteReader;

pub const APE_TAG_PREAMBLE: &[u8; 8] = b"APETAGEX";
pub const APE_TAG_VERSION: u32 = 2000;
pub const APE_TAG_FOOTER_BYTES: i64 = 32;
pub const APE_TAG_HEADER_BYTES: i64 = 32;

const APE_TAG_FLAG_CONTAINS_HEADER: u32 = 1 << 31;
#[allow(dead_code)]
const APE_TAG_FLAG_LACKS_FOOTER: u32 = 1 << 30;
const APE_TAG_FLAG_IS_HEADER: u32 = 1 << 29;
const APE_TAG_FLAG_IS_BINARY: u32 = 1 << 1;

const APE_TAG_MAX_SIZE: u32 = 1024 * 1024 * 16;
const APE_TAG_MAX_FIELDS: u32 = 65536;
const APE_TAG_KEY_MAX: usize = 1024;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (padding the tag reader reserves).
const AV_INPUT_BUFFER_PADDING_SIZE: i64 = 64;

/// Text fields of the trailing APE tag, in `AVDictionary` order. Kept as the
/// demuxer's public view alongside `AVFormatContext::metadata`.
pub type ApeTagFields = Vec<(String, String)>;

/// Raw stored filename of one binary APE tag field.
///
/// Upstream `ape_tag_read_field` keeps the filename as raw C bytes in
/// `AVStream::metadata` (`av_dict_set(..., filename, 0)`). The local
/// `AVDictionary` stores Rust `String`s, so the metadata value is the lossy
/// UTF-8 view; this record preserves the exact bytes (up to the first NUL,
/// i.e. the effective C string) alongside the key and created stream index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApeBinaryTagFilename {
    /// Tag field key (printable ASCII).
    pub key: String,
    /// Index of the stream created for the binary field.
    pub stream_index: i32,
    /// Raw C-string bytes of the stored filename (before its NUL).
    pub filename: Vec<u8>,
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
    // av_strcasecmp on a C string: stop at the first NUL (the slice already
    // ends at the filename's NUL terminator).
    let ext = match ext.iter().position(|&b| b == 0) {
        Some(n) => &ext[..n],
        None => ext,
    };
    for (str_, id) in IMG_TAGS {
        if ext.len() == str_.len() && ext.iter().zip(str_.bytes()).all(|(a, b)| a.eq_ignore_ascii_case(&b)) {
            return *id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `avio_get_str(pb, maxlen, buf, buflen)`: read a NUL-terminated string of at
/// most `maxlen` bytes into `buf`. Returns the number of bytes consumed
/// (including the terminator when one was found), or a negative AVERROR.
///
/// `avio_get_str` consumes the *whole* field up to `maxlen` even when the
/// string does not fit into `buf`: after filling `buflen - 1` bytes it keeps
/// reading (and discarding) until the terminator or `maxlen`. That matters
/// for the binary tag path, where a long stored filename is truncated into
/// the 1024-byte buffer but its tail still belongs to the filename, not to
/// the payload that follows.
fn avio_get_str(r: &mut ByteReader<'_>, maxlen: i64, buf: &mut [u8]) -> i32 {
    if buf.is_empty() {
        return -22; // AVERROR(EINVAL)
    }
    // Reserve one byte for the terminating 0: buflen = FFMIN(buflen - 1, maxlen).
    let buflen = ((buf.len() - 1) as i64).min(maxlen);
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
    while i < maxlen {
        if r.r8() == 0 {
            return (i + 1) as i32;
        }
        i += 1;
    }
    maxlen as i32
}

/// `av_get_packet(pb, pkt, size)` (libavformat/utils.c, on top of
/// `append_packet_chunked`): read one packet of up to `size` bytes.
///
/// A short but non-empty read keeps the bytes and sets `AV_PKT_FLAG_CORRUPT`.
/// A read that yields nothing at EOF is `AVERROR_EOF` (`avio_read` reports it
/// even for a zero-size request); with data still buffered a zero-size request
/// returns an empty packet.
fn av_get_packet(r: &mut ByteReader<'_>, size: i64) -> Result<AVPacket, i32> {
    let size = usize::try_from(size).map_err(|_| -22i32)?;
    let pos = r.tell();
    let mut data = Vec::new();
    // append_packet_chunked() reads in chunks bounded by the known input size
    // and SANE_CHUNK_SIZE; reading incrementally keeps a declared-but-absent
    // payload (up to INT_MAX - AV_INPUT_BUFFER_PADDING_SIZE) from allocating
    // gigabytes before discovering EOF. 64 KiB chunks produce the same bytes,
    // CORRUPT flag and return value.
    const CHUNK: usize = 64 * 1024;
    let mut remaining = size;
    let mut corrupt = false;
    if size == 0 {
        // avio_read(pb, data, 0): reports EOF/error when nothing is available.
        let _ = r.read_avio(&mut [])?;
    }
    while remaining > 0 {
        let chunk = remaining.min(CHUNK);
        let start = data.len();
        data.try_reserve(chunk).map_err(|_| -12i32)?; // AVERROR(ENOMEM)
        data.resize(start + chunk, 0);
        match r.read_avio(&mut data[start..]) {
            Ok(n) if n == chunk => {
                remaining -= n;
            }
            Ok(n) => {
                data.truncate(start + n);
                corrupt = true;
                break;
            }
            Err(e) => {
                data.truncate(start);
                if data.is_empty() {
                    // Nothing was read at all: av_get_packet returns the error
                    // (AVERROR_EOF or the latched hard error) and no packet.
                    return Err(e);
                }
                // Previous chunks were kept by append_packet_chunked(): the
                // packet is returned with the bytes read so far + CORRUPT.
                corrupt = true;
                break;
            }
        }
    }
    let mut pkt = AVPacket::new(&data);
    pkt.pos = pos;
    if corrupt {
        // append_packet_chunked(): `if (size > 0) pkt->flags |= CORRUPT`.
        pkt.flags |= pkt_flag::CORRUPT;
    }
    Ok(pkt)
}

/// `ff_add_attached_pic(s, st, pb, NULL, size)` for the always-non-NULL
/// `st` case: read the picture into `st.attached_pic`, mark the stream as an
/// attached picture and give the packet its stream index/key flag.
fn ff_add_attached_pic(st: &mut AVStream, r: &mut ByteReader<'_>, size: i64) -> i32 {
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
fn ff_get_extradata(r: &mut ByteReader<'_>, st: &mut AVStream, size: i64) -> i32 {
    // ff_alloc_extradata: size < 0 || size >= INT32_MAX - AV_INPUT_BUFFER_PADDING_SIZE.
    if size < 0 || size >= i64::from(i32::MAX) - AV_INPUT_BUFFER_PADDING_SIZE {
        return -22; // AVERROR(EINVAL)
    }
    let size_usize = size as usize;
    let mut data = Vec::new();
    if data.try_reserve_exact(size_usize).is_err() {
        return -12; // AVERROR(ENOMEM)
    }
    data.resize(size_usize, 0);
    // ffio_read_size(): propagate a hard read error, map EOF/short read to
    // AVERROR_INVALIDDATA.
    match r.read_avio(&mut data) {
        Ok(n) if n == size_usize => {
            st.codecpar.extradata = data;
            size as i32
        }
        Ok(_) => AVERROR_INVALIDDATA,
        Err(e) if e == AVERROR_EOF => AVERROR_INVALIDDATA,
        Err(e) => e,
    }
}

/// Port of `ape_tag_read_field`. Text fields go to the format metadata;
/// binary fields create a stream (filename in its metadata) that becomes an
/// attached picture or an attachment. Returns a negative AVERROR on the same
/// conditions as upstream.
fn ape_tag_read_field(
    ctx: &mut AVFormatContext,
    r: &mut ByteReader<'_>,
    raw_filenames: &mut Option<&mut Vec<ApeBinaryTagFilename>>,
) -> i32 {
    let size = i64::from(r.rl32()); // field size
    let flags = i64::from(r.rl32()); // field flags
    let mut key = String::new();
    let mut c = 0u8;
    let mut i = 0usize;
    while i < APE_TAG_KEY_MAX - 1 {
        c = r.r8();
        if !(0x20..=0x7e).contains(&c) {
            break;
        }
        key.push(c as char);
        i += 1;
    }
    // C: key[i] = 0; if (c != 0) { warning; return -1; }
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
        // 1/90000 time base (avpriv_set_pts_info(st, 33, 1, 90000); the local
        // AVStream::new defaults to 0/1 with 33 wrap bits) and a codecpar
        // whose codec_type is AVMEDIA_TYPE_UNKNOWN (avcodec_parameters_alloc;
        // the local AVCodecParameters defaults to 0).
        st.time_base = AVRational::new(1, 90000);
        st.codecpar.codec_type = AVMEDIA_TYPE_UNKNOWN;
        let mut filename = [0u8; 1024];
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
        let raw_filename = &filename[..name_end];
        let filename_str = String::from_utf8_lossy(raw_filename).into_owned();
        dict_set(&mut st.metadata, &key, &filename_str);
        if let Some(list) = raw_filenames.as_deref_mut() {
            list.push(ApeBinaryTagFilename {
                key: key.clone(),
                stream_index: st.index,
                filename: raw_filename.to_vec(),
            });
        }

        let id = ff_guess_image2_codec(raw_filename);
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
        // C: c = avio_read(pb, value, size); if (c < 0) { av_free(value); return c; }
        let n = match r.read_avio(&mut value) {
            Ok(n) => n,
            Err(e) => return e,
        };
        // C: value[c] = 0; av_dict_set(..., value, DONT_STRDUP_VAL) -> strlen.
        let end = value[..n].iter().position(|&b| b == 0).unwrap_or(n);
        let value = String::from_utf8_lossy(&value[..end]).into_owned();
        av_dict_set(&mut ctx.metadata, Some(&key), Some(&value), 0);
    }
    0
}

/// Port of `ff_ape_parse_tag`: returns the offset of the tag start in the
/// file (0 when no tag was found or the tag was rejected).
pub fn ape_parse_tag(ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> i64 {
    ape_parse_tag_impl(ctx, io, None)
}

/// [`ape_parse_tag`] that additionally returns the exact raw filename bytes
/// of every stored binary tag field (see [`ApeBinaryTagFilename`]).
pub fn ape_parse_tag_with_filenames(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
) -> (i64, Vec<ApeBinaryTagFilename>) {
    let mut filenames = Vec::new();
    let start = ape_parse_tag_impl(ctx, io, Some(&mut filenames));
    (start, filenames)
}

fn ape_parse_tag_impl(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    mut raw_filenames: Option<&mut Vec<ApeBinaryTagFilename>>,
) -> i64 {
    let file_size = io.avio_size();
    if file_size < APE_TAG_FOOTER_BYTES {
        return 0;
    }
    let mut r = ByteReader::new(io);
    // The C function ignores the avio_seek result; a failing seek leaves the
    // stream wherever it was and the following read decides.
    let _ = r.seek(file_size - APE_TAG_FOOTER_BYTES, 0);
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
    let mut tag_bytes = r.rl32(); // tag size
    // C: tag_bytes - APE_TAG_FOOTER_BYTES is unsigned arithmetic.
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
    // avio_seek() result ignored, as in C.
    let _ = r.seek(file_size - i64::from(tag_bytes), 0);
    if val & APE_TAG_FLAG_CONTAINS_HEADER != 0 {
        tag_bytes = tag_bytes.wrapping_add(APE_TAG_HEADER_BYTES as u32);
    }
    let tag_start = file_size - i64::from(tag_bytes);
    for _ in 0..fields {
        if ape_tag_read_field(ctx, &mut r, &mut raw_filenames) < 0 {
            break;
        }
    }
    tag_start
}

/// Text fields of an `AVDictionary` in iteration order (the demuxer's
/// `tags()` view).
#[must_use]
pub fn ape_tag_fields(metadata: Option<&rustmpeg_util::opt::AVDictionary>) -> ApeTagFields {
    metadata
        .map(|m| {
            m.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Tag writer (`ff_ape_write_tag`)
// ---------------------------------------------------------------------------

/// `avio_wl32()` into a byte buffer.
fn wl32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// `strlen()` view of a Rust string: the C string ends at the first NUL.
fn c_str(s: &str) -> &str {
    match s.find('\0') {
        Some(n) => &s[..n],
        None => s,
    }
}

/// `string_is_ascii()`: every byte of the NUL-terminated string is printable
/// ASCII (`0x20..=0x7e`).
fn string_is_ascii(s: &str) -> bool {
    s.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

/// Days since 1970-01-01 -> (year, month, day) (Howard Hinnant's algorithm,
/// the proleptic Gregorian calendar `gmtime_r` uses).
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

/// `ff_dict_set_timestamp()` (libavformat/utils.c): write the timestamp as
/// `%Y-%m-%dT%H:%M:%S.%06dZ` (the `(+ (microsecs<0)*1000000)` fixup is
/// upstream's).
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
    text.push_str(&format!(".{usec:06}Z"));
    av_dict_set(metadata, Some(key), Some(&text), 0)
}

/// `ff_parse_creation_time_metadata()` + `ff_standardize_creation_time()`:
/// re-format an existing `creation_time` value as ISO-8601. Returns 0 when
/// absent (no timestamp is invented), the `av_parse_time` error on a bad
/// value, or the `av_dict_set` result.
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

/// Models the `AVIOContext` write-error latch used by `ff_ape_write_tag`:
/// upstream `avio_write()` returns `void`; `writeout()` records the first
/// negative `write_packet` result in `s->error` and never calls the protocol
/// again while it is set. Here the first [`AvioWrite::avio_write`] error is
/// kept sticky, later writes are dropped, and [`Self::finish`] returns it.
/// Zero-length writes are ignored like `avio_write()`'s `if (size <= 0)`.
struct LatchedAvioWrite<'a> {
    io: &'a mut dyn AvioWrite,
    error: Option<i32>,
}

impl<'a> LatchedAvioWrite<'a> {
    fn new(io: &'a mut dyn AvioWrite) -> Self {
        Self { io, error: None }
    }

    fn write(&mut self, data: &[u8]) {
        if self.error.is_some() || data.is_empty() {
            return;
        }
        if let Err(e) = self.io.avio_write(data) {
            self.error = Some(e);
        }
    }

    fn finish(self) -> Result<(), i32> {
        match self.error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// Port of `ff_ape_write_tag()`: serialise `ctx.metadata` as an APEv2 tag
/// (32-byte header + items + 32-byte footer) into `io`.
///
/// Like the C function this is called from the WavPack/TTA muxer trailers
/// (there is no upstream APE muxer), `creation_time` is first canonicalised
/// in place, non-ASCII keys are skipped, and nothing is written when the
/// dictionary is empty or every key was skipped.
///
/// Only *text* items are written, because upstream iterates
/// `AVDictionary *s->metadata` (the format-level dictionary) and always
/// writes item flags 0. Binary APEv2 items (cover art, attachments) live on
/// `AVStream::metadata` together with their payloads in
/// `AVStream::attached_pic` / `AVStream::codecpar.extradata`; they never reach
/// this dictionary, so a parse -> write round trip drops them exactly like
/// `ff_ape_write_tag` does. Re-emitting them would mean muxing the streams,
/// not writing the tag.
///
/// # Errors
/// Returns the error code reported by `io` when writing the tag bytes fails.
pub fn ape_write_tag(ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
    // ff_standardize_creation_time(s): the writer ignores the result.
    let _ = standardize_creation_time(&mut ctx.metadata);

    let mut items: Vec<u8> = Vec::new();
    let mut count: u32 = 0;
    if let Some(dict) = ctx.metadata.as_ref() {
        for e in dict.entries() {
            let key = c_str(&e.key);
            if !string_is_ascii(key) {
                continue; // "Non ASCII keys are not allowed"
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
    let mut out = LatchedAvioWrite::new(io);

    // header
    out.write(APE_TAG_PREAMBLE); // id
    out.write(&APE_TAG_VERSION.to_le_bytes()); // version
    out.write(&size.to_le_bytes());
    out.write(&count.to_le_bytes());
    // flags
    out.write(&(APE_TAG_FLAG_CONTAINS_HEADER | APE_TAG_FLAG_IS_HEADER).to_le_bytes());
    out.write(&[0u8; 8]); // reserved

    out.write(&items);

    // footer
    out.write(APE_TAG_PREAMBLE); // id
    out.write(&APE_TAG_VERSION.to_le_bytes()); // version
    out.write(&size.to_le_bytes()); // size
    out.write(&count.to_le_bytes()); // tag count
    out.write(&APE_TAG_FLAG_CONTAINS_HEADER.to_le_bytes()); // flags
    out.write(&[0u8; 8]); // reserved
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::AvioRead;

    /// Memory IO with a scripted hard error once the cursor reaches `fail_at`.
    struct ScriptIo {
        data: Vec<u8>,
        pos: usize,
        fail_at: Option<usize>,
        error: i32,
    }

    impl ScriptIo {
        fn new(data: &[u8]) -> Self {
            Self {
                data: data.to_vec(),
                pos: 0,
                fail_at: None,
                error: -5,
            }
        }

        fn fail_at(mut self, at: usize, error: i32) -> Self {
            self.fail_at = Some(at);
            self.error = error;
            self
        }
    }

    impl AvioRead for ScriptIo {
        fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            if self.fail_at.is_some_and(|at| self.pos >= at) {
                return Err(self.error);
            }
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let mut n = buf.len().min(self.data.len() - self.pos);
            if let Some(at) = self.fail_at {
                n = n.min(at.saturating_sub(self.pos));
            }
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            self.avio_read(buf)
        }

        fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
            let base = match whence {
                0 => 0i64,
                1 => self.pos as i64,
                2 => self.data.len() as i64,
                _ => return Err(-22),
            };
            let target = base.checked_add(offset).ok_or(-22)?;
            if target < 0 {
                return Err(-22);
            }
            self.pos = target as usize;
            Ok(target)
        }

        fn avio_tell(&mut self) -> i64 {
            self.pos as i64
        }

        fn avio_size(&self) -> i64 {
            self.data.len() as i64
        }

        fn avio_eof(&self) -> bool {
            self.pos >= self.data.len()
        }
    }

    #[test]
    fn av_get_packet_matches_append_packet_chunked() {
        // Short read: keep data, mark CORRUPT, pos is the start offset.
        let mut io = ScriptIo::new(&[7u8; 30]);
        let mut r = ByteReader::new(&mut io);
        let pkt = av_get_packet(&mut r, 100).unwrap();
        assert_eq!(pkt.size(), 30);
        assert_eq!(pkt.data(), &[7u8; 30]);
        assert_eq!(pkt.pos, 0);
        assert_ne!(pkt.flags & pkt_flag::CORRUPT, 0);

        // Exact read: no CORRUPT.
        let mut io = ScriptIo::new(&[3u8; 10]);
        let mut r = ByteReader::new(&mut io);
        let pkt = av_get_packet(&mut r, 10).unwrap();
        assert_eq!(pkt.size(), 10);
        assert_eq!(pkt.flags & pkt_flag::CORRUPT, 0);

        // Zero-size request away from EOF: empty packet; at EOF: AVERROR_EOF.
        let mut io = ScriptIo::new(b"abc");
        let mut r = ByteReader::new(&mut io);
        let pkt = av_get_packet(&mut r, 0).unwrap();
        assert_eq!(pkt.size(), 0);
        let mut io = ScriptIo::new(b"");
        let mut r = ByteReader::new(&mut io);
        assert_eq!(av_get_packet(&mut r, 0).err(), Some(AVERROR_EOF));

        // Hard error with nothing read is propagated.
        let mut io = ScriptIo::new(&[1u8; 100]).fail_at(0, -5);
        let mut r = ByteReader::new(&mut io);
        assert_eq!(av_get_packet(&mut r, 100).err(), Some(-5));

        // Hard error after a complete 64 KiB chunk keeps the earlier bytes,
        // marks CORRUPT and returns the packet (append_packet_chunked).
        let mut io = ScriptIo::new(&[9u8; 70_000]).fail_at(70_000, -5);
        let mut r = ByteReader::new(&mut io);
        let pkt = av_get_packet(&mut r, 200_000).unwrap();
        assert_eq!(pkt.size(), 70_000);
        assert!(pkt.data().iter().all(|&b| b == 9));
        assert_ne!(pkt.flags & pkt_flag::CORRUPT, 0);
    }

    #[test]
    fn ff_get_extradata_maps_errors_like_c() {
        let boundary = i64::from(i32::MAX) - AV_INPUT_BUFFER_PADDING_SIZE;

        let mut io = ScriptIo::new(b"abcd");
        let mut r = ByteReader::new(&mut io);
        let mut st = AVStream::new(0);
        assert_eq!(ff_get_extradata(&mut r, &mut st, 4), 4);
        assert_eq!(st.codecpar.extradata, b"abcd");

        // ff_alloc_extradata rejects size >= INT32_MAX - padding.
        assert_eq!(ff_get_extradata(&mut r, &mut st, boundary), -22);

        // Short read / EOF -> AVERROR_INVALIDDATA.
        let mut io = ScriptIo::new(b"ab");
        let mut r = ByteReader::new(&mut io);
        let mut st = AVStream::new(0);
        assert_eq!(ff_get_extradata(&mut r, &mut st, 4), AVERROR_INVALIDDATA);
        assert!(st.codecpar.extradata.is_empty());

        let mut io = ScriptIo::new(b"");
        let mut r = ByteReader::new(&mut io);
        let mut st = AVStream::new(0);
        assert_eq!(ff_get_extradata(&mut r, &mut st, 4), AVERROR_INVALIDDATA);

        // Hard read error on the first byte is propagated (ffio_read_size).
        let mut io = ScriptIo::new(b"abcd").fail_at(0, -5);
        let mut r = ByteReader::new(&mut io);
        let mut st = AVStream::new(0);
        assert_eq!(ff_get_extradata(&mut r, &mut st, 4), -5);
    }

    struct FailingWriter {
        calls: usize,
        fail_on: usize,
        error: i32,
        bytes: Vec<u8>,
    }

    impl AvioWrite for FailingWriter {
        fn avio_write(&mut self, data: &[u8]) -> Result<usize, i32> {
            self.calls += 1;
            if self.calls == self.fail_on {
                return Err(self.error);
            }
            self.bytes.extend_from_slice(data);
            Ok(data.len())
        }

        fn avio_flush(&mut self) -> Result<(), i32> {
            Ok(())
        }

        fn avio_tell(&mut self) -> i64 {
            self.bytes.len() as i64
        }
    }

    #[test]
    fn ape_write_tag_latches_first_write_error_and_stops() {
        let mut ctx = AVFormatContext::new("out.ape");
        av_dict_set(&mut ctx.metadata, Some("title"), Some("T"), 0);
        let mut w = FailingWriter {
            calls: 0,
            fail_on: 2,
            error: -5,
            bytes: Vec::new(),
        };
        assert_eq!(ape_write_tag(&mut ctx, &mut w), Err(-5));
        // First write (preamble, 8 bytes) succeeded; second failed; the
        // latched error prevents any further AvioWrite calls.
        assert_eq!(w.calls, 2);
        assert_eq!(w.bytes, APE_TAG_PREAMBLE.to_vec());

        let mut ctx = AVFormatContext::new("out.ape");
        av_dict_set(&mut ctx.metadata, Some("title"), Some("T"), 0);
        let mut w = FailingWriter {
            calls: 0,
            fail_on: 1,
            error: -28,
            bytes: Vec::new(),
        };
        assert_eq!(ape_write_tag(&mut ctx, &mut w), Err(-28));
        assert_eq!(w.calls, 1);
        assert!(w.bytes.is_empty());
    }
}
