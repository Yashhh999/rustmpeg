//! Image format extension tags — upstream `libavformat/img2.c`
//! (FFmpeg release/9.1, commit 08fe207).
//!
//! In 9.1 `img2.c` is small: the image2 demuxer/muxer live in
//! `img2dec.c` / `img2enc.c`, leaving
//!
//! * the `IMG_TAGS` X-macro and the `ff_img_tags[]` table
//!   (`IdStrMap { enum AVCodecID id; char str[12]; }`, terminated by
//!   `{ AV_CODEC_ID_NONE, "" }`),
//! * `static enum AVCodecID str2id(const IdStrMap *tags, const char *str)`,
//! * `enum AVCodecID ff_guess_image2_codec(const char *filename)`.
//!
//! Ported 1:1, byte-exact:
//!
//! * `strrchr(str, '.')` finds the *last* dot of the whole filename
//!   (directory components included); no dot -> `AV_CODEC_ID_NONE`.
//! * The extension is compared with `av_strcasecmp` (locale-independent,
//!   ASCII-only `A`..`Z` folding, `uint8_t` byte semantics) against each
//!   row in table order until `id == 0`; the first match wins, so
//!   duplicate extensions resolve to the earlier row (e.g. `pic` ->
//!   `AV_CODEC_ID_QDRAW`, not `AV_CODEC_ID_PICTOR`).
//! * `av_strcasecmp` / `av_tolower` are reproduced from
//!   `libavutil/avstring.[ch]` because the lookup must be byte-exact and
//!   must not depend on the host locale.
//!
//! The upstream `LENGTH_CHECK` static_assert (every tag fits in
//! `char str[12]`) is mirrored by a const assertion below.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ALIAS_PIX, AV_CODEC_ID_BMP, AV_CODEC_ID_CRI, AV_CODEC_ID_DDS, AV_CODEC_ID_DPX,
    AV_CODEC_ID_EXR, AV_CODEC_ID_GEM, AV_CODEC_ID_JPEG2000, AV_CODEC_ID_JPEGLS, AV_CODEC_ID_JPEGXL,
    AV_CODEC_ID_JPEGXS, AV_CODEC_ID_LJPEG, AV_CODEC_ID_MJPEG, AV_CODEC_ID_MPEG1VIDEO,
    AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4, AV_CODEC_ID_NONE, AV_CODEC_ID_PAM, AV_CODEC_ID_PBM,
    AV_CODEC_ID_PCX, AV_CODEC_ID_PFM, AV_CODEC_ID_PGM, AV_CODEC_ID_PGMYUV, AV_CODEC_ID_PHM,
    AV_CODEC_ID_PHOTOCD, AV_CODEC_ID_PICTOR, AV_CODEC_ID_PNG, AV_CODEC_ID_PPM, AV_CODEC_ID_PTX,
    AV_CODEC_ID_QDRAW, AV_CODEC_ID_QOI, AV_CODEC_ID_RADIANCE_HDR, AV_CODEC_ID_RAWVIDEO,
    AV_CODEC_ID_RW2, AV_CODEC_ID_SGI, AV_CODEC_ID_SUNRAST, AV_CODEC_ID_SVG, AV_CODEC_ID_TARGA,
    AV_CODEC_ID_TIFF, AV_CODEC_ID_V210X, AV_CODEC_ID_VBN, AV_CODEC_ID_WBMP, AV_CODEC_ID_WEBP,
    AV_CODEC_ID_XBM, AV_CODEC_ID_XFACE, AV_CODEC_ID_XPM, AV_CODEC_ID_XWD,
};

/// `sizeof(((IdStrMap *)0)->str)` upstream: `char str[12]`.
pub const ID_STR_MAP_STR_LEN: usize = 12;

/// Upstream `typedef struct IdStrMap { enum AVCodecID id; char str[12]; }`
/// (libavformat/img2.h). The Rust port keeps the same bytes as a
/// `&'static str`; [`ID_STR_MAP_STR_LEN`] mirrors the fixed upstream
/// buffer size and the const assertion below enforces it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdStrMap {
    /// `enum AVCodecID id` (ABI-stable i32).
    pub id: i32,
    /// `char str[12]`, NUL-terminated upstream.
    pub str: &'static str,
}

/// Upstream `const IdStrMap ff_img_tags[]` — the `IMG_TAGS(TAG)` X-macro
/// expansion, in source order, including the `TAG(NONE, )` terminator
/// `{ AV_CODEC_ID_NONE, "" }` that ends the table.
// Kept in the aligned X-macro layout (same pattern as avlanguage.rs /
// raw.rs): one row per line, columns aligned like the C source.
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
    IdStrMap { id: AV_CODEC_ID_MPEG1VIDEO, str: "mpg1-img" },
    IdStrMap { id: AV_CODEC_ID_MPEG2VIDEO, str: "mpg2-img" },
    IdStrMap { id: AV_CODEC_ID_MPEG4,      str: "mpg4-img" },
    IdStrMap { id: AV_CODEC_ID_RAWVIDEO,   str: "y" },
    IdStrMap { id: AV_CODEC_ID_RAWVIDEO,   str: "raw" },
    IdStrMap { id: AV_CODEC_ID_BMP,        str: "bmp" },
    IdStrMap { id: AV_CODEC_ID_TARGA,      str: "tga" },
    IdStrMap { id: AV_CODEC_ID_TIFF,       str: "tiff" },
    IdStrMap { id: AV_CODEC_ID_TIFF,       str: "tif" },
    IdStrMap { id: AV_CODEC_ID_TIFF,       str: "dng" },
    IdStrMap { id: AV_CODEC_ID_RW2,        str: "rw2" },
    IdStrMap { id: AV_CODEC_ID_SGI,        str: "sgi" },
    IdStrMap { id: AV_CODEC_ID_PTX,        str: "ptx" },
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
    IdStrMap { id: AV_CODEC_ID_V210X,      str: "yuv10" },
    IdStrMap { id: AV_CODEC_ID_WEBP,       str: "webp" },
    IdStrMap { id: AV_CODEC_ID_XBM,        str: "xbm" },
    IdStrMap { id: AV_CODEC_ID_XPM,        str: "xpm" },
    IdStrMap { id: AV_CODEC_ID_XFACE,      str: "xface" },
    IdStrMap { id: AV_CODEC_ID_XWD,        str: "xwd" },
    IdStrMap { id: AV_CODEC_ID_GEM,        str: "img" },
    IdStrMap { id: AV_CODEC_ID_GEM,        str: "ximg" },
    IdStrMap { id: AV_CODEC_ID_GEM,        str: "timg" },
    IdStrMap { id: AV_CODEC_ID_VBN,        str: "vbn" },
    IdStrMap { id: AV_CODEC_ID_JPEGXL,     str: "jxl" },
    IdStrMap { id: AV_CODEC_ID_JPEGXS,     str: "jxs" },
    IdStrMap { id: AV_CODEC_ID_QOI,        str: "qoi" },
    IdStrMap { id: AV_CODEC_ID_RADIANCE_HDR, str: "hdr" },
    IdStrMap { id: AV_CODEC_ID_WBMP,       str: "wbmp" },
    // TAG(NONE, ) — the terminator row: { AV_CODEC_ID_NONE, "" }.
    IdStrMap { id: AV_CODEC_ID_NONE,       str: "" },
];

/// Compile-time mirror of the upstream `LENGTH_CHECK` static_assert:
/// `sizeof(#STR) <= sizeof(ff_img_tags->str)`, i.e. every tag string plus
/// its NUL terminator must fit in [`ID_STR_MAP_STR_LEN`] (12) bytes.
const _: () = {
    let mut i = 0;
    while i < FF_IMG_TAGS.len() {
        assert!(FF_IMG_TAGS[i].str.len() + 1 <= ID_STR_MAP_STR_LEN);
        i += 1;
    }
};

/// Byte-exact port of `av_strcasecmp` (libavutil/avstring.c), the C-string
/// case-insensitive compare used by `str2id`.
///
/// Both inputs are compared as C strings: the scan stops at the first NUL
/// byte or at the end of the slice, whichever comes first. Returns
/// `c1 - c2` (range `[-255, 255]`) with `uint8_t` byte semantics, so the
/// result is negative iff `a` sorts before `b`. Only ASCII `A`..`Z` are
/// folded; bytes `>= 0x80` compare by value.
#[must_use]
pub fn av_strcasecmp(a: &[u8], b: &[u8]) -> i32 {
    let mut i = 0usize;
    loop {
        // c1 = av_tolower(*a++); c2 = av_tolower(*b++);
        // Past the end of a slice the C string's NUL terminator is read.
        let c1 = av_tolower(a.get(i).copied().unwrap_or(0));
        let c2 = av_tolower(b.get(i).copied().unwrap_or(0));
        // } while (c1 && c1 == c2);
        if c1 == 0 || c1 != c2 {
            return c1 as i32 - c2 as i32;
        }
        i += 1;
    }
}

/// Byte-exact port of the `av_tolower` static inline (libavutil/avstring.h):
/// locale-independent ASCII `A`..`Z` -> `a`..`z` via `c ^= 0x20`; every
/// other byte (including `0x80..=0xFF`) is returned unchanged.
fn av_tolower(c: u8) -> u8 {
    if (b'A'..=b'Z').contains(&c) {
        c ^ 0x20
    } else {
        c
    }
}

/// Port of `static enum AVCodecID str2id(const IdStrMap *tags, const char *str)`.
///
/// The extension after the *last* `.` of `filename` (a C string: a NUL
/// byte terminates it) is compared with `av_strcasecmp` against each row
/// of `tags` in order until a row with `id == 0` ends the table. Returns
/// the first matching `id`, or `AV_CODEC_ID_NONE` when there is no dot or
/// no match.
fn str2id(tags: &[IdStrMap], filename: &[u8]) -> i32 {
    // str = strrchr(str, '.'); if (!str) return AV_CODEC_ID_NONE; str++;
    let dot = match filename.iter().rposition(|&byte| byte == b'.') {
        Some(dot) => dot,
        None => return AV_CODEC_ID_NONE,
    };
    let ext = &filename[dot + 1..];

    // while (tags->id) {
    //     if (!av_strcasecmp(str, tags->str)) return tags->id;
    //     tags++;
    // }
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

/// Port of `enum AVCodecID ff_guess_image2_codec(const char *filename)`
/// (declared in libavformat/internal.h, used by the image2 demuxer and by
/// `av_guess_codec`/probe paths in format.c).
///
/// `filename` is interpreted as a C string: a NUL byte terminates it, so
/// bytes from the first NUL on are ignored. The extension after the last
/// `.` is matched case-insensitively against [`FF_IMG_TAGS`] in table
/// order; [`AV_CODEC_ID_NONE`] (0) is returned when there is no dot or no
/// match.
#[must_use]
pub fn ff_guess_image2_codec(filename: &[u8]) -> i32 {
    // C-string semantics: the first NUL byte terminates the filename.
    let filename = match filename.iter().position(|&byte| byte == 0) {
        Some(nul) => &filename[..nul],
        None => filename,
    };
    str2id(FF_IMG_TAGS, filename)
}
