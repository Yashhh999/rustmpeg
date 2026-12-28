/*
 * Oracle harness for libavformat/img2enc.c (FFmpeg release/9.1).
 *
 * Compile: gcc -O2 -fwrapv -o query_codec_oracle query_codec_oracle.c
 * Run:     ./query_codec_oracle > query_codec_oracle.expected
 *
 * The IMG_TAGS table below is the verbatim `IMG_TAGS(TAG)` expansion from
 * libavformat/img2.c (release/9.1), query_codec() is the verbatim static
 * function from libavformat/img2enc.c, and split_ts_us() is the verbatim
 * integer math from set_file_mtime(). The only non-upstream code is the
 * AVCodecID value header (generated from the release/9.1 enum) and main().
 *
 * The Rust port (crates/rustmpeg-formats-raw/src/img2enc.rs) must produce
 * byte-identical output for every line.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "codec_id_values.h"

typedef struct IdStrMap {
    enum AVCodecID id;
    char str[12];
} IdStrMap;

/* Verbatim libavformat/img2.c IMG_TAGS(TAG) expansion. */
static const IdStrMap ff_img_tags[] = {
    { AV_CODEC_ID_MJPEG, "jpeg" },
    { AV_CODEC_ID_MJPEG, "jpg" },
    { AV_CODEC_ID_MJPEG, "jps" },
    { AV_CODEC_ID_MJPEG, "mpo" },
    { AV_CODEC_ID_LJPEG, "ljpg" },
    { AV_CODEC_ID_JPEGLS, "jls" },
    { AV_CODEC_ID_PNG, "png" },
    { AV_CODEC_ID_PNG, "pns" },
    { AV_CODEC_ID_PNG, "mng" },
    { AV_CODEC_ID_PPM, "ppm" },
    { AV_CODEC_ID_PPM, "pnm" },
    { AV_CODEC_ID_PGM, "pgm" },
    { AV_CODEC_ID_PGMYUV, "pgmyuv" },
    { AV_CODEC_ID_PBM, "pbm" },
    { AV_CODEC_ID_PAM, "pam" },
    { AV_CODEC_ID_PFM, "pfm" },
    { AV_CODEC_ID_PHM, "phm" },
    { AV_CODEC_ID_CRI, "cri" },
    { AV_CODEC_ID_ALIAS_PIX, "pix" },
    { AV_CODEC_ID_DDS, "dds" },
    { AV_CODEC_ID_MPEG1VIDEO, "mpg1-img" },
    { AV_CODEC_ID_MPEG2VIDEO, "mpg2-img" },
    { AV_CODEC_ID_MPEG4, "mpg4-img" },
    { AV_CODEC_ID_RAWVIDEO, "y" },
    { AV_CODEC_ID_RAWVIDEO, "raw" },
    { AV_CODEC_ID_BMP, "bmp" },
    { AV_CODEC_ID_TARGA, "tga" },
    { AV_CODEC_ID_TIFF, "tiff" },
    { AV_CODEC_ID_TIFF, "tif" },
    { AV_CODEC_ID_TIFF, "dng" },
    { AV_CODEC_ID_RW2, "rw2" },
    { AV_CODEC_ID_SGI, "sgi" },
    { AV_CODEC_ID_PTX, "ptx" },
    { AV_CODEC_ID_PHOTOCD, "pcd" },
    { AV_CODEC_ID_PCX, "pcx" },
    { AV_CODEC_ID_QDRAW, "pic" },
    { AV_CODEC_ID_QDRAW, "pct" },
    { AV_CODEC_ID_QDRAW, "pict" },
    { AV_CODEC_ID_SUNRAST, "sun" },
    { AV_CODEC_ID_SUNRAST, "ras" },
    { AV_CODEC_ID_SUNRAST, "rs" },
    { AV_CODEC_ID_SUNRAST, "im1" },
    { AV_CODEC_ID_SUNRAST, "im8" },
    { AV_CODEC_ID_SUNRAST, "im24" },
    { AV_CODEC_ID_SUNRAST, "im32" },
    { AV_CODEC_ID_SUNRAST, "sunras" },
    { AV_CODEC_ID_SVG, "svg" },
    { AV_CODEC_ID_SVG, "svgz" },
    { AV_CODEC_ID_JPEG2000, "j2c" },
    { AV_CODEC_ID_JPEG2000, "jp2" },
    { AV_CODEC_ID_JPEG2000, "jpc" },
    { AV_CODEC_ID_JPEG2000, "j2k" },
    { AV_CODEC_ID_DPX, "dpx" },
    { AV_CODEC_ID_EXR, "exr" },
    { AV_CODEC_ID_PICTOR, "pic" },
    { AV_CODEC_ID_V210X, "yuv10" },
    { AV_CODEC_ID_WEBP, "webp" },
    { AV_CODEC_ID_XBM, "xbm" },
    { AV_CODEC_ID_XPM, "xpm" },
    { AV_CODEC_ID_XFACE, "xface" },
    { AV_CODEC_ID_XWD, "xwd" },
    { AV_CODEC_ID_GEM, "img" },
    { AV_CODEC_ID_GEM, "ximg" },
    { AV_CODEC_ID_GEM, "timg" },
    { AV_CODEC_ID_VBN, "vbn" },
    { AV_CODEC_ID_JPEGXL, "jxl" },
    { AV_CODEC_ID_JPEGXS, "jxs" },
    { AV_CODEC_ID_QOI, "qoi" },
    { AV_CODEC_ID_RADIANCE_HDR, "hdr" },
    { AV_CODEC_ID_WBMP, "wbmp" },
    { AV_CODEC_ID_NONE, "" },
};

/* Verbatim static int query_codec(enum AVCodecID id, int std_compliance)
 * from libavformat/img2enc.c (FF_COMPLIANCE_NORMAL == 0). */
static int query_codec(enum AVCodecID id, int std_compliance)
{
    int i;
    for (i = 0; ff_img_tags[i].id != AV_CODEC_ID_NONE; i++)
        if (ff_img_tags[i].id == id)
            return 1;

    // Anything really can be stored in img2
    return std_compliance < 0;
}

/* Verbatim integer math from set_file_mtime() (libavformat/img2enc.c). */
static void split_ts_us(int64_t ts_us, int64_t *sec, int64_t *usec)
{
    *sec  = ts_us / 1000000;
    *usec = ts_us % 1000000;

    if (*usec < 0) {
        (*sec)--;
        *usec += 1000000;
    }
}

int main(void)
{
    static const enum AVCodecID ids[] = {
        AV_CODEC_ID_MJPEG, AV_CODEC_ID_LJPEG, AV_CODEC_ID_JPEGLS,
        AV_CODEC_ID_PNG, AV_CODEC_ID_PPM, AV_CODEC_ID_PGM,
        AV_CODEC_ID_PGMYUV, AV_CODEC_ID_PBM, AV_CODEC_ID_PAM,
        AV_CODEC_ID_PFM, AV_CODEC_ID_PHM, AV_CODEC_ID_CRI,
        AV_CODEC_ID_ALIAS_PIX, AV_CODEC_ID_DDS, AV_CODEC_ID_MPEG1VIDEO,
        AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4, AV_CODEC_ID_RAWVIDEO,
        AV_CODEC_ID_BMP, AV_CODEC_ID_TARGA, AV_CODEC_ID_TIFF,
        AV_CODEC_ID_RW2, AV_CODEC_ID_SGI, AV_CODEC_ID_PTX,
        AV_CODEC_ID_PHOTOCD, AV_CODEC_ID_PCX, AV_CODEC_ID_QDRAW,
        AV_CODEC_ID_SUNRAST, AV_CODEC_ID_SVG, AV_CODEC_ID_JPEG2000,
        AV_CODEC_ID_DPX, AV_CODEC_ID_EXR, AV_CODEC_ID_PICTOR,
        AV_CODEC_ID_V210X, AV_CODEC_ID_WEBP, AV_CODEC_ID_XBM,
        AV_CODEC_ID_XPM, AV_CODEC_ID_XFACE, AV_CODEC_ID_XWD,
        AV_CODEC_ID_GEM, AV_CODEC_ID_VBN, AV_CODEC_ID_JPEGXL,
        AV_CODEC_ID_JPEGXS, AV_CODEC_ID_QOI, AV_CODEC_ID_RADIANCE_HDR,
        AV_CODEC_ID_WBMP, AV_CODEC_ID_H264, AV_CODEC_ID_GIF,
        AV_CODEC_ID_FITS, AV_CODEC_ID_AV1, AV_CODEC_ID_NONE,
    };
    static const int compliances[] = { -1, 0, 1, 2 };
    static const int64_t tss[] = {
        0, 1, -1, 999999, 1000000, 1000001, -999999, -1000000,
        -1000001, 1500000, -1500000, 123456789, -123456789,
        INT64_MAX, INT64_MAX - 1, INT64_MIN, INT64_MIN + 1,
        1000000000000LL, -1000000000000LL,
    };
    size_t i, j;

    for (i = 0; i < sizeof(ids) / sizeof(ids[0]); i++) {
        for (j = 0; j < sizeof(compliances) / sizeof(compliances[0]); j++) {
            printf("qc %d %d %d\n", (int)ids[i], compliances[j],
                   query_codec(ids[i], compliances[j]));
        }
    }
    for (i = 0; i < sizeof(tss) / sizeof(tss[0]); i++) {
        int64_t sec, usec;
        split_ts_us(tss[i], &sec, &usec);
        printf("ts %lld %lld %lld\n", (long long)tss[i], (long long)sec,
               (long long)usec);
    }
    return 0;
}
