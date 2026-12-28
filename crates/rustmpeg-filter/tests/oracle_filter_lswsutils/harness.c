/*
 * Oracle harness for libavfilter/lswsutils.c (FFmpeg release/9.1).
 *
 * Compiles the *verbatim* upstream lswsutils.c and drives ff_scale_image()
 * over a deterministic case matrix, dumping a transcript that the Rust port
 * replays.  Build:
 *
 *   gcc -O2 -fwrapv -Wall -Wextra -I. \
 *       -I/home/vscode/ffmpeg9-inst/include \
 *       -o harness harness.c lswsutils.c \
 *       /home/vscode/ffmpeg9-inst/lib/libswscale.a \
 *       /home/vscode/ffmpeg9-inst/lib/libavutil.a \
 *       -lm -lz -latomic -pthread
 *
 * Transcript wire format (one record per case, all integers decimal):
 *
 *   CASE <idx> <src_fmt_name> <dst_fmt_name> <src_w> <src_h> <dst_w> <dst_h> <pattern> <neg>
 *   SRCHASH <u64>         FNV-1a 64 of the concatenated source plane bytes
 *   RET <ret>             ff_scale_image() return value
 *   DSTLS <ls0> <ls1> <ls2> <ls3>
 *   DST <hex>             visible destination bytes: per plane, row by row,
 *                         av_image_get_linesize(fmt,w,plane) bytes per row
 *                         (PAL8 plane 1: the whole 1024-byte palette)
 *
 * `neg` = 1 marks a negative-stride (vertically flipped) source: the
 * harness fills and hashes the plane buffers normally, then advances each
 * plane pointer to its top row and negates the linesize before calling
 * ff_scale_image().  The Rust replay passes the same buffers with negated
 * linesizes.
 *
 * The source image is NOT dumped: it is regenerated in Rust from the case
 * parameters (the harness resets the LCG per case and allocates the source
 * with av_image_alloc(..., align=32)); SRCHASH proves the regeneration is
 * byte-identical.  For RET < 0 the DSTLS/DST records still appear
 * (zeros / empty).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavutil/imgutils.h"
#include "libavutil/pixdesc.h"
#include "libavutil/pixfmt.h"
#include "lswsutils.h"

typedef struct Case {
    const char *src_name;
    const char *dst_name;
    int src_w, src_h, dst_w, dst_h;
    int pattern;
    int neg; /* negative-stride (vertically flipped) source */
} Case;

#include "cases.inc"

/* ------------------------------------------------------------------ utils */

static uint32_t rng_state;

static uint32_t rnd(void)
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

static uint64_t fnv1a(const uint8_t *data, size_t n, uint64_t h)
{
    for (size_t i = 0; i < n; i++) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void dump_hex(const uint8_t *data, size_t n)
{
    static const char hexdig[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        putchar(hexdig[data[i] >> 4]);
        putchar(hexdig[data[i] & 15]);
    }
}

static int plane_height(const AVPixFmtDescriptor *desc, int h, int plane)
{
    int s = (plane == 1 || plane == 2) ? desc->log2_chroma_h : 0;
    return AV_CEIL_RSHIFT(h, s);
}

/* Fill the whole plane buffer (linesize * height bytes) deterministically. */
static void fill_plane(uint8_t *buf, int linesize, int height, int pattern,
                       int plane, int w)
{
    size_t n = (size_t)linesize * height;
    switch (pattern) {
    case 0: /* LCG noise */
        for (size_t i = 0; i < n; i++)
            buf[i] = (uint8_t)rnd();
        break;
    case 1: /* horizontal gradient + plane offset */
        for (int y = 0; y < height; y++)
            for (int x = 0; x < linesize; x++)
                buf[(size_t)y * linesize + x] = (uint8_t)(x * 7 + y * 13 + plane * 31);
        break;
    case 2: /* checker */
        for (int y = 0; y < height; y++)
            for (int x = 0; x < linesize; x++)
                buf[(size_t)y * linesize + x] = ((x + y) & 1) ? 0xFF : 0x00;
        break;
    case 3: /* zero */
        memset(buf, 0, n);
        break;
    case 4: /* 0xFF */
        memset(buf, 0xFF, n);
        break;
    case 5: /* ramp over the visible width, poison padding with 0xA5 */
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < w; x++)
                buf[(size_t)y * linesize + x] = (uint8_t)(x * 255 / (w > 1 ? w - 1 : 1));
            for (int x = w; x < linesize; x++)
                buf[(size_t)y * linesize + x] = 0xA5;
        }
        break;
    case 6: /* float-friendly: float32 samples in [0, 1) */
        for (int y = 0; y < height; y++)
            for (int x = 0; x < linesize / 4; x++) {
                uint32_t r = rnd();
                ((float *)(buf + (size_t)y * linesize))[x] =
                    (float)(r >> 8) * (1.0f / 16777216.0f);
            }
        break;
    default:
        for (size_t i = 0; i < n; i++)
            buf[i] = (uint8_t)(i * 11 + 3);
        break;
    }
}

/* ------------------------------------------------------------------- main */

static void run_case(int idx, const Case *cs)
{
    enum AVPixelFormat src_fmt = av_get_pix_fmt(cs->src_name);
    enum AVPixelFormat dst_fmt = av_get_pix_fmt(cs->dst_name);
    uint8_t *src_data[4] = { 0 };
    uint8_t *dst_data[4] = { 0 };
    int src_linesize[4] = { 0 };
    int dst_linesize[4] = { 0 };
    uint64_t srchash = 14695981039346656037ULL;
    uint8_t *src_base = NULL;
    int ret;

    printf("CASE %d %s %s %d %d %d %d %d %d\n", idx, cs->src_name, cs->dst_name,
           cs->src_w, cs->src_h, cs->dst_w, cs->dst_h, cs->pattern, cs->neg);

    /* Per-case LCG seed so every case is independently reproducible. */
    rng_state = 0x12345678u ^ (uint32_t)(idx * 2654435761u);

    /* Allocate the source with 32-byte aligned linesizes (real-frame
     * shape) and fill every byte deterministically. */
    if (src_fmt != AV_PIX_FMT_NONE && cs->src_w > 0 && cs->src_h > 0) {
        const AVPixFmtDescriptor *sdesc = av_pix_fmt_desc_get(src_fmt);
        int salloc = av_image_alloc(src_data, src_linesize, cs->src_w, cs->src_h,
                                    src_fmt, 32);
        if (salloc < 0) {
            /* hwaccel formats: av_image_alloc refuses them; hand
             * ff_scale_image() dummy planes so the sws_getContext()
             * rejection path is still exercised.  One block, like
             * av_image_alloc, so only plane 0 is freed below. */
            uint8_t *base = av_malloc(4 * 64 * 64);
            for (int p = 0; p < 4; p++) {
                src_data[p] = base ? base + p * 64 * 64 : NULL;
                src_linesize[p] = 64;
            }
            if (base)
                memset(base, 0x5A, 4 * 64 * 64);
        } else {
            for (int p = 0; p < 4; p++) {
                if (!src_data[p])
                    continue;
                int ph = sdesc ? plane_height(sdesc, cs->src_h, p) : cs->src_h;
                if (sdesc && (sdesc->flags & AV_PIX_FMT_FLAG_PAL) && p == 1) {
                    /* palette blob: linesize is 0 but the plane is 1024 bytes */
                    fill_plane(src_data[p], 256 * 4, 1, cs->pattern, p, 256 * 4);
                } else {
                    fill_plane(src_data[p], src_linesize[p], ph, cs->pattern, p, cs->src_w);
                }
            }
        }
    }

    for (int p = 0; p < 4; p++) {
        if (!src_data[p])
            continue;
        const AVPixFmtDescriptor *sdesc = av_pix_fmt_desc_get(src_fmt);
        int ph = sdesc ? plane_height(sdesc, cs->src_h, p) : cs->src_h;
        size_t n = (sdesc && (sdesc->flags & AV_PIX_FMT_FLAG_PAL) && p == 1)
                       ? (size_t)256 * 4
                       : (size_t)src_linesize[p] * ph;
        srchash = fnv1a(src_data[p], n, srchash);
    }
    printf("SRCHASH %llu\n", (unsigned long long)srchash);

    /* Negative-stride view: keep the allocation base for freeing, then
     * point each plane at its top row (the last row in memory) and
     * negate the linesize.  Row y is then read at data[p] + y*linesize
     * = base + (ph-1-y)*|linesize|, the C convention. */
    src_base = src_data[0];
    if (cs->neg) {
        const AVPixFmtDescriptor *sdesc = av_pix_fmt_desc_get(src_fmt);
        for (int p = 0; p < 4; p++) {
            if (!src_data[p])
                continue;
            int ph = sdesc ? plane_height(sdesc, cs->src_h, p) : cs->src_h;
            src_data[p] += (size_t)(ph - 1) * src_linesize[p];
            src_linesize[p] = -src_linesize[p];
        }
    }

    ret = ff_scale_image(dst_data, dst_linesize, cs->dst_w, cs->dst_h, dst_fmt,
                         src_data, src_linesize,
                         cs->src_w, cs->src_h, src_fmt, NULL);

    printf("RET %d\n", ret);
    printf("DSTLS %d %d %d %d\n", dst_linesize[0], dst_linesize[1],
           dst_linesize[2], dst_linesize[3]);
    printf("DST ");
    if (ret >= 0) {
        const AVPixFmtDescriptor *ddesc = av_pix_fmt_desc_get(dst_fmt);
        for (int p = 0; p < 4; p++) {
            if (!dst_data[p])
                continue;
            int ph = plane_height(ddesc, cs->dst_h, p);
            int row = av_image_get_linesize(dst_fmt, cs->dst_w, p);
            if (ddesc && (ddesc->flags & AV_PIX_FMT_FLAG_PAL) && p == 1) {
                /* palette plane: the whole 1024-byte plane */
                dump_hex(dst_data[p], 256 * 4);
            } else {
                for (int y = 0; y < ph; y++)
                    dump_hex(dst_data[p] + (size_t)y * dst_linesize[p], row);
            }
        }
    }
    printf("\n");

    /* av_image_alloc() hands out ONE block: only plane 0 owns it.  For
     * negative-stride cases src_data[0] was advanced into the block, so
     * free the saved base. */
    av_freep(&src_base);
    av_freep(&dst_data[0]);
}

int main(void)
{
    for (int c = 0; c < NCASES; c++)
        run_case(c, &CASES[c]);
    for (int c = 0; c < NERR; c++)
        run_case(NCASES + c, &ERR_CASES[c]);
    return 0;
}
