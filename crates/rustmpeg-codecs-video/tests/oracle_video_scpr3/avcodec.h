/* Stub of libavcodec/avcodec.h for the scpr3.c oracle harness.
 * Only the fields/macros scpr3.c + scpr.h touch are provided.
 * av_frame_copy() is a semantic copy of the real one for a single
 * 4-byte-packed plane: width*4 bytes per row (av_image_copy_plane). */
#ifndef STUB_AVCODEC_H
#define STUB_AVCODEC_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "libavutil/macros.h"

/* -MKTAG('I','N','D','A') */
#define AVERROR_INVALIDDATA (-1094995529)

typedef struct AVCodecContext {
    int width;
    int height;
    int bits_per_coded_sample;
    void *priv_data;
} AVCodecContext;

typedef struct AVFrame {
    uint8_t *data[8];
    int linesize[8];
    int width;
    int height;
} AVFrame;

static av_always_inline int av_frame_copy(AVFrame *dst, const AVFrame *src)
{
    int y;
    if (dst->width != src->width || dst->height != src->height)
        return AVERROR_INVALIDDATA;
    for (y = 0; y < dst->height; y++) {
        memcpy(dst->data[0] + (ptrdiff_t)y * dst->linesize[0],
               src->data[0] + (ptrdiff_t)y * src->linesize[0],
               (size_t)dst->width * 4);
    }
    return 0;
}

#endif
