/* Stub of libavutil/frame.h for the frame_thread_encoder C oracle.
 *
 * Only the fields/methods frame_thread_encoder.c (and the harness) touch are
 * modeled: av_frame_alloc/free/move_ref plus the pts/width/height/format
 * fields. The payload is opaque. */
#ifndef AVUTIL_FRAME_H
#define AVUTIL_FRAME_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct AVFrame {
    int64_t pts;
    int width;
    int height;
    int format;
} AVFrame;

static inline AVFrame *av_frame_alloc(void)
{
    return (AVFrame *)calloc(1, sizeof(AVFrame));
}

static inline void av_frame_free(AVFrame **frame)
{
    if (frame) {
        free(*frame);
        *frame = NULL;
    }
}

/* Shallow move: *dst = *src; memset(src, 0). */
static inline void av_frame_move_ref(AVFrame *dst, AVFrame *src)
{
    *dst = *src;
    memset(src, 0, sizeof(*src));
}

#endif /* AVUTIL_FRAME_H */
