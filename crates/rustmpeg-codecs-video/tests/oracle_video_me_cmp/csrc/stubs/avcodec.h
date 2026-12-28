/* Minimal avcodec.h stub for the me_cmp C oracle harness.
 *
 * Only the surface actually referenced by the verbatim release/9.1
 * libavcodec/me_cmp.c, libavcodec/me_cmp.h and the harness's own
 * mpegvideoenc.h stub is provided:
 *   - AVCodecContext (complete type: nsse16_c/nsse8_c read
 *     c->c.avctx->nsse_weight through a pointer),
 *   - av_log/AV_LOG_ERROR (libavutil/log.h, verbatim) and
 *     AVERROR/EINVAL (libavutil/error.h + <errno.h>) for ff_set_cmp,
 *   - av_assert2 (libavutil/avassert.h, verbatim; a no-op at the default
 *     ASSERT_LEVEL).
 * Everything else in the real avcodec.h is unrelated to me_cmp.c. */
#ifndef AVCODEC_AVCODEC_H
#define AVCODEC_AVCODEC_H

#include <stddef.h>
#include <stdint.h>
#include <errno.h>

#include "libavutil/avassert.h"
#include "libavutil/error.h"
#include "libavutil/log.h"

typedef struct AVCodecContext {
    /* The only AVCodecContext field me_cmp.c reads. */
    int nsse_weight;
} AVCodecContext;

/* ff_set_cmp comparison-function selection constants (avcodec.h). */
#define FF_CMP_SAD          0
#define FF_CMP_SSE          1
#define FF_CMP_SATD         2
#define FF_CMP_DCT          3
#define FF_CMP_PSNR         4
#define FF_CMP_BIT          5
#define FF_CMP_RD           6
#define FF_CMP_ZERO         7
#define FF_CMP_VSAD         8
#define FF_CMP_VSSE         9
#define FF_CMP_NSSE         10
#define FF_CMP_W53          11
#define FF_CMP_W97          12
#define FF_CMP_DCTMAX       13
#define FF_CMP_DCT264       14
#define FF_CMP_MEDIAN_SAD   15
#define FF_CMP_CHROMA       256

#endif /* AVCODEC_AVCODEC_H */
