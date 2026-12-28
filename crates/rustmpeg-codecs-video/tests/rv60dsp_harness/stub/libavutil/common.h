/*
 * Minimal stub of libavutil/common.h for the rv60dsp oracle harness.
 *
 * Only the two helpers used by libavcodec/rv60dsp.c are provided, with
 * the VERBATIM bodies from FFmpeg release/9.1 libavutil/common.h:
 *
 *   static av_always_inline av_const uint8_t av_clip_uint8_c(int a)
 *   {
 *       if (a&(~0xFF)) return (~a)>>31;
 *       else           return a;
 *   }
 *
 *   static av_always_inline av_const int av_clip_intp2_c(int a, int p)
 *   {
 *       if (((unsigned)a + (1U << p)) & ~((2U << p) - 1))
 *           return (a >> 31) ^ ((1 << p) - 1);
 *       else
 *           return a;
 *   }
 *
 * av_always_inline / av_const are dropped (plain `static inline`), which
 * does not change the generated integer math under gcc -O2 -fwrapv.
 */
#ifndef LIBAVUTIL_COMMON_H
#define LIBAVUTIL_COMMON_H

#include <stdint.h>

static inline uint8_t av_clip_uint8_c(int a)
{
    if (a&(~0xFF)) return (~a)>>31;
    else           return a;
}

#define av_clip_uint8(a) av_clip_uint8_c(a)

static inline int av_clip_intp2_c(int a, int p)
{
    if (((unsigned)a + (1U << p)) & ~((2U << p) - 1))
        return (a >> 31) ^ ((1 << p) - 1);
    else
        return a;
}

#define av_clip_intp2(a, p) av_clip_intp2_c(a, p)

#endif /* LIBAVUTIL_COMMON_H */
