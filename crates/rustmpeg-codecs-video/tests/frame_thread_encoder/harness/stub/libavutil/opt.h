/* Stub of libavutil/opt.h for the frame_thread_encoder C oracle. */
#ifndef AVUTIL_OPT_H
#define AVUTIL_OPT_H

#include <stdint.h>

/* The harness never sets private options: "context"/"non_deterministic" are
 * reported as not-found, exactly like av_opt_get_int on an object without
 * those options. av_opt_copy is a no-op success. */
static inline int av_opt_get_int(void *obj, const char *name, int search_flags,
                                 int64_t *out)
{
    (void)obj;
    (void)name;
    (void)search_flags;
    (void)out;
    return -1; /* AVERROR_OPTION_NOT_FOUND-ish: < 0 */
}

static inline int av_opt_copy(void *dst, const void *src)
{
    (void)dst;
    (void)src;
    return 0;
}

#endif /* AVUTIL_OPT_H */
