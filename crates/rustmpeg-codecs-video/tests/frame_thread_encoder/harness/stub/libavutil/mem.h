/* Stub of libavutil/mem.h for the frame_thread_encoder C oracle. */
#ifndef AVUTIL_MEM_H
#define AVUTIL_MEM_H

#include <stdlib.h>
#include <string.h>

static inline void *av_mallocz(size_t size) { return calloc(1, size); }

static inline void *av_mallocz_array(size_t nmemb, size_t size)
{
    return calloc(nmemb, size);
}

static inline void av_freep(void *arg)
{
    void **p = arg;
    free(*p);
    *p = NULL;
}

static inline void *av_memdup(const void *p, size_t size)
{
    void *q = malloc(size);
    if (q)
        memcpy(q, p, size);
    return q;
}

#endif /* AVUTIL_MEM_H */
