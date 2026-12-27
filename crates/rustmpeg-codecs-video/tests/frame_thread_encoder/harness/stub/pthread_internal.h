/* Stub of pthread_internal.h for the frame_thread_encoder C oracle. */
#ifndef AVCODEC_PTHREAD_INTERNAL_H
#define AVCODEC_PTHREAD_INTERNAL_H

#include <stddef.h>

#include "avcodec.h"

#define THREAD_SENTINEL 0 /* This forbids putting a mutex/condition variable at the front. */

#define OFFSET_ARRAY(...) __VA_ARGS__, THREAD_SENTINEL
#define DEFINE_OFFSET_ARRAY(type, name, cnt_variable, mutexes, conds)         \
    static const unsigned name ## _offsets[] = { offsetof(type, cnt_variable), \
                                                 OFFSET_ARRAY mutexes,         \
                                                 OFFSET_ARRAY conds }

int ff_pthread_init(void *obj, const unsigned offsets[]);
void ff_pthread_free(void *obj, const unsigned offsets[]);

#endif /* AVCODEC_PTHREAD_INTERNAL_H */
