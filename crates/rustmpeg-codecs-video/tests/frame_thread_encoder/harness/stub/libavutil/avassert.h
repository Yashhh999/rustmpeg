/* Stub of libavutil/avassert.h for the frame_thread_encoder C oracle. */
#ifndef AVUTIL_AVASSERT_H
#define AVUTIL_AVASSERT_H

#include <stdio.h>
#include <stdlib.h>

/* av_assert0 is always active (abort on failure). */
#define av_assert0(cond)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "Assertion %s failed at %s:%d\n", #cond, __FILE__,  \
                    __LINE__);                                                  \
            abort();                                                            \
        }                                                                       \
    } while (0)

/* av_assert1/2 are disabled in release builds (ASSERT_LEVEL == 0). */
#define av_assert1(cond) do { } while (0)
#define av_assert2(cond) do { } while (0)

#endif /* AVUTIL_AVASSERT_H */
