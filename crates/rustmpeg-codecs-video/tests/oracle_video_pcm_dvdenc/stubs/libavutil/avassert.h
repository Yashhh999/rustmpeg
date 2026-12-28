/* Stub of libavutil/avassert.h for the pcm-dvdenc.c oracle harness.
 * Mirrors the release-build (NDEBUG, HAVE_AV_CONFIG_H) expansion. */
#ifndef STUB_AVUTIL_AVASSERT_H
#define STUB_AVUTIL_AVASSERT_H

#include <stdlib.h>

#define av_assert0(cond) do { if (!(cond)) abort(); } while (0)
#define av_assert1(cond) ((void)0)
#define av_assert2(cond) ((void)0)
#define av_unreachable(msg) __builtin_unreachable()

#endif
