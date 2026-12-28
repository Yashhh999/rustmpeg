/* Stub of libavutil/macros.h for the scpr3.c oracle harness.
 * Only the macros scpr3.c / scpr.h / qsort.h touch are provided. */
#ifndef STUB_MACROS_H
#define STUB_MACROS_H

#include <stddef.h>

#define FFSWAP(type,a,b) do { type SWAP_tmp = (a); (a) = (b); (b) = SWAP_tmp; } while (0)
#define FFMIN(a,b) ((a) > (b) ? (b) : (a))
#define FFMAX(a,b) ((a) > (b) ? (a) : (b))
/* Verbatim libavutil/macros.h semantics: ((x)>(y)) - ((x)<(y)).
 * (The previous revision parenthesized this as (a) > ((b) - ((a)<(b))),
 * which is a different function and corrupted AV_QSORT ordering.) */
#define FFDIFFSIGN(a,b) (((a)>(b)) - ((a)<(b)))
#define FF_ARRAY_ELEMS(a) (sizeof(a) / sizeof((a)[0]))

#define av_assert0(cond) ((void)0)
#define av_always_inline inline __attribute__((always_inline))
#define av_const
#define av_unused __attribute__((unused))
#define av_cold

#endif
