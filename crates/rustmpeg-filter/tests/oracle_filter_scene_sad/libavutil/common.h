/*
 * Minimal libavutil/common.h stub for standalone compilation of the
 * verbatim libavfilter/scene_sad.c (FFmpeg release/9.1). In the real tree
 * scene_sad.h -> avfilter.h -> libavutil/avutil.h -> libavutil/common.h,
 * which is where scene_sad.c gets FFABS from. Only the FFABS definition is
 * reproduced (verbatim, including the upstream doc comment); nothing else
 * in common.h is referenced by scene_sad.c or the harness.
 */
#ifndef AV_UTIL_COMMON_H
#define AV_UTIL_COMMON_H

/**
 * Absolute value, Note, INT_MIN / INT64_MIN result in undefined behavior as they
 * are not representable as absolute values of their type. This is the same
 * as with *abs()
 * @see FFNABS()
 */
#define FFABS(a) ((a) >= 0 ? (a) : (-(a)))

#endif /* AV_UTIL_COMMON_H */
