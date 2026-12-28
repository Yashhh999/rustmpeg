/*
 * Minimal avfilter.h stub for standalone compilation of the verbatim
 * libavfilter/scene_sad.c / scene_sad.h (FFmpeg release/9.1). The upstream
 * scene_sad.h only needs uint8_t, ptrdiff_t and uint64_t from avfilter.h.
 * config.h is included so the ARCH_X86 / HAVE_X86ASM guards see the same
 * values as the configured /home/vscode/ffmpeg9 tree (both 0 — the build
 * is --disable-asm), which is also what the live /usr/local/bin/ffmpeg 9.1
 * was built from. In the real tree config.h is reached transitively
 * (avfilter.h -> libavutil/avutil.h -> ... -> libavutil/internal.h).
 */
#ifndef AVFILTER_AVFILTER_H
#define AVFILTER_AVFILTER_H

#include <stddef.h>
#include <stdint.h>

#include "config.h"
#include "libavutil/common.h"

#endif /* AVFILTER_AVFILTER_H */
