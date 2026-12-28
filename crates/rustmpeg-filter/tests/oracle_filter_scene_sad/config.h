/*
 * Minimal config.h stub for standalone compilation of the verbatim
 * libavfilter/scene_sad.c (FFmpeg release/9.1). scene_sad.c reaches config.h
 * only transitively (avfilter.h -> libavutil/avutil.h -> ... ->
 * libavutil/internal.h) and consults it only for the ARCH_X86 / HAVE_X86ASM
 * guards around ff_scene_sad_get_fn_x86(); both are 0 in the configured
 * /home/vscode/ffmpeg9 tree (the source of the live /usr/local/bin/ffmpeg
 * 9.1, built --disable-asm), so the scalar C kernels are the oracle. Values
 * kept identical to that tree.
 */
#ifndef AV_CONFIG_H
#define AV_CONFIG_H
#define ARCH_X86 0
#define HAVE_X86ASM 0
#endif /* AV_CONFIG_H */
