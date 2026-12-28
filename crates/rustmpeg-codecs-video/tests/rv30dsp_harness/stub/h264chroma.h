/* Stub of libavcodec/h264chroma.h for the rv30dsp C oracle harness. */
#ifndef AVCODEC_STUB_H264CHROMA_H
#define AVCODEC_STUB_H264CHROMA_H

#include <stddef.h>
#include <stdint.h>

typedef void (*h264_chroma_mc_func)(uint8_t *dst /* align width * (bit_depth+7)/8 */,
                                    const uint8_t *src /* align (bit_depth+7)/8) */,
                                    ptrdiff_t srcStride, int h, int x, int y);

typedef struct H264ChromaContext {
    h264_chroma_mc_func put_h264_chroma_pixels_tab[4];
    h264_chroma_mc_func avg_h264_chroma_pixels_tab[4];
} H264ChromaContext;

void ff_h264chroma_init(H264ChromaContext *c, int bit_depth);

#endif /* AVCODEC_STUB_H264CHROMA_H */
