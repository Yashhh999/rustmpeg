/* Stub of libavcodec/qpeldsp.h for the rv30dsp C oracle harness. */
#ifndef AVCODEC_STUB_QPELDSP_H
#define AVCODEC_STUB_QPELDSP_H

#include <stddef.h>
#include <stdint.h>

typedef void (*qpel_mc_func)(uint8_t *dst /* align width (8 or 16) */,
                             const uint8_t *src /* align 1 */,
                             ptrdiff_t stride);

void ff_put_pixels8x8_c(uint8_t *dst, const uint8_t *src, ptrdiff_t stride);
void ff_avg_pixels8x8_c(uint8_t *dst, const uint8_t *src, ptrdiff_t stride);
void ff_put_pixels16x16_c(uint8_t *dst, const uint8_t *src, ptrdiff_t stride);
void ff_avg_pixels16x16_c(uint8_t *dst, const uint8_t *src, ptrdiff_t stride);

#endif /* AVCODEC_STUB_QPELDSP_H */
