/* Stub of libavcodec/mathops.h for the rv30dsp C oracle harness.
 * Only MAX_NEG_CROP and the ff_crop_tab declaration are needed by
 * rv30dsp.c; the table itself is defined (with the real mathtables.c
 * layout) in the harness. */
#ifndef AVCODEC_STUB_MATHOPS_H
#define AVCODEC_STUB_MATHOPS_H

#include <stdint.h>

#define MAX_NEG_CROP 1024

extern const uint8_t ff_crop_tab[256 + 2 * MAX_NEG_CROP];

#endif /* AVCODEC_STUB_MATHOPS_H */
