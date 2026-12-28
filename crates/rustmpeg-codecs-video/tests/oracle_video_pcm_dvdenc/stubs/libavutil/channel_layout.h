/* Stub of libavutil/channel_layout.h for the pcm-dvdenc.c oracle harness.
 * Only the fields/macros pcm-dvdenc.c touches are provided. */
#ifndef STUB_AVUTIL_CHANNEL_LAYOUT_H
#define STUB_AVUTIL_CHANNEL_LAYOUT_H

#include <stdint.h>

typedef struct AVChannelLayout {
    int order;
    int nb_channels;
    union {
        uint64_t mask;
    } u;
} AVChannelLayout;

#define AV_CHANNEL_ORDER_NATIVE 0

/* AV_CHAN_* bit positions (libavutil/channel_layout.h). */
#define AV_CH_FRONT_LEFT             (1ULL << 0)
#define AV_CH_FRONT_RIGHT            (1ULL << 1)
#define AV_CH_FRONT_CENTER           (1ULL << 2)
#define AV_CH_LOW_FREQUENCY          (1ULL << 3)
#define AV_CH_BACK_LEFT              (1ULL << 4)
#define AV_CH_BACK_RIGHT             (1ULL << 5)
#define AV_CH_SIDE_LEFT              (1ULL << 9)
#define AV_CH_SIDE_RIGHT             (1ULL << 10)

#define AV_CH_LAYOUT_MONO              (AV_CH_FRONT_CENTER)
#define AV_CH_LAYOUT_STEREO            (AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT)
#define AV_CH_LAYOUT_SURROUND          (AV_CH_LAYOUT_STEREO | AV_CH_FRONT_CENTER)
#define AV_CH_LAYOUT_5POINT0           (AV_CH_LAYOUT_SURROUND | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT)
#define AV_CH_LAYOUT_5POINT1           (AV_CH_LAYOUT_5POINT0 | AV_CH_LOW_FREQUENCY)
#define AV_CH_LAYOUT_7POINT1           (AV_CH_LAYOUT_5POINT1 | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT)

#define AV_CHANNEL_LAYOUT_MASK(nb, m) { AV_CHANNEL_ORDER_NATIVE, (nb), { m } }
#define AV_CHANNEL_LAYOUT_MONO   AV_CHANNEL_LAYOUT_MASK(1, AV_CH_LAYOUT_MONO)
#define AV_CHANNEL_LAYOUT_STEREO AV_CHANNEL_LAYOUT_MASK(2, AV_CH_LAYOUT_STEREO)
#define AV_CHANNEL_LAYOUT_5POINT1 AV_CHANNEL_LAYOUT_MASK(6, AV_CH_LAYOUT_5POINT1)
#define AV_CHANNEL_LAYOUT_7POINT1 AV_CHANNEL_LAYOUT_MASK(8, AV_CH_LAYOUT_7POINT1)

#endif
