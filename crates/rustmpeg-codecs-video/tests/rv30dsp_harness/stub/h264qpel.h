/* Stub of libavcodec/h264qpel.h for the rv30dsp C oracle harness. */
#ifndef AVCODEC_STUB_H264QPEL_H
#define AVCODEC_STUB_H264QPEL_H

#include "qpeldsp.h"

typedef struct H264QpelContext {
    qpel_mc_func put_h264_qpel_pixels_tab[3][16];
    qpel_mc_func avg_h264_qpel_pixels_tab[3][16];
} H264QpelContext;

void ff_h264qpel_init(H264QpelContext *c, int bit_depth);

#endif /* AVCODEC_STUB_H264QPEL_H */
