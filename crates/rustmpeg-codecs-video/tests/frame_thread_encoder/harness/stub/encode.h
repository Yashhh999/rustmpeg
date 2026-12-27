/* Stub of encode.h for the frame_thread_encoder C oracle. */
#ifndef AVCODEC_ENCODE_H
#define AVCODEC_ENCODE_H

#include "avcodec.h"

/* The harness mock (harness.c) implements the encode callback. */
int ff_encode_encode_cb(AVCodecContext *avctx, AVPacket *avpkt, AVFrame *frame,
                        int *got_packet);

#endif /* AVCODEC_ENCODE_H */
