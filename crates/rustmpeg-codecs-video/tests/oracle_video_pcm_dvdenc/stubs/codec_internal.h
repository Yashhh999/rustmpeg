/* Stub of libavcodec/codec_internal.h for the pcm-dvdenc.c oracle harness.
 * Only the FFCodec fields/macros pcm-dvdenc.c's descriptor table touches. */
#ifndef STUB_CODEC_INTERNAL_H
#define STUB_CODEC_INTERNAL_H

#include "avcodec.h"
#include "libavutil/channel_layout.h"

typedef struct FFCodec {
    AVCodec p;
    int priv_data_size;
    int (*init)(AVCodecContext *);
    int (*encode)(AVCodecContext *avctx, AVPacket *avpkt,
                  const AVFrame *frame, int *got_packet_ptr);
    const int *supported_samplerates;
    const AVChannelLayout *ch_layouts;
    const int *sample_fmts;
} FFCodec;

#define CODEC_LONG_NAME(str) .p.long_name = str
#define FF_CODEC_ENCODE_CB(func) .encode = (func)
#define CODEC_SAMPLERATES(...) \
    .supported_samplerates = (const int[]){ __VA_ARGS__, 0 }
#define CODEC_CH_LAYOUTS(...) \
    .ch_layouts = (const AVChannelLayout[]){ __VA_ARGS__, { 0 } }
#define CODEC_SAMPLEFMTS(...) \
    .sample_fmts = (const int[]){ __VA_ARGS__, AV_SAMPLE_FMT_NONE }

#endif
