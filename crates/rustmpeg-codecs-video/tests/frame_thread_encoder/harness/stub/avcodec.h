/* Stub of avcodec.h for the frame_thread_encoder C oracle. */
#ifndef AVCODEC_AVCODEC_H
#define AVCODEC_AVCODEC_H

#include <errno.h>
#include <stdint.h>

#include "libavutil/attributes.h"
#include "libavutil/common.h"
#include "libavutil/frame.h"
#include "libavutil/log.h"
#include "libavcodec/packet.h"

/* libavcodec/codec.h */
#define AV_CODEC_CAP_FRAME_THREADS (1 << 12)

/* libavcodec/avcodec.h */
#define AV_CODEC_FLAG_QSCALE (1 << 1)
#define AV_CODEC_FLAG_PASS1  (1 << 9)

/* libavcodec/defs.h */
#define FF_THREAD_FRAME  1
#define FF_THREAD_SLICE  2

/* libavcodec/codec_id.h (the IDs frame_thread_encoder.c special-cases) */
#define AV_CODEC_ID_MJPEG   7
#define AV_CODEC_ID_HUFFYUV 25
#define AV_CODEC_ID_FFVHUFF 67
#define AV_CODEC_ID_RAWVIDEO 1000 /* placeholder, unused by the harness */

/* libavutil/error.h */
#define AVERROR(e) (-(e))

typedef struct AVCodec {
    const char *name;
    const char *long_name;
    int media_type;
    int id;
    int capabilities;
    const void *priv_class; /* only NULL-checked */
} AVCodec;

typedef struct AVCodecParameters AVCodecParameters;

typedef struct AVCodecContext {
    int codec_type;
    int codec_id;
    const AVCodec *codec;
    struct AVCodecInternal *internal;
    int thread_type;
    int active_thread_type;
    int thread_count;
    int flags;
    void *priv_data;
    /* Fields frame_thread_encoder.c copies (assignment-only in the harness). */
    uint16_t *intra_matrix;
    uint16_t *chroma_intra_matrix;
    uint16_t *inter_matrix;
    void *opaque;
    void *get_encode_buffer;
    void *execute;
    void *execute2;
    char *stats_in;
} AVCodecContext;

/* options.c / avcodec.c */
AVCodecContext *avcodec_alloc_context3(const AVCodec *codec);
void avcodec_free_context(AVCodecContext **pavctx);
int avcodec_open2(AVCodecContext *avctx, const AVCodec *codec, void *options);

#endif /* AVCODEC_AVCODEC_H */
