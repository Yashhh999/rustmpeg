/* Stub of libavcodec/avcodec.h for the pcm-dvdenc.c oracle harness.
 * Only the fields/macros pcm-dvdenc.c touches are provided. */
#ifndef STUB_AVCODEC_H
#define STUB_AVCODEC_H

#include <errno.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#include "libavutil/channel_layout.h"

#define av_cold
#define av_always_inline inline

#define AVERROR(e) (-(e))
#define AV_LOG_ERROR 16
#define FFALIGN(x, a) (((x) + (a) - 1) & ~((a) - 1))

enum AVSampleFormat {
    AV_SAMPLE_FMT_NONE = -1,
    AV_SAMPLE_FMT_U8,
    AV_SAMPLE_FMT_S16,
    AV_SAMPLE_FMT_S32,
    AV_SAMPLE_FMT_FLT,
    AV_SAMPLE_FMT_DBL,
    AV_SAMPLE_FMT_U8P,
    AV_SAMPLE_FMT_S16P,
    AV_SAMPLE_FMT_S32P,
    AV_SAMPLE_FMT_FLTP,
    AV_SAMPLE_FMT_DBLP,
    AV_SAMPLE_FMT_S64,
    AV_SAMPLE_FMT_S64P,
    AV_SAMPLE_FMT_DSD,
    AV_SAMPLE_FMT_NB,
};

#define AVMEDIA_TYPE_AUDIO 1
#define AV_CODEC_ID_PCM_DVD 297

#define AV_CODEC_CAP_DR1                     0x0001
#define AV_CODEC_CAP_SMALL_LAST_FRAME        0x0020
#define AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE 0x0400

typedef struct AVCodecContext {
    int sample_rate;
    enum AVSampleFormat sample_fmt;
    int bits_per_coded_sample;
    int block_align;
    int64_t bit_rate;
    AVChannelLayout ch_layout;
    int frame_size;
    void *priv_data;
} AVCodecContext;

typedef struct AVFrame {
    int nb_samples;
    uint8_t *data[8];
} AVFrame;

typedef struct AVPacket {
    uint8_t *data;
    int size;
} AVPacket;

typedef struct AVCodec {
    const char *name;
    const char *long_name;
    int type;
    int id;
    int capabilities;
} AVCodec;

/* av_log(): dropped (no log context in the harness). */
static inline void av_log(void *avcl, int level, const char *fmt, ...)
{
    (void)avcl;
    (void)level;
    (void)fmt;
}

#endif
