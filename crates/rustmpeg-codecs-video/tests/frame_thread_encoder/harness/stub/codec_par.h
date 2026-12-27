/* Stub of codec_par.h for the frame_thread_encoder C oracle. */
#ifndef AVCODEC_CODEC_PAR_H
#define AVCODEC_CODEC_PAR_H

#include <stdint.h>

typedef struct AVCodecParameters {
    int codec_type;
    int codec_id;
    int width;
    int height;
} AVCodecParameters;

AVCodecParameters *avcodec_parameters_alloc(void);
void avcodec_parameters_free(AVCodecParameters **par);
int avcodec_parameters_from_context(AVCodecParameters *par,
                                    const AVCodecContext *codec);
int avcodec_parameters_to_context(AVCodecContext *codec,
                                  const AVCodecParameters *par);

#endif /* AVCODEC_CODEC_PAR_H */
