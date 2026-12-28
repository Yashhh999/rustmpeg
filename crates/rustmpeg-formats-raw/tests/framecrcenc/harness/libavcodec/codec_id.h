/* Minimal stub of libavcodec/codec_id.h: only the AVCodecID values the
 * framecrc descriptor and the harness scenarios use, with the real
 * release/9.1 numeric values. */
#ifndef CODEC_ID_H_STUB
#define CODEC_ID_H_STUB

enum AVCodecID {
    AV_CODEC_ID_NONE = 0,
    AV_CODEC_ID_RAWVIDEO = 13,
    AV_CODEC_ID_PCM_S16LE = 0x10000,
    AV_CODEC_ID_PCM_S16BE = 0x10001,
};

const char *avcodec_get_name(enum AVCodecID id);

#endif
