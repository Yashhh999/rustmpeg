/* Minimal stub of libavformat/avformat.h for the framecrcenc.c /
 * framehash.c oracle harness.  Only the types/fields/functions the two C
 * files (and the harness) touch are declared.  Field names and integer
 * types match the real header. */
#ifndef AVFORMAT_H_STUB
#define AVFORMAT_H_STUB

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

#include "libavutil/avutil.h"
#include "libavutil/channel_layout.h"
#include "libavutil/rational.h"
#include "libavcodec/codec_id.h"
#include "libavcodec/codec_par.h"
#include "libavcodec/packet.h"

/* AVFMT_* flags (libavformat/avformat.h, release/9.1). */
#define AVFMT_VARIABLE_FPS  0x00000400
#define AVFMT_NODIMENSIONS  0x00000800
#define AVFMT_TS_NONSTRICT  0x00020000
#define AVFMT_TS_NEGATIVE   0x00040000

/* AVFMT_FLAG_* (libavformat/avformat.h). */
#define AVFMT_FLAG_BITEXACT 0x00000400

typedef struct AVIOContext {
    void *opaque; /* harness: Buf* */
} AVIOContext;

typedef struct AVStream {
    AVCodecParameters *codecpar;
    AVRational         time_base;
    AVRational         sample_aspect_ratio;
} AVStream;

typedef struct AVFormatContext {
    AVIOContext *pb;
    int          nb_streams;
    AVStream   **streams;
    int          flags;
} AVFormatContext;

typedef struct AVOutputFormat {
    const char    *name;
    const char    *long_name;
    const char    *extensions;
    enum AVCodecID audio_codec;
    enum AVCodecID video_codec;
    enum AVCodecID subtitle_codec;
    int            flags;
} AVOutputFormat;

/* libavformat/avio.h */
void avio_write(AVIOContext *s, const unsigned char *buf, int size);
void avio_printf(AVIOContext *s, const char *fmt, ...);

#endif
