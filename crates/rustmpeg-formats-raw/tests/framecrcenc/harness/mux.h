/* Minimal stub of libavformat/mux.h: FFOutputFormat with the callback
 * fields framecrcenc.c initialises. */
#ifndef MUX_H_STUB
#define MUX_H_STUB

#include "avformat.h"
#include "libavcodec/packet.h"

typedef struct FFOutputFormat {
    AVOutputFormat p;
    int (*write_header)(struct AVFormatContext *s);
    int (*write_packet)(struct AVFormatContext *s, AVPacket *pkt);
    int (*write_trailer)(struct AVFormatContext *s);
} FFOutputFormat;

/* libavformat/framecrcenc.c (defined there, declared in allformats.c). */
extern const FFOutputFormat ff_framecrc_muxer;

#endif
