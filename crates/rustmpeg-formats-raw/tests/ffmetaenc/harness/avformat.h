/* Minimal stub of libavformat/avformat.h for the ffmetaenc.c oracle harness.
 * Only the types/fields/functions that ffmetaenc.c (and the harness) touch
 * are declared.  Field names and integer types match the real header. */
#ifndef AVFORMAT_H_STUB
#define AVFORMAT_H_STUB

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

#define NULL_IF_CONFIG_SMALL(x) (x)

/* AVFMT_* flags (libavformat/avformat.h, release/9.1). */
#define AVFMT_NOTIMESTAMPS 0x0080
#define AVFMT_NOSTREAMS    0x1000

typedef struct AVRational {
    int num;
    int den;
} AVRational;

typedef struct AVIOContext {
    void *opaque; /* harness: Buf* */
} AVIOContext;

typedef struct AVPacket {
    int dummy;
} AVPacket;

typedef struct AVDictionary AVDictionary;
typedef struct AVDictionaryEntry AVDictionaryEntry;

typedef struct AVStream {
    AVDictionary *metadata;
} AVStream;

typedef struct AVChapter {
    AVRational time_base;
    int64_t start;
    int64_t end;
    AVDictionary *metadata;
} AVChapter;

typedef struct AVFormatContext {
    AVIOContext *pb;
    AVDictionary *metadata;
    int nb_streams;
    AVStream **streams;
    int nb_chapters;
    AVChapter **chapters;
} AVFormatContext;

typedef struct AVOutputFormat {
    const char *name;
    const char *long_name;
    const char *extensions;
    int flags;
} AVOutputFormat;

typedef struct FFOutputFormat {
    AVOutputFormat p;
    int (*write_header)(struct AVFormatContext *s);
    int (*write_packet)(struct AVFormatContext *s, AVPacket *pkt);
    int (*write_trailer)(struct AVFormatContext *s);
} FFOutputFormat;

extern const FFOutputFormat ff_ffmetadata_muxer;

/* libavformat/avio.h */
void avio_write(AVIOContext *s, const unsigned char *buf, int size);
void avio_w8(AVIOContext *s, int b);
void avio_printf(AVIOContext *s, const char *fmt, ...);

#endif
