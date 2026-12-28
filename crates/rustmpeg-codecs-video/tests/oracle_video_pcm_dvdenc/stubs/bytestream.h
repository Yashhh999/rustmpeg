/* Stub of libavcodec/bytestream.h for the pcm-dvdenc.c oracle harness.
 * Semantic copy of the real static-inline writers (bounds-checked, eof flag). */
#ifndef STUB_BYTESTREAM_H
#define STUB_BYTESTREAM_H

#include <stdint.h>

typedef struct PutByteContext {
    uint8_t *buffer, *buffer_end, *buffer_start;
    int eof;
} PutByteContext;

static inline void bytestream2_init_writer(PutByteContext *p, uint8_t *buf, int buf_size)
{
    p->buffer       = buf;
    p->buffer_start = buf;
    p->buffer_end   = buf + buf_size;
    p->eof          = 0;
}

static inline void bytestream2_put_be16(PutByteContext *p, const unsigned int value)
{
    if (!p->eof && (p->buffer_end - p->buffer >= 2)) {
        p->buffer[0] = (uint8_t)(value >> 8);
        p->buffer[1] = (uint8_t)value;
        p->buffer += 2;
    } else {
        p->eof = 1;
    }
}

static inline void bytestream2_put_byte(PutByteContext *p, const unsigned int value)
{
    if (!p->eof && (p->buffer_end - p->buffer >= 1)) {
        p->buffer[0] = (uint8_t)value;
        p->buffer += 1;
    } else {
        p->eof = 1;
    }
}

#endif
