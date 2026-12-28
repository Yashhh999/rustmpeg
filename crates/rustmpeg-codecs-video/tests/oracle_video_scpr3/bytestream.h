/* Stub of libavcodec/bytestream.h for the scpr3.c oracle harness.
 * Semantic copy of the real static-inline checked readers: overread
 * returns 0 and clamps the cursor; the _u variants are unchecked. */
#ifndef STUB_BYTESTREAM_H
#define STUB_BYTESTREAM_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "libavutil/macros.h"

typedef struct GetByteContext {
    const uint8_t *buffer, *buffer_end, *buffer_start;
} GetByteContext;

static av_always_inline void bytestream2_init(GetByteContext *g,
                                              const uint8_t *buf, int buf_size)
{
    g->buffer       = buf;
    g->buffer_start = buf;
    g->buffer_end   = buf + buf_size;
}

static av_always_inline int bytestream2_get_bytes_left(const GetByteContext *g)
{
    return (int)(g->buffer_end - g->buffer);
}

static av_always_inline void bytestream2_skip(GetByteContext *g, unsigned int size)
{
    g->buffer += FFMIN(g->buffer_end - g->buffer, size);
}

static av_always_inline unsigned int bytestream2_get_byteu(GetByteContext *g)
{
    return *g->buffer++;
}

static av_always_inline unsigned int bytestream2_get_byte(GetByteContext *g)
{
    if (g->buffer_end - g->buffer < 1) {
        g->buffer = g->buffer_end;
        return 0;
    }
    return bytestream2_get_byteu(g);
}

static av_always_inline unsigned int bytestream2_get_le32u(GetByteContext *g)
{
    uint32_t v;
    memcpy(&v, g->buffer, 4);
    g->buffer += 4;
    return v;
}

static av_always_inline unsigned int bytestream2_get_le32(GetByteContext *g)
{
    if (g->buffer_end - g->buffer < 4) {
        g->buffer = g->buffer_end;
        return 0;
    }
    return bytestream2_get_le32u(g);
}

static av_always_inline unsigned int bytestream2_peek_byte(const GetByteContext *g)
{
    if (g->buffer_end - g->buffer < 1)
        return 0;
    return *g->buffer;
}

#endif
