/* Stub of libavcodec/packet.h for the frame_thread_encoder C oracle. */
#ifndef AVCODEC_PACKET_H
#define AVCODEC_PACKET_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct AVPacket {
    uint8_t *data;
    int size;
    int64_t pts;
} AVPacket;

static inline AVPacket *av_packet_alloc(void)
{
    return (AVPacket *)calloc(1, sizeof(AVPacket));
}

static inline void av_packet_free(AVPacket **pkt)
{
    if (pkt) {
        free((*pkt)->data);
        free(*pkt);
        *pkt = NULL;
    }
}

/* Shallow move: *dst = *src; memset(src, 0). */
static inline void av_packet_move_ref(AVPacket *dst, AVPacket *src)
{
    *dst = *src;
    memset(src, 0, sizeof(*src));
}

#endif /* AVCODEC_PACKET_H */
