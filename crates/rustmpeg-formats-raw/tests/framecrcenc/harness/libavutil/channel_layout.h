/* Minimal stub of libavutil/channel_layout.h. */
#ifndef CHANNEL_LAYOUT_H_STUB
#define CHANNEL_LAYOUT_H_STUB

#include <stddef.h>
#include <stdint.h>

#define AV_CHANNEL_ORDER_UNSPEC  0
#define AV_CHANNEL_ORDER_NATIVE  1
#define AV_CHANNEL_ORDER_CUSTOM  2
#define AV_CHANNEL_ORDER_AMBISONIC 3

typedef struct AVChannelCustom {
    int id;
    char name[256];
} AVChannelCustom;

typedef struct AVChannelLayout {
    int order;
    int nb_channels;
    union {
        uint64_t mask;
        AVChannelCustom *map;
    } u;
} AVChannelLayout;

int av_channel_layout_describe(const AVChannelLayout *channel_layout,
                               char *buf, size_t buf_size);

#endif
