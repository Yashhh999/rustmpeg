/* Minimal stub of libavcodec/codec_par.h: the AVCodecParameters fields the
 * framecrc/framehash writers read. */
#ifndef CODEC_PAR_H_STUB
#define CODEC_PAR_H_STUB

#include <stdint.h>

#include "libavutil/avutil.h"
#include "libavutil/channel_layout.h"
#include "libavutil/rational.h"
#include "libavcodec/codec_id.h"

typedef struct AVCodecParameters {
    enum AVMediaType codec_type;
    enum AVCodecID   codec_id;
    uint32_t         codec_tag;
    uint8_t         *extradata;
    int              extradata_size;
    void            *coded_side_data;
    int              nb_coded_side_data;
    int              format;
    int64_t          bit_rate;
    int              bits_per_coded_sample;
    int              bits_per_raw_sample;
    int              profile;
    int              level;
    int              width;
    int              height;
    AVRational       sample_aspect_ratio;
    AVRational       framerate;
    int              field_order;
    int              color_range;
    int              color_primaries;
    int              color_trc;
    int              color_space;
    int              chroma_location;
    int              video_delay;
    AVChannelLayout  ch_layout;
    int              sample_rate;
    int              block_align;
    int              frame_size;
    int              initial_padding;
    int              trailing_padding;
    int              seek_preroll;
    int              dmix_mode;
    int              ltrt_cmixlev;
    int              ltrt_surmixlev;
    int              loro_cmixlev;
    int              loro_surmixlev;
} AVCodecParameters;

#endif
