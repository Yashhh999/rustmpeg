/* Minimal stub of libavutil/avutil.h for the framecrcenc.c / framehash.c
 * oracle harness.  Only the types/functions the two C files (and the
 * harness) touch are declared. */
#ifndef AVUTIL_H_STUB
#define AVUTIL_H_STUB

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* libavutil/macros.h */
#define av_unused __attribute__((unused))
#define AV_TOSTRING(s) #s
#define AV_STRINGIFY(s) AV_TOSTRING(s)
#define NULL_IF_CONFIG_SMALL(x) (x)

/* enum AVMediaType (libavutil/avutil.h, release/9.1). */
enum AVMediaType {
    AVMEDIA_TYPE_UNKNOWN = -1,
    AVMEDIA_TYPE_VIDEO,
    AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_DATA,
    AVMEDIA_TYPE_SUBTITLE,
    AVMEDIA_TYPE_ATTACHMENT,
    AVMEDIA_TYPE_NB,
};

const char *av_get_media_type_string(enum AVMediaType media_type);

#endif
