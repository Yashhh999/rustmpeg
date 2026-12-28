/* Minimal stub of libavformat/version.h: the release/9.1 version constants
 * and LIBAVFORMAT_IDENT used by framehash.c's "#software:" line.
 * AV_VERSION_DOT pastes the components into one pp-number exactly like the
 * real libavutil/version.h. */
#ifndef VERSION_H_STUB
#define VERSION_H_STUB

#include "libavutil/avutil.h"

#define LIBAVFORMAT_VERSION_MAJOR 63
#define LIBAVFORMAT_VERSION_MINOR 16
#define LIBAVFORMAT_VERSION_MICRO 100

#define AV_VERSION_INT(a, b, c) ((a) << 16 | (b) << 8 | (c))
#define AV_VERSION_DOT(a, b, c) a ##.## b ##.## c
#define AV_VERSION(a, b, c) AV_VERSION_DOT(a, b, c)

#define LIBAVFORMAT_VERSION_INT \
    AV_VERSION_INT(LIBAVFORMAT_VERSION_MAJOR, LIBAVFORMAT_VERSION_MINOR, LIBAVFORMAT_VERSION_MICRO)
#define LIBAVFORMAT_VERSION \
    AV_VERSION(LIBAVFORMAT_VERSION_MAJOR, LIBAVFORMAT_VERSION_MINOR, LIBAVFORMAT_VERSION_MICRO)
#define LIBAVFORMAT_BUILD LIBAVFORMAT_VERSION_INT

#define LIBAVFORMAT_IDENT "Lavf" AV_STRINGIFY(LIBAVFORMAT_VERSION)

#endif
