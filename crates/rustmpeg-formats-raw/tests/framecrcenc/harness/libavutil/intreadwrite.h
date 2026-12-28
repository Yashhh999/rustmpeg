/* Minimal stub of libavutil/intreadwrite.h: only the unaligned
 * AV_RNxx/AV_WNxx accessors and the byte swaps used by the (unused on
 * little-endian) bswap() helper of framecrcenc.c. */
#ifndef INTREADWRITE_H_STUB
#define INTREADWRITE_H_STUB

#include <stdint.h>
#include <string.h>

static inline uint16_t av_rn16_stub(const void *p)
{
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static inline void av_wn16_stub(void *p, uint16_t v)
{
    memcpy(p, &v, sizeof(v));
}
static inline uint32_t av_rn32_stub(const void *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static inline void av_wn32_stub(void *p, uint32_t v)
{
    memcpy(p, &v, sizeof(v));
}
static inline uint64_t av_rn64_stub(const void *p)
{
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static inline void av_wn64_stub(void *p, uint64_t v)
{
    memcpy(p, &v, sizeof(v));
}

#define AV_RN16(p) av_rn16_stub(p)
#define AV_WN16(p, v) av_wn16_stub(p, v)
#define AV_RN32(p) av_rn32_stub(p)
#define AV_WN32(p, v) av_wn32_stub(p, v)
#define AV_RN64(p) av_rn64_stub(p)
#define AV_WN64(p, v) av_wn64_stub(p, v)

static inline uint16_t av_bswap16(uint16_t x) { return __builtin_bswap16(x); }
static inline uint32_t av_bswap32(uint32_t x) { return __builtin_bswap32(x); }
static inline uint64_t av_bswap64(uint64_t x) { return __builtin_bswap64(x); }

#endif
