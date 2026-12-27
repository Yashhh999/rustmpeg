/* Oracle harness for libavcodec/pel_template.c (FFmpeg release/9.1).
 *
 * #includes the VERBATIM upstream sources from the pinned 9.1 tree:
 *   libavcodec/pel_template.c, bit_depth_template.c, pixels.h, rnd_avg.h,
 *   libavutil/intreadwrite.h (+ attributes.h / bswap.h / config.h /
 *   avconfig.h).  Only a main() is added.  Built with gcc -O2 -fwrapv.
 *
 * For every (bit_depth, op, width, stride, h, pattern) case it prints one
 * line:
 *   bd op w stride h pat <pixels_hex> <block_hex> <out_hex>
 * where pixels_hex / block_hex / out_hex are the FULL buffers (same length,
 * including a 16-byte canary tail).  block_hex is the initial destination
 * (the read-modify-write operand for avg), out_hex is after the call.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "libavutil/intreadwrite.h"
#include "libavcodec/pixels.h"
#include "libavcodec/rnd_avg.h"
#include "libavcodec/bit_depth_template.c"

#define BIT_DEPTH 8
#include "libavcodec/pel_template.c"
#undef BIT_DEPTH

#define BIT_DEPTH 16
#include "libavcodec/pel_template.c"
#undef BIT_DEPTH

typedef void (*pel_fn)(uint8_t *, const uint8_t *, ptrdiff_t, int);

/* [bd][op][w] : bd 0=8bit 1=16bit ; op 0=put 1=avg ; w 0..3 = 2,4,8,16 */
static pel_fn fns[2][2][4] = {
    {
        { put_pixels2_8_c,  put_pixels4_8_c,  put_pixels8_8_c,  put_pixels16_8_c  },
        { avg_pixels2_8_c,  avg_pixels4_8_c,  avg_pixels8_8_c,  avg_pixels16_8_c  },
    },
    {
        { put_pixels2_16_c, put_pixels4_16_c, put_pixels8_16_c, put_pixels16_16_c },
        { avg_pixels2_16_c, avg_pixels4_16_c, avg_pixels8_16_c, avg_pixels16_16_c },
    },
};

/* bytes written per row */
static const int bytew[2][4] = {
    { 2, 4, 8, 16 },
    { 4, 8, 16, 32 },
};
static const int pixw[4] = { 2, 4, 8, 16 };

#define PAD 16

static uint32_t lcg_state;
static uint32_t lcg(void) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state >> 24;
}

static void fill_pattern(uint8_t *buf, size_t n, int pat, uint32_t seed) {
    size_t i;
    lcg_state = seed;
    for (i = 0; i < n; i++) {
        switch (pat) {
        case 0: buf[i] = 0x00; break;
        case 1: buf[i] = 0xFF; break;
        case 2: buf[i] = (uint8_t)(i & 0xff); break;
        default: buf[i] = (uint8_t)lcg(); break;
        }
    }
}

static void hex(char *dst, const uint8_t *src, size_t n) {
    static const char *h = "0123456789abcdef";
    size_t i;
    for (i = 0; i < n; i++) {
        dst[2 * i]     = h[src[i] >> 4];
        dst[2 * i + 1] = h[src[i] & 0xf];
    }
    dst[2 * n] = 0;
}

int main(void) {
    /* case battery: (stride_extra, h) pairs */
    static const int stride_extra[3] = { 0, 1, 3 };
    static const int hs[4] = { 1, 2, 4, 8 };
    int bd, op, w, se, hi, pat;
    long ncases = 0;

    printf("# pel_template oracle transcript release/9.1 gcc -O2 -fwrapv\n");
    for (bd = 0; bd < 2; bd++) {
        for (op = 0; op < 2; op++) {
            for (w = 0; w < 4; w++) {
                for (se = 0; se < 3; se++) {
                    for (hi = 0; hi < 4; hi++) {
                        for (pat = 0; pat < 4; pat++) {
                            int h = hs[hi];
                            int bw = bytew[bd][w];
                            int stride = bw + stride_extra[se];
                            size_t buflen = (size_t)(h - 1) * (size_t)stride + (size_t)bw + PAD;
                            uint8_t *pixels = (uint8_t *)malloc(buflen);
                            uint8_t *block  = (uint8_t *)malloc(buflen);
                            uint8_t *out    = (uint8_t *)malloc(buflen);
                            char *px = (char *)malloc(2 * buflen + 1);
                            char *bx = (char *)malloc(2 * buflen + 1);
                            char *ox = (char *)malloc(2 * buflen + 1);
                            uint32_t seed = (uint32_t)(1000 * bd + 100 * op + 10 * w + se * 4 + hi * 4 + pat + 1);

                            fill_pattern(pixels, buflen, pat, seed);
                            fill_pattern(block,  buflen, (pat + 1) & 3, seed ^ 0x5a5a5a5au);
                            memcpy(out, block, buflen);

                            fns[bd][op][w](out, pixels, (ptrdiff_t)stride, h);

                            hex(px, pixels, buflen);
                            hex(bx, block, buflen);
                            hex(ox, out, buflen);
                            printf("%d %d %d %d %d %d %s %s %s\n",
                                   bd, op, pixw[w], stride, h, pat, px, bx, ox);
                            ncases++;

                            free(pixels); free(block); free(out);
                            free(px); free(bx); free(ox);
                        }
                    }
                }
            }
        }
    }
    fprintf(stderr, "cases=%ld\n", ncases);
    return 0;
}
