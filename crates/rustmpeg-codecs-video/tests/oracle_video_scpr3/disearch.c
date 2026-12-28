/* Offline search for DI-successful packets across geometries. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "scpr.h"
#include "scpr3.c"

static SCPRContext s;
static AVCodecContext avctx;
static AVFrame last_frame, cur_frame;
static uint8_t *last_buf, *cur_buf;
static int W, H, BPC, LS;

static uint64_t rng_state;
static void rng_seed(uint64_t seed) { rng_state = seed; }
static uint32_t rng_next(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 32);
}

static void setup(int w, int h, int bpc, int ls) {
    W = w; H = h; BPC = bpc; LS = ls;
    memset(&s, 0, sizeof(s));
    memset(&avctx, 0, sizeof(avctx));
    avctx.width = w; avctx.height = h; avctx.bits_per_coded_sample = bpc;
    avctx.priv_data = &s;
    s.nbx = (w + 15) / 16; s.nby = (h + 15) / 16; s.nbcount = s.nbx * s.nby;
    s.blocks = calloc(s.nbcount, sizeof(uint32_t));
    size_t cap = (size_t)ls * h * 4;
    last_buf = realloc(last_buf, cap); cur_buf = realloc(cur_buf, cap);
    memset(last_buf, 0xA5, cap); memset(cur_buf, 0xA5, cap);
    last_frame.data[0] = last_buf; last_frame.linesize[0] = ls * 4;
    last_frame.width = w; last_frame.height = h;
    cur_frame.data[0] = cur_buf; cur_frame.linesize[0] = ls * 4;
    cur_frame.width = w; cur_frame.height = h;
    s.current_frame = &cur_frame; s.last_frame = &last_frame;
}

static int try_di(const uint8_t *pkt, int len) {
    bytestream2_init(&s.gb, pkt, len);
    memset(cur_buf, 0xA5, (size_t)LS*H*4);
    return decompress_i3(&avctx, (uint32_t*)cur_buf, LS);
}

int main(void) {
    int geoms[][4] = {
        /* w h bpc ls */
        {1,1,24,1},{2,2,24,2},{4,4,24,4},{8,8,24,8},{16,16,24,16},
        {17,13,24,17},{32,32,24,32},{64,48,24,64},{16,16,32,16},
        {16,16,16,16},{100,70,24,100},{24,24,24,24},{16,16,24,24},
    };
    for (int g = 0; g < (int)(sizeof(geoms)/sizeof(geoms[0])); g++) {
        int w = geoms[g][0], h = geoms[g][1], bpc = geoms[g][2], ls = geoms[g][3];
        setup(w, h, bpc, ls);
        int ok = 0;
        rng_seed(0xD100 + (uint64_t)g);
        for (int it = 0; it < 200000 && ok < 3; it++) {
            uint8_t pkt[520];
            int len = 8 + (int)(rng_next() % 500);
            for (int i = 0; i < len; i++) pkt[i] = (uint8_t)rng_next();
            int ret = try_di(pkt, len);
            if (ret == 0) {
                ok++;
                printf("DI|%d|%d|%d|%d|%d|", w, h, bpc, ls, len);
                for (int i = 0; i < len; i++) printf("%02x", pkt[i]);
                printf("\n");
            }
        }
        fprintf(stderr, "geom %dx%d bpc%d ls%d: %d successes\n", w, h, bpc, ls, ok);
    }
    return 0;
}
