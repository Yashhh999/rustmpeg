/* Offline search for DP-successful packets across geometries. */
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

static int try_dp(const uint8_t *pkt, int len) {
    reinit_tables3(&s);
    s.rc.code = 0; s.rc.code1 = 0; s.rc.range = 0;
    bytestream2_init(&s.gb, pkt, len);
    memset(cur_buf, 0xA5, (size_t)LS*H*4);
    return decompress_p3(&avctx, (uint32_t*)cur_buf, LS, (uint32_t*)last_buf, LS);
}

int main(void) {
    /* geometries: w h bpc ntry */
    int geoms[][4] = {
        {512,512,24,400000},
        {256,256,24,1500000},
        {512,512,32,200000},
        {512,512,16,200000},
        {1024,1024,24,200000},
    };
    for (int g = 0; g < (int)(sizeof(geoms)/sizeof(geoms[0])); g++) {
        int w = geoms[g][0], h = geoms[g][1], bpc = geoms[g][2], ntry = geoms[g][3];
        setup(w, h, bpc, w);
        int ok = 0;
        rng_seed(12345 + g);
        for (int it = 0; it < ntry && ok < 4; it++) {
            uint8_t pkt[1024];
            int len = 16 + (rng_next() % 496);
            for (int i = 0; i < len; i++) pkt[i] = (uint8_t)rng_next();
            pkt[0] = 1;
            int ret = try_dp(pkt, len);
            if (ret == 0) {
                ok++;
                printf("PKG|%d|%d|%d|%d|", w, h, bpc, len);
                for (int i = 0; i < len; i++) printf("%02x", pkt[i]);
                printf("\n");
            }
        }
        fprintf(stderr, "geom %dx%d bpc%d: %d successes\n", w, h, bpc, ok);
    }
    return 0;
}
