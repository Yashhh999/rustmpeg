/*
 * rv30dsp_real.c -- cross-validation harness: the VERBATIM release/9.1
 * libavcodec/rv30dsp.c (from the real FFmpeg 9.1 source tree) compiled
 * against the REAL 9.1 headers and linked against the REAL static
 * libavcodec.a / libavutil.a built with --disable-asm (so the C reference
 * paths are exactly what the shipped ffmpeg 9.1 binary uses).
 *
 * ff_crop_tab, ff_rv34dsp_init, ff_h264chroma_init and ff_h264qpel_init
 * come from the real libraries; only the static kernels are reached by
 * #including rv30dsp.c (its sole global, ff_rv30dsp_init, is provided by
 * this object, so the archive's rv30dsp.o is never pulled).
 *
 * Build (FFMPEG9 = the 9.1 source tree, FFMPEG9_INST its install prefix):
 *   gcc -O2 -fwrapv -I "$FFMPEG9" -I "$FFMPEG9/libavcodec" \
 *       -I "$FFMPEG9/libavutil" -o rv30dsp_real.exe rv30dsp_real.c \
 *       "$FFMPEG9_INST/lib/libavcodec.a" "$FFMPEG9_INST/lib/libavutil.a" \
 *       -lm -lpthread
 * Run: same arguments/output format as rv30dsp_oracle.exe; the two
 * transcripts must be byte-identical (they were when the fixtures were
 * generated).
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stddef.h>

#include "h264chroma.h"
#include "h264qpel.h"
#include "mathops.h"
#include "qpeldsp.h"
#include "rv34dsp.h"

#define SRC_SIZE 4096
#define DST_SIZE 4096
#define RAW_SIZE 1024

/* Verbatim C source under test (real tree, identical to the fetched one). */
#include "rv30dsp.c"

/* ------------------------------------------------------------------ */
/* deterministic replay infrastructure                                 */
/* ------------------------------------------------------------------ */

static uint32_t lcg_state;

static void lcg_seed(uint32_t seed) { lcg_state = seed; }

static void lcg_fill(uint8_t *buf, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        lcg_state = lcg_state * 1664525u + 1013904223u;
        buf[i] = (uint8_t)(lcg_state >> 24);
    }
}

static uint64_t fnv1a64(const uint8_t *buf, size_t n)
{
    uint64_t h = 0xcbf29ce484222325ull;
    size_t i;
    for (i = 0; i < n; i++) {
        h ^= buf[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static void fill_case(uint8_t *src, uint8_t *dst, size_t src_size,
                      size_t dst_size, uint32_t seed)
{
    lcg_seed(seed);
    lcg_fill(src, src_size);
    lcg_fill(dst, dst_size);
}

/* ------------------------------------------------------------------ */
/* kernel dispatch (mirrors the Rust side argument order)              */
/* ------------------------------------------------------------------ */

/* dir: 0=h 1=v 2=hv 3=hhv 4=hvv 5=hhvv */
static void call_lp(int avg, int size, int dir, int c1, int c2,
                    uint8_t *dst, int stride, const uint8_t *src, int src_off)
{
    const uint8_t *s = src + src_off;
    ptrdiff_t st = stride;
    if (size == 8) {
        switch (dir) {
        case 0:
            if (avg) avg_rv30_tpel8_h_lowpass(dst, s, st, st, c1, c2);
            else     put_rv30_tpel8_h_lowpass(dst, s, st, st, c1, c2);
            break;
        case 1:
            if (avg) avg_rv30_tpel8_v_lowpass(dst, s, st, st, c1, c2);
            else     put_rv30_tpel8_v_lowpass(dst, s, st, st, c1, c2);
            break;
        case 2:
            if (avg) avg_rv30_tpel8_hv_lowpass(dst, s, st, st);
            else     put_rv30_tpel8_hv_lowpass(dst, s, st, st);
            break;
        case 3:
            if (avg) avg_rv30_tpel8_hhv_lowpass(dst, s, st, st);
            else     put_rv30_tpel8_hhv_lowpass(dst, s, st, st);
            break;
        case 4:
            if (avg) avg_rv30_tpel8_hvv_lowpass(dst, s, st, st);
            else     put_rv30_tpel8_hvv_lowpass(dst, s, st, st);
            break;
        default:
            if (avg) avg_rv30_tpel8_hhvv_lowpass(dst, s, st, st);
            else     put_rv30_tpel8_hhvv_lowpass(dst, s, st, st);
            break;
        }
    } else {
        switch (dir) {
        case 0:
            if (avg) avg_rv30_tpel16_h_lowpass(dst, s, st, st, c1, c2);
            else     put_rv30_tpel16_h_lowpass(dst, s, st, st, c1, c2);
            break;
        case 1:
            if (avg) avg_rv30_tpel16_v_lowpass(dst, s, st, st, c1, c2);
            else     put_rv30_tpel16_v_lowpass(dst, s, st, st, c1, c2);
            break;
        case 2:
            if (avg) avg_rv30_tpel16_hv_lowpass(dst, s, st, st);
            else     put_rv30_tpel16_hv_lowpass(dst, s, st, st);
            break;
        case 3:
            if (avg) avg_rv30_tpel16_hhv_lowpass(dst, s, st, st);
            else     put_rv30_tpel16_hhv_lowpass(dst, s, st, st);
            break;
        case 4:
            if (avg) avg_rv30_tpel16_hvv_lowpass(dst, s, st, st);
            else     put_rv30_tpel16_hvv_lowpass(dst, s, st, st);
            break;
        default:
            if (avg) avg_rv30_tpel16_hhvv_lowpass(dst, s, st, st);
            else     put_rv30_tpel16_hhvv_lowpass(dst, s, st, st);
            break;
        }
    }
}

/* mode: 0x10 mc10, 0x20 mc20, 0x01 mc01, 0x02 mc02,
 *       0x11 mc11, 0x12 mc12, 0x21 mc21, 0x22 mc22 */
static void call_mc(int avg, int size, int mode,
                    uint8_t *dst, int stride, const uint8_t *src, int src_off)
{
    const uint8_t *s = src + src_off;
    ptrdiff_t st = stride;
    if (size == 8) {
        switch (mode) {
        case 0x10:
            if (avg) avg_rv30_tpel8_mc10_c(dst, s, st); else put_rv30_tpel8_mc10_c(dst, s, st); break;
        case 0x20:
            if (avg) avg_rv30_tpel8_mc20_c(dst, s, st); else put_rv30_tpel8_mc20_c(dst, s, st); break;
        case 0x01:
            if (avg) avg_rv30_tpel8_mc01_c(dst, s, st); else put_rv30_tpel8_mc01_c(dst, s, st); break;
        case 0x02:
            if (avg) avg_rv30_tpel8_mc02_c(dst, s, st); else put_rv30_tpel8_mc02_c(dst, s, st); break;
        case 0x11:
            if (avg) avg_rv30_tpel8_mc11_c(dst, s, st); else put_rv30_tpel8_mc11_c(dst, s, st); break;
        case 0x12:
            if (avg) avg_rv30_tpel8_mc12_c(dst, s, st); else put_rv30_tpel8_mc12_c(dst, s, st); break;
        case 0x21:
            if (avg) avg_rv30_tpel8_mc21_c(dst, s, st); else put_rv30_tpel8_mc21_c(dst, s, st); break;
        default:
            if (avg) avg_rv30_tpel8_mc22_c(dst, s, st); else put_rv30_tpel8_mc22_c(dst, s, st); break;
        }
    } else {
        switch (mode) {
        case 0x10:
            if (avg) avg_rv30_tpel16_mc10_c(dst, s, st); else put_rv30_tpel16_mc10_c(dst, s, st); break;
        case 0x20:
            if (avg) avg_rv30_tpel16_mc20_c(dst, s, st); else put_rv30_tpel16_mc20_c(dst, s, st); break;
        case 0x01:
            if (avg) avg_rv30_tpel16_mc01_c(dst, s, st); else put_rv30_tpel16_mc01_c(dst, s, st); break;
        case 0x02:
            if (avg) avg_rv30_tpel16_mc02_c(dst, s, st); else put_rv30_tpel16_mc02_c(dst, s, st); break;
        case 0x11:
            if (avg) avg_rv30_tpel16_mc11_c(dst, s, st); else put_rv30_tpel16_mc11_c(dst, s, st); break;
        case 0x12:
            if (avg) avg_rv30_tpel16_mc12_c(dst, s, st); else put_rv30_tpel16_mc12_c(dst, s, st); break;
        case 0x21:
            if (avg) avg_rv30_tpel16_mc21_c(dst, s, st); else put_rv30_tpel16_mc21_c(dst, s, st); break;
        default:
            if (avg) avg_rv30_tpel16_mc22_c(dst, s, st); else put_rv30_tpel16_mc22_c(dst, s, st); break;
        }
    }
}

/* ------------------------------------------------------------------ */
/* case batteries                                                      */
/* ------------------------------------------------------------------ */

static void run_lp(void)
{
    static const int c1s[4] = { 12, 6, 20, 32 };
    static const int c2s[4] = { 6, 12, 20, 32 };
    int seq = 0, op, size, dir, cs, si;
    for (op = 0; op < 2; op++)
        for (size = 8; size <= 16; size += 8)
            for (dir = 0; dir < 6; dir++)
                for (cs = 0; cs < (dir < 2 ? 4 : 1); cs++)
                    for (si = 0; si < 2; si++) {
                        int stride = (size == 8) ? (si ? 17 : 8) : (si ? 33 : 16);
                        int src_off = 2 * stride + 2;
                        uint32_t seed = 1000u + (uint32_t)seq;
                        static uint8_t src[SRC_SIZE], dst[DST_SIZE];
                        fill_case(src, dst, SRC_SIZE, DST_SIZE, seed);
                        call_lp(op, size, dir, c1s[cs], c2s[cs], dst, stride, src, src_off);
                        printf("lp %d op=%d size=%d dir=%d c1=%d c2=%d stride=%d src_off=%d seed=%u fnv=%016llx\n",
                               seq, op, size, dir, c1s[cs], c2s[cs], stride, src_off, seed,
                               (unsigned long long)fnv1a64(dst, DST_SIZE));
                        seq++;
                    }
}

static void run_mc(void)
{
    static const int modes[8] = { 0x10, 0x20, 0x01, 0x02, 0x11, 0x12, 0x21, 0x22 };
    int seq = 0, op, size, mi, si;
    for (op = 0; op < 2; op++)
        for (size = 8; size <= 16; size += 8)
            for (mi = 0; mi < 8; mi++)
                for (si = 0; si < 2; si++) {
                    int stride = (size == 8) ? (si ? 17 : 8) : (si ? 33 : 16);
                    int src_off = 2 * stride + 2;
                    /* mcXY label as a decimal: 0x10 -> 10, 0x20 -> 20,
                     * 0x01 -> 1, 0x11 -> 11, ... */
                    int label = (modes[mi] >> 4) * 10 + (modes[mi] & 15);
                    uint32_t seed = 2000u + (uint32_t)seq;
                    static uint8_t src[SRC_SIZE], dst[DST_SIZE];
                    fill_case(src, dst, SRC_SIZE, DST_SIZE, seed);
                    call_mc(op, size, modes[mi], dst, stride, src, src_off);
                    printf("mc %d op=%d size=%d mode=%d stride=%d src_off=%d seed=%u fnv=%016llx\n",
                           seq, op, size, label, stride, src_off, seed,
                           (unsigned long long)fnv1a64(dst, DST_SIZE));
                    seq++;
                }
}

static void run_ch(void)
{
    static const int xs[8] = { 0, 1, 0, 3, 7, 2, 6, 4 };
    static const int ys[8] = { 0, 0, 1, 5, 7, 6, 2, 4 };
    static const int hs[2] = { 8, 16 };
    int seq = 0, op, tab, hi, xi, si;
    RV34DSPContext c;
    memset(&c, 0, sizeof(c));
    ff_rv30dsp_init(&c);
    for (op = 0; op < 2; op++)
        for (tab = 0; tab < 2; tab++)
            for (hi = 0; hi < 2; hi++)
                for (xi = 0; xi < 8; xi++)
                    for (si = 0; si < 2; si++) {
                        int stride = (tab == 0) ? (si ? 17 : 16) : (si ? 9 : 8);
                        int src_off = stride + 2;
                        uint32_t seed = 3000u + (uint32_t)seq;
                        static uint8_t src[SRC_SIZE], dst[DST_SIZE];
                        fill_case(src, dst, SRC_SIZE, DST_SIZE, seed);
                        if (op)
                            c.avg_chroma_pixels_tab[tab](dst, src + src_off, stride, hs[hi], xs[xi], ys[xi]);
                        else
                            c.put_chroma_pixels_tab[tab](dst, src + src_off, stride, hs[hi], xs[xi], ys[xi]);
                        printf("ch %d op=%d tab=%d h=%d x=%d y=%d stride=%d src_off=%d seed=%u fnv=%016llx\n",
                               seq, op, tab, hs[hi], xs[xi], ys[xi], stride, src_off, seed,
                               (unsigned long long)fnv1a64(dst, DST_SIZE));
                        seq++;
                    }
}

static void run_ctx(void)
{
    static const int modes[9] = { 0, 1, 2, 4, 5, 6, 8, 9, 10 };
    int seq = 0, op, size, mi;
    RV34DSPContext c;
    memset(&c, 0, sizeof(c));
    ff_rv30dsp_init(&c);
    for (op = 0; op < 2; op++)
        for (size = 0; size < 2; size++)
            for (mi = 0; mi < 9; mi++) {
                int stride = size ? 8 : 16;
                int src_off = 2 * stride + 2;
                uint32_t seed = 4000u + (uint32_t)seq;
                static uint8_t src[SRC_SIZE], dst[DST_SIZE];
                fill_case(src, dst, SRC_SIZE, DST_SIZE, seed);
                if (op)
                    c.avg_pixels_tab[size][modes[mi]](dst, src + src_off, stride);
                else
                    c.put_pixels_tab[size][modes[mi]](dst, src + src_off, stride);
                printf("ctx %d op=%d size=%d mode=%d stride=%d src_off=%d seed=%u fnv=%016llx\n",
                       seq, op, size, modes[mi], stride, src_off, seed,
                       (unsigned long long)fnv1a64(dst, DST_SIZE));
                seq++;
            }
}

/* ------------------------------------------------------------------ */
/* raw fixtures (full src + dst hex)                                   */
/* ------------------------------------------------------------------ */

static void dump_hex(const uint8_t *buf, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++)
        printf("%02x", buf[i]);
}

static void run_raw(void)
{
    int seq = 0;
    RV34DSPContext c;
    memset(&c, 0, sizeof(c));
    ff_rv30dsp_init(&c);

    /* kind 0: lp put 8 h (12,6) stride 8 */
    {
        static uint8_t src[RAW_SIZE], dst[RAW_SIZE];
        uint32_t seed = 5000u;
        fill_case(src, dst, RAW_SIZE, RAW_SIZE, seed);
        call_lp(0, 8, 0, 12, 6, dst, 8, src, 10);
        printf("raw %d lp op=0 size=8 dir=0 c1=12 c2=6 stride=8 src_off=10 seed=%u src=", seq, seed);
        dump_hex(src, RAW_SIZE); printf(" dst="); dump_hex(dst, RAW_SIZE); printf("\n");
        seq++;
    }
    /* kind 1: lp avg 16 v (6,12) stride 16 */
    {
        static uint8_t src[RAW_SIZE], dst[RAW_SIZE];
        uint32_t seed = 5001u;
        fill_case(src, dst, RAW_SIZE, RAW_SIZE, seed);
        call_lp(1, 16, 1, 6, 12, dst, 16, src, 34);
        printf("raw %d lp op=1 size=16 dir=1 c1=6 c2=12 stride=16 src_off=34 seed=%u src=", seq, seed);
        dump_hex(src, RAW_SIZE); printf(" dst="); dump_hex(dst, RAW_SIZE); printf("\n");
        seq++;
    }
    /* kind 2: mc put 8 mc11 stride 8 */
    {
        static uint8_t src[RAW_SIZE], dst[RAW_SIZE];
        uint32_t seed = 5002u;
        fill_case(src, dst, RAW_SIZE, RAW_SIZE, seed);
        call_mc(0, 8, 0x11, dst, 8, src, 18);
        printf("raw %d mc op=0 size=8 mode=11 stride=8 src_off=18 seed=%u src=", seq, seed);
        dump_hex(src, RAW_SIZE); printf(" dst="); dump_hex(dst, RAW_SIZE); printf("\n");
        seq++;
    }
    /* kind 3: mc avg 16 mc22 stride 16 */
    {
        static uint8_t src[RAW_SIZE], dst[RAW_SIZE];
        uint32_t seed = 5003u;
        fill_case(src, dst, RAW_SIZE, RAW_SIZE, seed);
        call_mc(1, 16, 0x22, dst, 16, src, 0);
        printf("raw %d mc op=1 size=16 mode=22 stride=16 src_off=0 seed=%u src=", seq, seed);
        dump_hex(src, RAW_SIZE); printf(" dst="); dump_hex(dst, RAW_SIZE); printf("\n");
        seq++;
    }
    /* kind 4: mc put 16 mc01 stride 17 */
    {
        static uint8_t src[RAW_SIZE], dst[RAW_SIZE];
        uint32_t seed = 5004u;
        fill_case(src, dst, RAW_SIZE, RAW_SIZE, seed);
        call_mc(0, 16, 0x01, dst, 17, src, 36);
        printf("raw %d mc op=0 size=16 mode=1 stride=17 src_off=36 seed=%u src=", seq, seed);
        dump_hex(src, RAW_SIZE); printf(" dst="); dump_hex(dst, RAW_SIZE); printf("\n");
        seq++;
    }
    /* kind 5: mc avg 8 mc20 stride 9 */
    {
        static uint8_t src[RAW_SIZE], dst[RAW_SIZE];
        uint32_t seed = 5005u;
        fill_case(src, dst, RAW_SIZE, RAW_SIZE, seed);
        call_mc(1, 8, 0x20, dst, 9, src, 20);
        printf("raw %d mc op=1 size=8 mode=20 stride=9 src_off=20 seed=%u src=", seq, seed);
        dump_hex(src, RAW_SIZE); printf(" dst="); dump_hex(dst, RAW_SIZE); printf("\n");
        seq++;
    }
    /* kind 6: ch put tab0 h=8 x=3 y=5 stride 16 */
    {
        static uint8_t src[RAW_SIZE], dst[RAW_SIZE];
        uint32_t seed = 5006u;
        fill_case(src, dst, RAW_SIZE, RAW_SIZE, seed);
        c.put_chroma_pixels_tab[0](dst, src + 18, 16, 8, 3, 5);
        printf("raw %d ch op=0 tab=0 h=8 x=3 y=5 stride=16 src_off=18 seed=%u src=", seq, seed);
        dump_hex(src, RAW_SIZE); printf(" dst="); dump_hex(dst, RAW_SIZE); printf("\n");
        seq++;
    }
    /* kind 7: ch avg tab1 h=4 x=7 y=7 stride 8 */
    {
        static uint8_t src[RAW_SIZE], dst[RAW_SIZE];
        uint32_t seed = 5007u;
        fill_case(src, dst, RAW_SIZE, RAW_SIZE, seed);
        c.avg_chroma_pixels_tab[1](dst, src + 10, 8, 4, 7, 7);
        printf("raw %d ch op=1 tab=1 h=4 x=7 y=7 stride=8 src_off=10 seed=%u src=", seq, seed);
        dump_hex(src, RAW_SIZE); printf(" dst="); dump_hex(dst, RAW_SIZE); printf("\n");
        seq++;
    }
    /* kind 8: ctx put size0 mode0 (h264 qpel mc00 copy) stride 16 */
    {
        static uint8_t src[RAW_SIZE], dst[RAW_SIZE];
        uint32_t seed = 5008u;
        fill_case(src, dst, RAW_SIZE, RAW_SIZE, seed);
        c.put_pixels_tab[0][0](dst, src + 34, 16);
        printf("raw %d ctx op=0 size=0 mode=0 stride=16 src_off=34 seed=%u src=", seq, seed);
        dump_hex(src, RAW_SIZE); printf(" dst="); dump_hex(dst, RAW_SIZE); printf("\n");
        seq++;
    }
    /* kind 9: ctx avg size1 mode5 (rv30 tpel8 mc11) stride 8 */
    {
        static uint8_t src[RAW_SIZE], dst[RAW_SIZE];
        uint32_t seed = 5009u;
        fill_case(src, dst, RAW_SIZE, RAW_SIZE, seed);
        c.avg_pixels_tab[1][5](dst, src + 18, 8);
        printf("raw %d ctx op=1 size=1 mode=5 stride=8 src_off=18 seed=%u src=", seq, seed);
        dump_hex(src, RAW_SIZE); printf(" dst="); dump_hex(dst, RAW_SIZE); printf("\n");
        seq++;
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "raw") == 0) {
        run_raw();
        return 0;
    }
    run_lp();
    run_mc();
    run_ch();
    run_ctx();
    return 0;
}
