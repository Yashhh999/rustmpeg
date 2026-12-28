/*
 * Oracle harness for libavfilter/qp_table.c (FFmpeg release/9.1).
 *
 * Compiles the verbatim qp_table.c + qp_table.h (copied from the release/9.1
 * tree at /home/vscode/ffmpeg9, git 08fe207) and drives
 * ff_qp_table_extract() and ff_norm_qscale() over deterministic cases.
 * stdout is the transcript replayed by the Rust oracle test.
 *
 * Build:
 *   gcc -O2 -fwrapv -Wall -Wextra \
 *       -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavfilter \
 *       -o harness harness.c qp_table.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavutil -pthread -lm -latomic -lz
 *
 * The case parameters are all printed, so the Rust side can rebuild the
 * exact same AVFrame (side data layout included) and compare every
 * observable: return code, NULL-ness of *table, the out-params, and the
 * table bytes.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>

#include "libavutil/frame.h"
#include "libavutil/mem.h"
#include "libavutil/video_enc_params.h"
#include "libavutil/error.h"

#include "qp_table.h"

#define SENTINEL 0x7fffffff
#define NO_SD (-1000)

/* ------------------------------------------------------------------ PRNG */

static uint64_t mix64(uint64_t z)
{
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t gen_state = 0x243f6a8885a308d3ULL;
static uint64_t gen64(void)
{
    gen_state += 0x9e3779b97f4a7c15ULL;
    return mix64(gen_state);
}

/* Deterministic per-(case, block, qp) delta, no shared state. */
static int32_t delta_value(int kind, unsigned i, int qp, unsigned case_idx)
{
    switch (kind) {
    case 0:
        return 0;
    case 1:
        return (int)(i * 3u - 7u);
    case 2:
        return INT_MIN;
    case 3:
        return INT_MAX;
    case 4:
        return (int)mix64(((uint64_t)case_idx << 32) ^ (uint64_t)i ^
                          ((uint64_t)(uint32_t)qp << 16) ^ 0x9e3779b97f4a7c15ULL);
    case 5:
        return (int)(0u - (uint32_t)qp); /* -qp, wraps */
    case 6:
        return (int)((uint32_t)INT_MAX - (uint32_t)qp);
    case 7:
        return (int)((uint32_t)INT_MIN - (uint32_t)qp);
    case 8:
        return (int)(i & 0xff) - 128;
    default:
        return (int)(i * 2654435761u);
    }
}

/* ------------------------------------------------------------- frame build */

static AVFrame *make_frame(int width, int height, int type, unsigned nb_blocks,
                           int qp, int delta_kind, unsigned case_idx,
                           int custom, unsigned custom_block_size,
                           unsigned custom_blocks_offset,
                           int extra_sd, int dup_sd)
{
    AVFrame *f = av_frame_alloc();
    if (!f) {
        fprintf(stderr, "av_frame_alloc failed\n");
        exit(2);
    }
    f->width  = width;
    f->height = height;
    f->format = AV_PIX_FMT_YUV420P;

    if (type == NO_SD)
        return f;

    if (custom) {
        size_t size = (size_t)custom_blocks_offset +
                      (size_t)nb_blocks * custom_block_size;
        AVFrameSideData *sd = av_frame_new_side_data(f, AV_FRAME_DATA_VIDEO_ENC_PARAMS, size);
        if (!sd) {
            fprintf(stderr, "av_frame_new_side_data failed\n");
            exit(2);
        }
        memset(sd->data, 0, sd->size);
        AVVideoEncParams *par = (AVVideoEncParams *)sd->data;
        par->nb_blocks     = nb_blocks;
        par->blocks_offset = custom_blocks_offset;
        par->block_size    = custom_block_size;
        par->type          = type;
        par->qp            = qp;
        for (unsigned i = 0; i < nb_blocks; i++) {
            AVVideoBlockParams *b = (AVVideoBlockParams *)((uint8_t *)sd->data +
                custom_blocks_offset + (size_t)i * custom_block_size);
            b->src_x = 0;
            b->src_y = 0;
            b->w     = 16;
            b->h     = 16;
            b->delta_qp = delta_value(delta_kind, i, qp, case_idx);
        }
    } else {
        AVVideoEncParams *par = av_video_enc_params_create_side_data(f, type, nb_blocks);
        if (!par) {
            fprintf(stderr, "av_video_enc_params_create_side_data failed\n");
            exit(2);
        }
        par->qp = qp;
        for (unsigned i = 0; i < nb_blocks; i++) {
            AVVideoBlockParams *b = av_video_enc_params_block(par, i);
            b->src_x = 0;
            b->src_y = 0;
            b->w     = 16;
            b->h     = 16;
            b->delta_qp = delta_value(delta_kind, i, qp, case_idx);
        }
    }

    if (extra_sd) {
        AVFrameSideData *sd = av_frame_new_side_data(f, AV_FRAME_DATA_MOTION_VECTORS, 8);
        if (!sd) {
            fprintf(stderr, "av_frame_new_side_data failed\n");
            exit(2);
        }
        memset(sd->data, 0x5a, sd->size);
    }
    if (dup_sd) {
        /* A second VIDEO_ENC_PARAMS side data: av_frame_get_side_data()
         * must return the first one, so this qp = 7777 must never leak
         * into the result. */
        AVVideoEncParams *par = av_video_enc_params_create_side_data(f, AV_VIDEO_ENC_PARAMS_MPEG2, 0);
        if (!par) {
            fprintf(stderr, "av_video_enc_params_create_side_data failed\n");
            exit(2);
        }
        par->qp = 7777;
    }
    return f;
}

/* ----------------------------------------------------------------- driver */

static unsigned case_idx;

static void run_case(int width, int height, int type, unsigned nb_blocks,
                     int qp, int delta_kind, int custom,
                     unsigned custom_block_size, unsigned custom_blocks_offset,
                     int extra_sd, int dup_sd, int null_mask)
{
    unsigned mb_h = (unsigned)((height + 15) / 16);
    unsigned mb_w = (unsigned)((width + 15) / 16);
    unsigned nb_mb = mb_h * mb_w;

    printf("CASE %u %d %d %d %u %d %d %d %u %u %d %d %d\n",
           case_idx++, width, height, type, nb_blocks, qp, delta_kind,
           custom, custom_block_size, custom_blocks_offset, extra_sd,
           dup_sd, null_mask);

    /* Guard: a successful allocation of >64 KiB would bloat the transcript
     * (and a >2 GiB one is the ENOMEM path, which we do want). */
    if (nb_mb > 65536u && nb_mb <= (unsigned)INT_MAX) {
        printf("SKIP\n");
        return;
    }

    AVFrame *f = make_frame(width, height, type, nb_blocks, qp, delta_kind,
                            case_idx - 1, custom, custom_block_size,
                            custom_blocks_offset, extra_sd, dup_sd);
    int8_t *table = NULL;
    int tw = SENTINEL, th = SENTINEL, qt = SENTINEL;
    int ret = ff_qp_table_extract(f, &table,
                                  (null_mask & 1) ? NULL : &tw,
                                  (null_mask & 2) ? NULL : &th,
                                  (null_mask & 4) ? NULL : &qt);
    printf("RET %d\n", ret);
    printf("TNULL %d\n", table == NULL);
    printf("TW %d\n", tw);
    printf("TH %d\n", th);
    printf("QT %d\n", qt);
    if (table && nb_mb <= 65536u) {
        printf("TB ");
        for (unsigned i = 0; i < nb_mb; i++)
            printf("%02x", (unsigned char)table[i]);
        printf("\n");
    }
    av_free(table);
    av_frame_free(&f);
}

int main(void)
{
    static const int wh[][2] = {
        {0, 0}, {1, 1}, {15, 15}, {16, 16}, {17, 17}, {31, 33},
        {320, 240}, {1920, 1080}, {255, 255}, {256, 256}, {257, 257},
        {INT_MAX, INT_MAX}, {INT_MIN, INT_MIN}, {-1, -1}, {-16, -16},
        {-17, -17}, {-32, -32}, {-33, -33}, {0, 16}, {16, 0},
        {INT_MAX, 0}, {0, INT_MAX}, {65535, 1}, {1, 65535},
        {-32, 16}, {16, -32}, {INT_MAX, 1}, {1, INT_MAX},
    };
    static const int types[] = {
        AV_VIDEO_ENC_PARAMS_NONE, AV_VIDEO_ENC_PARAMS_VP9,
        AV_VIDEO_ENC_PARAMS_H264, AV_VIDEO_ENC_PARAMS_MPEG2,
        3, 100, INT_MIN, INT_MAX,
    };
    static const int qps[] = {
        0, 1, -1, 127, 128, 255, 256, -128, -129,
        INT_MIN, INT_MAX, 1000, -1000,
    };
    const int nwh = (int)(sizeof(wh) / sizeof(wh[0]));
    const int ntypes = (int)(sizeof(types) / sizeof(types[0]));
    const int nqps = (int)(sizeof(qps) / sizeof(qps[0]));

    printf("VER 9.1\n");

    /* A: no side data at all, every out-param NULL combination. */
    for (int w = 0; w < nwh; w++)
        for (int m = 0; m < 8; m++)
            run_case(wh[w][0], wh[w][1], NO_SD, 0, 0, 0, 0, 0, 0, 0, 0, m);

    /* A2: side data with the extreme dimensions (ENOMEM path, nb_mb wrap
     * to 1, zero-size allocation). */
    for (int w = 0; w < nwh; w++) {
        run_case(wh[w][0], wh[w][1], AV_VIDEO_ENC_PARAMS_MPEG2, 0, 100, 0,
                 0, 0, 0, 0, 0, 0);
        run_case(wh[w][0], wh[w][1], AV_VIDEO_ENC_PARAMS_H264, 0, -1, 0,
                 0, 0, 0, 0, 0, 7);
    }
    /* nb_mb == 1 via the 0xFFFFFFFF * 0xFFFFFFFF wrap. */
    run_case(-32, -32, AV_VIDEO_ENC_PARAMS_MPEG2, 1, 100, 0, 0, 0, 0, 0, 0, 0);
    run_case(-33, -33, AV_VIDEO_ENC_PARAMS_H264, 1, -1, 0, 0, 0, 0, 0, 0, 0);
    run_case(-32, -32, AV_VIDEO_ENC_PARAMS_MPEG2, 2, 100, 0, 0, 0, 0, 0, 0, 0);
    run_case(-32, -32, AV_VIDEO_ENC_PARAMS_H264, 0, 100, 1, 0, 0, 0, 0, 0, 0);

    /* B: every type x qp with nb_blocks == 0 (uniform-fill path), all
     * out-param NULL combinations. */
    for (int t = 0; t < ntypes; t++)
        for (int q = 0; q < nqps; q++)
            for (int m = 0; m < 8; m++)
                run_case(16, 16, types[t], 0, qps[q], 0, 0, 0, 0, 0, 0, m);

    /* C: valid types, nb_blocks == nb_mb, every delta kind, small shapes. */
    for (int t = 2; t <= 3; t++)
        for (int q = 0; q < nqps; q++)
            for (int d = 0; d < 10; d++)
                for (int w = 0; w < 6; w++) {
                    unsigned mb_h = (unsigned)((wh[w][1] + 15) / 16);
                    unsigned mb_w = (unsigned)((wh[w][0] + 15) / 16);
                    run_case(wh[w][0], wh[w][1], types[t], mb_h * mb_w,
                             qps[q], d, 0, 0, 0, 0, 0, 0);
                }

    /* D: nb_blocks mismatch (0 < nb_blocks != nb_mb) -> ENOSYS. */
    for (int t = 2; t <= 3; t++)
        for (int w = 0; w < 6; w++) {
            unsigned mb_h = (unsigned)((wh[w][1] + 15) / 16);
            unsigned mb_w = (unsigned)((wh[w][0] + 15) / 16);
            unsigned nb_mb = mb_h * mb_w;
            run_case(wh[w][0], wh[w][1], types[t], nb_mb + 1, 100, 0, 0, 0, 0, 0, 0, 0);
            run_case(wh[w][0], wh[w][1], types[t], 1, 100, 0, 0, 0, 0, 0, 0, 0);
            run_case(wh[w][0], wh[w][1], types[t], 2, 100, 0, 0, 0, 0, 0, 0, 0);
        }

    /* E: hand-crafted side data with block_size != sizeof and
     * blocks_offset != offsetof. */
    {
        static const unsigned bs[] = {20, 24, 32, 64};
        static const unsigned bo[] = {64, 128};
        for (int t = 2; t <= 3; t++)
            for (int b = 0; b < 4; b++)
                for (int o = 0; o < 2; o++)
                    for (int w = 4; w < 6; w++) {
                        unsigned mb_h = (unsigned)((wh[w][1] + 15) / 16);
                        unsigned mb_w = (unsigned)((wh[w][0] + 15) / 16);
                        run_case(wh[w][0], wh[w][1], types[t], mb_h * mb_w,
                                 100, 1, 1, bs[b], bo[o], 0, 0, 0);
                    }
    }

    /* F: extra non-VENC side data and duplicate VENC side data. */
    for (int e = 0; e < 2; e++)
        for (int d = 0; d < 2; d++)
            for (int m = 0; m < 8; m += 7)
                run_case(16, 16, AV_VIDEO_ENC_PARAMS_MPEG2, 0, 42, 0, 0, 0, 0,
                         e, d, m);

    /* G: deterministic sweep over random parameter combinations. */
    for (int i = 0; i < 600; i++) {
        int width  = (int)(gen64() % 76) - 5;   /* -5 .. 70 */
        int height = (int)(gen64() % 76) - 5;
        int type   = types[gen64() % ntypes];
        unsigned mb_h = (unsigned)((height + 15) / 16);
        unsigned mb_w = (unsigned)((width + 15) / 16);
        unsigned nb_mb = mb_h * mb_w;
        unsigned nb_blocks;
        switch (gen64() % 4) {
        case 0: nb_blocks = 0; break;
        case 1: nb_blocks = nb_mb; break;
        case 2: nb_blocks = nb_mb + 1; break;
        default: nb_blocks = 1 + (unsigned)(gen64() % 3); break;
        }
        int qp = (int)gen64();
        int dk = (int)(gen64() % 10);
        int custom = (int)(gen64() % 4 == 0);
        unsigned cbs = custom ? (20u << (gen64() % 3)) : 0; /* 20, 40, 80 */
        unsigned cbo = custom ? (64u * (1 + gen64() % 2)) : 0;
        int es = (int)(gen64() % 2);
        int ds = (int)(gen64() % 2);
        int nm = (int)(gen64() % 8);
        run_case(width, height, type, nb_blocks, qp, dk, custom, cbs, cbo,
                 es, ds, nm);
    }

    /* H: ff_norm_qscale() over the whole type range. */
    {
        static const int ntypes2[] = {
            AV_VIDEO_ENC_PARAMS_NONE, AV_VIDEO_ENC_PARAMS_VP9,
            AV_VIDEO_ENC_PARAMS_H264, AV_VIDEO_ENC_PARAMS_MPEG2,
            3, INT_MIN, INT_MAX,
        };
        static const int qs[] = {
            INT_MIN, INT_MAX, -1, 0, 1, 2, 3, 255, 256, 1000, -1000,
        };
        for (int q = 0; q < (int)(sizeof(qs) / sizeof(qs[0])); q++)
            for (int t = 0; t < (int)(sizeof(ntypes2) / sizeof(ntypes2[0])); t++)
                printf("NORM %d %d %d\n", qs[q], ntypes2[t],
                       ff_norm_qscale(qs[q], ntypes2[t]));
    }

    printf("DONE\n");
    return 0;
}
