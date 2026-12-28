/*
 * gcc-compiled oracle for the WMV2 encoder (FFmpeg release/9.1 wmv2enc.c).
 *
 * The verbatim upstream wmv2enc.c is #included so its static functions
 * (encode_ext_header, wmv2_encode_picture_header, wmv2_encode_mb,
 * wmv2_get_cbp_table_index) are visible.  The non-static helpers it calls
 * (ff_msmpeg4_*, ff_h263_pred_motion, ff_rl_init, ...) come from the
 * release/9.1 libavcodec.a built at /home/vscode/ffmpeg9 (--disable-asm,
 * pure C).  Compiled with gcc -O2 -fwrapv.
 *
 * Output format (one record per line):
 *   name=<nbits>:<hex>     bit dump (MSB-first, final byte zero-padded)
 *   name=<hex>             raw byte dump
 *   name=<decimal>         integer dump
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "libavcodec/wmv2enc.c"

/* ------------------------------------------------------------------ */
/* Stubs for the generic-core symbols that wmv2enc.c references but this  */
/* harness never calls (we drive the static functions with hand-built     */
/* contexts).  Stubbing them keeps the huge mpegvideo_enc.o out of the    */
/* link.                                                                */
/* ------------------------------------------------------------------ */
const AVClass ff_mpv_enc_class = { 0 };
int ff_mpv_encode_init(AVCodecContext *avctx) { (void)avctx; return 0; }
int ff_mpv_encode_end(AVCodecContext *avctx) { (void)avctx; return 0; }
int ff_mpv_encode_picture(AVCodecContext *avctx, AVPacket *pkt,
                          const AVFrame *pic, int *got_packet)
{
    (void)avctx; (void)pkt; (void)pic; (void)got_packet; return 0;
}

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */

static void dump_bits(const char *name, PutBitContext *pb, int nbits)
{
    /* The pending bits live in bit_buf until flushed; flush a copy (it
     * writes into the shared buffer) and then read the buffer MSB-first. */
    PutBitContext tmp = *pb;
    int i;
    flush_put_bits(&tmp);
    printf("%s=%d:", name, nbits);
    for (i = 0; i < nbits; i++) {
        int bit = (pb->buf[i >> 3] >> (7 - (i & 7))) & 1;
        putchar('0' + bit);
    }
    printf("\n");
}

static void dump_bytes(const char *name, const uint8_t *p, int n)
{
    int i;
    printf("%s=", name);
    for (i = 0; i < n; i++) printf("%02x", p[i]);
    printf("\n");
}

/* A zeroed, generously-sized scratch picture for MV / DC / coded-block
 * prediction.  All prediction neighbours read zero. */
static int16_t mv_buf[256][2];
static int16_t dc_buf[256];
static uint8_t coded_block_buf[256];

static void base_ctx(WMV2EncContext *w, AVCodecContext *avctx,
                     uint8_t *pb_buf, int pb_size)
{
    int i;
    memset(w, 0, sizeof(*w));
    memset(avctx, 0, sizeof(*avctx));
    avctx->lowres = 0;
    w->msmpeg4.m.s.c.avctx = avctx;
    w->msmpeg4.m.s.c.msmpeg4_version = MSMP4_WMV2;
    w->msmpeg4.m.s.c.qscale = 2;
    w->msmpeg4.m.s.c.pict_type = AV_PICTURE_TYPE_I;
    w->msmpeg4.m.s.c.no_rounding = 1;
    w->msmpeg4.m.s.flipflop_rounding = 1;
    w->msmpeg4.m.s.c.mb_width = 2;
    w->msmpeg4.m.s.c.mb_height = 2;
    w->msmpeg4.m.s.c.mb_stride = 3;
    w->msmpeg4.m.s.c.b8_stride = 4;
    w->msmpeg4.m.s.c.mb_x = 0;
    w->msmpeg4.m.s.c.mb_y = 0;
    w->msmpeg4.m.s.c.first_slice_line = 0;
    w->msmpeg4.m.s.c.resync_mb_x = 0;
    w->msmpeg4.m.s.c.h263_pred = 1;
    /* identity idct permutation */
    for (i = 0; i < 64; i++)
        w->msmpeg4.m.s.c.idsp.idct_permutation[i] = i;
    /* block index / wrap layout (all in bounds of the zeroed scratch) */
    w->msmpeg4.m.s.c.block_index[0] = 8;
    w->msmpeg4.m.s.c.block_index[1] = 9;
    w->msmpeg4.m.s.c.block_index[2] = 10;
    w->msmpeg4.m.s.c.block_index[3] = 11;
    w->msmpeg4.m.s.c.block_index[4] = 16;
    w->msmpeg4.m.s.c.block_index[5] = 17;
    for (i = 0; i < 6; i++)
        w->msmpeg4.m.s.c.block_wrap[i] = 4;
    w->msmpeg4.m.s.c.coded_block = coded_block_buf;
    w->msmpeg4.m.s.c.dc_val = dc_buf;
    w->msmpeg4.m.s.c.cur_pic.motion_val[0] = mv_buf;
    w->msmpeg4.m.s.c.cur_pic.motion_val[1] = mv_buf;
    /* MSMPEG4 DC scale tables + scantables + RL tables */
    ff_msmpeg4_common_init(&w->msmpeg4.m.s.c,
                           w->msmpeg4.m.s.permutated_intra_h_scantable,
                           w->msmpeg4.m.s.permutated_intra_v_scantable);
    /* Build the MSMPEG4 encoder statics (mv_vector_tables, rl_length):
     * upstream ff_mpv_encode_init calls ff_msmpeg4_encode_init, which the
     * harness stubs out.  Without this the MV VLC tables stay zero. */
    ff_msmpeg4_encode_init(&w->msmpeg4.m);
    w->msmpeg4.m.s.c.y_dc_scale = 8;
    w->msmpeg4.m.s.c.c_dc_scale = 8;
    init_put_bits(&w->msmpeg4.m.s.pb, pb_buf, pb_size);
}

/* ------------------------------------------------------------------ */
/* wmv2_get_cbp_table_index: exhaustive                                  */
/* ------------------------------------------------------------------ */
static void test_cbp_index(void)
{
    int q, c;
    for (q = 0; q <= 31; q++)
        for (c = 0; c <= 2; c++) {
            char name[64];
            snprintf(name, sizeof(name), "cbp_q%d_c%d", q, c);
            printf("%s=%d\n", name, wmv2_get_cbp_table_index(q, c));
        }
}

/* ------------------------------------------------------------------ */
/* encode_ext_header                                                    */
/* ------------------------------------------------------------------ */
static void test_ext_header(void)
{
    static const struct { int tbnum, tbden; int64_t bit_rate; int lf; } cases[] = {
        { 1, 25, 200000, 0 },
        { 1, 30000, 200000, 0 },   /* tb.num set below */
        { 1, 25, 0, 1 },
        { 1, 25, 10000000, 0 },
        { 1, 30, 384000, 1 },
        { 1, 24, 128000, 0 },
        { 1, 50, 200000, 1 },
    };
    unsigned k;
    for (k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        WMV2EncContext w;
        AVCodecContext avctx;
        uint8_t pb_buf[64];
        uint8_t extradata[4 + AV_INPUT_BUFFER_PADDING_SIZE];
        char name[64];
        memset(extradata, 0, sizeof(extradata));
        base_ctx(&w, &avctx, pb_buf, sizeof(pb_buf));
        avctx.extradata = extradata;
        avctx.extradata_size = 4;
        avctx.time_base.num = cases[k].tbnum;
        avctx.time_base.den = cases[k].tbden;
        if (k == 1) { /* 30000/1001 */
            avctx.time_base.num = 1001;
            avctx.time_base.den = 30000;
        }
        avctx.bit_rate = cases[k].bit_rate;
        w.msmpeg4.m.bit_rate = cases[k].bit_rate;
        w.msmpeg4.m.s.loop_filter = cases[k].lf;
        w.msmpeg4.m.s.c.mb_height = 3;
        encode_ext_header(&w);
        snprintf(name, sizeof(name), "ext_%u", k);
        dump_bytes(name, extradata, 4);
        printf("ext_%u_slice_height=%d\n", k, w.msmpeg4.m.s.slice_height);
        printf("ext_%u_flags=%d%d%d%d%d\n", k,
               w.mspel_bit, w.abt_flag, w.j_type_bit,
               w.top_left_mv_flag, w.per_mb_rl_bit);
    }
}

/* ------------------------------------------------------------------ */
/* wmv2_encode_picture_header                                           */
/* ------------------------------------------------------------------ */
static void test_picture_header(void)
{
    static const struct { int pict; int q; } cases[] = {
        { AV_PICTURE_TYPE_I, 2 },
        { AV_PICTURE_TYPE_I, 31 },
        { AV_PICTURE_TYPE_I, 1 },
        { AV_PICTURE_TYPE_P, 2 },
        { AV_PICTURE_TYPE_P, 11 },
        { AV_PICTURE_TYPE_P, 21 },
        { AV_PICTURE_TYPE_P, 31 },
    };
    unsigned k;
    for (k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        WMV2EncContext w;
        AVCodecContext avctx;
        uint8_t pb_buf[512];
        char name[64];
        int nbits;
        base_ctx(&w, &avctx, pb_buf, sizeof(pb_buf));
        /* the feature bits encode_ext_header would have set */
        w.mspel_bit = 1;
        w.abt_flag = 1;
        w.j_type_bit = 1;
        w.top_left_mv_flag = 0;
        w.per_mb_rl_bit = 1;
        w.msmpeg4.m.s.c.pict_type = cases[k].pict;
        w.msmpeg4.m.s.c.qscale = cases[k].q;
        w.msmpeg4.m.s.pb = (PutBitContext){0};
        init_put_bits(&w.msmpeg4.m.s.pb, pb_buf, sizeof(pb_buf));
        wmv2_encode_picture_header(&w.msmpeg4.m);
        nbits = put_bits_count(&w.msmpeg4.m.s.pb);
        snprintf(name, sizeof(name), "ph_%u", k);
        dump_bits(name, &w.msmpeg4.m.s.pb, nbits);
        printf("ph_%u_cbp=%d\n", k, w.cbp_table_index);
        printf("ph_%u_ms=%d,%d,%d,%d\n", k,
               w.msmpeg4.dc_table_index,
               w.msmpeg4.mv_table_index,
               w.msmpeg4.per_mb_rl_table,
               w.msmpeg4.esc3_run_length);
    }
}

/* ------------------------------------------------------------------ */
/* wmv2_encode_mb                                                       */
/* ------------------------------------------------------------------ */

/* deterministic block filler */
static void fill_block(int16_t block[64], int seed, int intra)
{
    int i;
    for (i = 0; i < 64; i++) {
        int v = (seed * 1103515245 + i * 12345 + 12345) & 0xffff;
        if (intra && i == 0)
            v = (seed * 7 + 3) & 0x3ff;
        block[i] = (int16_t)(v - 0x8000);
        /* sparsify: keep ~half the coefficients zero */
        if ((i + seed) % 3 == 0)
            block[i] = 0;
    }
    if (intra)
        block[0] = (int16_t)((seed * 13 + 5) % 200 - 100);
}

static void test_encode_mb(void)
{
    /* (mb_intra, pict_type, qscale, seed) */
    static const struct { int intra; int pict; int q; int seed; } cases[] = {
        { 1, AV_PICTURE_TYPE_I, 2, 1 },
        { 1, AV_PICTURE_TYPE_I, 2, 2 },
        { 1, AV_PICTURE_TYPE_I, 31, 3 },
        { 1, AV_PICTURE_TYPE_P, 2, 4 },
        { 0, AV_PICTURE_TYPE_P, 2, 5 },
        { 0, AV_PICTURE_TYPE_P, 2, 6 },
        { 0, AV_PICTURE_TYPE_P, 11, 7 },
        { 0, AV_PICTURE_TYPE_P, 21, 8 },
        { 0, AV_PICTURE_TYPE_P, 31, 9 },
    };
    unsigned k;
    for (k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        WMV2EncContext w;
        AVCodecContext avctx;
        uint8_t pb_buf[2048];
        char name[64];
        int nbits, i;
        int16_t block[6][64];
        int motion_x = (int)(k * 7 - 20);
        int motion_y = (int)(k * 5 - 10);
        /* ff_msmpeg4_encode_motion indexes a 64x64 table with
         * ((mx + 32) << 6) | (my + 32); keep the synthetic MVs inside
         * [-32, 31] (the encoder clamps real MVs to this range). */
        motion_x = ((motion_x + 32) & 63) - 32;
        motion_y = ((motion_y + 32) & 63) - 32;
        base_ctx(&w, &avctx, pb_buf, sizeof(pb_buf));
        w.mspel_bit = 1;
        w.abt_flag = 1;
        w.j_type_bit = 1;
        w.top_left_mv_flag = 0;
        w.per_mb_rl_bit = 1;
        w.msmpeg4.m.s.c.pict_type = cases[k].pict;
        w.msmpeg4.m.s.c.qscale = cases[k].q;
        w.msmpeg4.m.s.c.mb_intra = cases[k].intra;
        w.msmpeg4.m.s.pb = (PutBitContext){0};
        init_put_bits(&w.msmpeg4.m.s.pb, pb_buf, sizeof(pb_buf));
        /* picture header first (sets cbp_table_index + ms state) */
        wmv2_encode_picture_header(&w.msmpeg4.m);
        /* reset the bitstream to just after the header for a clean MB dump */
        for (i = 0; i < 6; i++)
            fill_block(block[i], cases[k].seed + i, cases[k].intra);
        /* set block_last_index from the actual last non-zero coefficient */
        for (i = 0; i < 6; i++) {
            int j, last = -1;
            for (j = 63; j >= 0; j--)
                if (block[i][j] != 0) { last = j; break; }
            if (cases[k].intra) {
                /* intra: block_last_index >= 1 means "coded" */
                w.msmpeg4.m.s.c.block_last_index[i] = last;
            } else {
                w.msmpeg4.m.s.c.block_last_index[i] = last;
            }
        }
        wmv2_encode_mb(&w.msmpeg4.m.s, block, motion_x, motion_y);
        nbits = put_bits_count(&w.msmpeg4.m.s.pb);
        snprintf(name, sizeof(name), "mb_%u", k);
        /* dump only the MB bits (skip the picture header prefix) */
        {
            /* re-run to isolate: dump whole stream; the header prefix is
             * constant per case and the Rust side replays the same way */
            dump_bits(name, &w.msmpeg4.m.s.pb, nbits);
        }
        printf("mb_%u_tex=%d,%d misc=%d mv=%d\n", k,
               w.msmpeg4.m.s.i_tex_bits, w.msmpeg4.m.s.p_tex_bits,
               w.msmpeg4.m.s.misc_bits, w.msmpeg4.m.s.mv_bits);
    }
}

int main(void)
{
    test_cbp_index();
    test_ext_header();
    test_picture_header();
    test_encode_mb();
    return 0;
}
