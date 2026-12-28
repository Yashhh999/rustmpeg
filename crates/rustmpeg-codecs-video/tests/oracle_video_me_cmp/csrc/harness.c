/* me_cmp.c C oracle harness (FFmpeg release/9.1).
 *
 * Compiles the VERBATIM libavcodec/me_cmp.c (release/9.1) together with
 * verbatim dependency excerpts, against minimal stub headers for the
 * libavcodec-internal structs and the verbatim libavutil headers.  Only the
 * CONFIG_GPL / CONFIG_SNOW / ARCH dispatch is stubbed (pure C reference
 * paths); every arithmetic kernel is the verbatim upstream C.
 *
 * The harness prints a one-line-per-case transcript:
 *   <tag> <stride> <h> <pat> <fnv1a64(p1)> <fnv1a64(p2)> <result>
 * for the pixel/block comparison functions, plus SETCMP / INIT / SUMABS
 * families for ff_set_cmp, ff_me_cmp_init and sum_abs_dctelem_c.  The Rust
 * oracle replays the same battery and compares line-for-line.
 *
 * Build (from the harness directory):
 *   gcc -O2 -fwrapv -std=c11 -Wall -Wextra -DHAVE_AV_CONFIG_H \
 *       -I stubs -I excerpts -I . -I FFmpeg-n9.1/libavcodec -I FFmpeg-n9.1 \
 *       -o harness.exe harness.c dep_fdct.c dep_simple_idct.c dep_jrevdct.c
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config.h"
#include "config_components.h"
#include "avcodec.h"
#include "me_cmp.h"
#include "mpegvideoenc.h"
#include "copy_block.h"
#include "mathops.h"
#include "simple_idct.h"
#include "fdctdsp.h"
#include "dct.h"

/* Constants that live in mpegvideo_enc.c (not a header) upstream. */
#define QUANT_BIAS_SHIFT 8
#define QMAT_SHIFT 21

/* ---- verbatim dependency excerpts (no macro collisions with me_cmp.c) ---- */
#include "dep_misc.c"    /* ff_square_tab, diff_pixels_c, ff_zigzag_direct */
#include "dep_quant.c"   /* denoise_dct, ff_block_permute, dct_quantize_c,
                            dct_unquantize_mpeg1_{intra,inter}_c */

/* the module under test */
#include "me_cmp.c"

/* av_log sink (ff_set_cmp logs an error on invalid cmp selection). */
void av_log(void *avcl, int level, const char *fmt, ...)
{
    (void)avcl;
    (void)level;
    (void)fmt;
}

/* ff_dsputil_init_dwt (snow_dwt.c) is called by ff_me_cmp_init under
 * CONFIG_SNOW_*.  The real one wires c->w53/w97 to the Snow DWT comparators,
 * whose callback signature differs from me_cmp_func; the crate's
 * ff_me_cmp_init leaves w53/w97 NULL (documented deviation), so the harness
 * uses a no-op to reproduce exactly that wiring. */
void ff_dsputil_init_dwt(MECmpContext *c)
{
    (void)c;
}

/* ------------------------------------------------------------------ */
/* Deterministic inputs                                                */
/* ------------------------------------------------------------------ */

#define BUFSZ 1024
#define MAXQ 32

static uint8_t p1[BUFSZ], p2[BUFSZ];

/* pat 0: affine ramps; pat 1: two LCG streams; pat 2: identical (zero
 * difference); pat 3: 0x00/0xFF extremes. */
static void fill_pix(int pat)
{
    int i;
    uint32_t s1 = 0x12345678u, s2 = 0x9abcdef0u;
    for (i = 0; i < BUFSZ; i++) {
        switch (pat) {
        case 0:
            p1[i] = (uint8_t)(i * 37 + 11);
            p2[i] = (uint8_t)(i * 53 + 7);
            break;
        case 1:
            s1 = s1 * 1664525u + 1013904223u;
            s2 = s2 * 1664525u + 1013904223u;
            p1[i] = (uint8_t)(s1 >> 24);
            p2[i] = (uint8_t)(s2 >> 24);
            break;
        case 2:
            p1[i] = (uint8_t)(i * 37 + 11);
            p2[i] = p1[i];
            break;
        default:
            p1[i] = (uint8_t)((i & 1) ? 0xFF : 0x00);
            p2[i] = (uint8_t)((i & 2) ? 0xFF : 0x00);
            break;
        }
    }
}

/* FNV-1a 64-bit digest of a byte buffer (pins the regenerated inputs). */
static uint64_t fnv1a64(const uint8_t *p)
{
    uint64_t h = 0xcbf29ce484222325ULL;
    int i;
    for (i = 0; i < BUFSZ; i++) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

/* ------------------------------------------------------------------ */
/* Global context (mirrored by the Rust oracle)                        */
/* ------------------------------------------------------------------ */

static AVCodecContext avctx;
static MPVEncContext ctx;
static MECmpContext mecc;

/* Deterministic synthetic quant matrices / VLC length tables.  These stand
 * in for the encoder-generated tables (ff_mpv_encode_init builds the real
 * ones from the MPEG VLC codes); me_cmp.c only indexes them, so any
 * deterministic content exercises the same logic.  Documented deviation. */
static int q_intra_mat[MAXQ][64], q_chroma_mat[MAXQ][64], q_inter_mat[MAXQ][64];
static uint8_t vlc_intra[8192], vlc_intra_last[8192];
static uint8_t vlc_inter[8192], vlc_inter_last[8192];
static uint8_t vlc_dc[8192];

static void setup_global(void)
{
    int i, q;
    memset(&avctx, 0, sizeof avctx);
    avctx.nsse_weight = 8;
    memset(&ctx, 0, sizeof ctx);
    ctx.c.avctx = &avctx;
    ctx.c.y_dc_scale = 8;
    ctx.c.c_dc_scale = 8;
    ctx.c.h263_aic = 0;
    ctx.c.qscale = 8;
    ctx.c.mb_intra = 0;
    ctx.c.block_last_index[0] = 0;
    for (i = 0; i < 64; i++) {
        ctx.c.intra_scantable.scantable = ff_zigzag_direct;
        ctx.c.intra_scantable.permutated[i] = ff_zigzag_direct[i];
        ctx.c.inter_scantable.scantable = ff_zigzag_direct;
        ctx.c.inter_scantable.permutated[i] = ff_zigzag_direct[i];
        ctx.c.intra_scantable.raster_end[i] = (uint8_t)i;
        ctx.c.inter_scantable.raster_end[i] = (uint8_t)i;
        /* synthetic quant matrices (1..255) */
        ctx.c.intra_matrix[i] = (uint16_t)(1 + (i * 13 + 5) % 255);
        ctx.c.inter_matrix[i] = (uint16_t)(1 + (i * 29 + 7) % 255);
        ctx.c.idsp.idct_permutation[i] = (uint8_t)i;
    }
    ctx.c.idsp.perm_type = FF_IDCT_PERM_NONE;
    ctx.c.idsp.idct_add = ff_jref_idct_add;
    ctx.fdsp.fdct = ff_jpeg_fdct_islow_8;
    ctx.pdsp.diff_pixels = diff_pixels_c;
    ctx.pdsp.diff_pixels_unaligned = diff_pixels_c;
    ctx.sum_abs_dctelem = sum_abs_dctelem_c;
    ctx.dct_quantize = dct_quantize_c;
    ctx.c.dct_unquantize_inter = dct_unquantize_mpeg1_inter_c;
    ctx.c.dct_unquantize_intra = dct_unquantize_mpeg1_intra_c;
    ctx.sse_cmp[0] = sse16_c;
    ctx.sse_cmp[1] = sse8_c;
    ctx.ac_esc_length = 20;
    ctx.intra_ac_vlc_length = vlc_intra;
    ctx.intra_ac_vlc_last_length = vlc_intra_last;
    ctx.inter_ac_vlc_length = vlc_inter;
    ctx.inter_ac_vlc_last_length = vlc_inter_last;
    ctx.luma_dc_vlc_length = vlc_dc;
    ctx.intra_quant_bias = 0;
    ctx.inter_quant_bias = 0;
    ctx.max_qcoeff = 2047;
    ctx.q_intra_matrix = q_intra_mat;
    ctx.q_chroma_intra_matrix = q_chroma_mat;
    ctx.q_inter_matrix = q_inter_mat;
    ctx.dct_error_sum = NULL; /* denoise_dct is a no-op */
    for (q = 0; q < MAXQ; q++) {
        for (i = 0; i < 64; i++) {
            q_intra_mat[q][i]   = 1 + ((i + 1) * (q + 1) * 7) % 255;
            q_chroma_mat[q][i]  = 1 + ((i + 1) * (q + 1) * 11 + 3) % 255;
            q_inter_mat[q][i]   = 1 + ((i + 1) * (q + 1) * 13 + 5) % 255;
        }
    }
    for (i = 0; i < 8192; i++) {
        vlc_intra[i]      = (uint8_t)((i * 7 + 3) & 0x1F);
        vlc_intra_last[i] = (uint8_t)((i * 11 + 5) & 0x1F);
        vlc_inter[i]      = (uint8_t)((i * 13 + 7) & 0x1F);
        vlc_inter_last[i] = (uint8_t)((i * 17 + 9) & 0x1F);
        vlc_dc[i]         = (uint8_t)((i * 5 + 1) & 0x1F);
    }
}

static void set_ctx(int qscale, int mb_intra)
{
    ctx.c.qscale = qscale;
    ctx.c.mb_intra = mb_intra;
    ctx.c.block_last_index[0] = 0;
}

/* ------------------------------------------------------------------ */
/* Case runners                                                        */
/* ------------------------------------------------------------------ */

typedef int (*cmpfn)(MPVEncContext *, const uint8_t *, const uint8_t *, ptrdiff_t, int);

/* Pixel comparison case: ctx_mode 0 = NULL context, 1 = &ctx. */
static void pix_case(const char *tag, cmpfn f, int stride, int h, int pat, int ctx_mode)
{
    fill_pix(pat);
    printf("%s %d %d %d %016llx %016llx %d\n", tag, stride, h, pat,
           (unsigned long long)fnv1a64(p1), (unsigned long long)fnv1a64(p2),
           f(ctx_mode ? &ctx : NULL, p1, p2, stride, h));
}

/* nsse case: weight < 0 means NULL context (the C default weight 8). */
static void nsse_case(const char *tag, cmpfn f, int stride, int h, int pat, int weight)
{
    fill_pix(pat);
    if (weight >= 0) {
        ctx.c.avctx->nsse_weight = weight;
        printf("%s %d %d %d %d %016llx %016llx %d\n", tag, stride, h, pat, weight,
               (unsigned long long)fnv1a64(p1), (unsigned long long)fnv1a64(p2),
               f(&ctx, p1, p2, stride, h));
    } else {
        printf("%s %d %d %d %d %016llx %016llx %d\n", tag, stride, h, pat, weight,
               (unsigned long long)fnv1a64(p1), (unsigned long long)fnv1a64(p2),
               f(NULL, p1, p2, stride, h));
    }
}

/* Context-heavy 8x8/16 function case (dct_sad / dct_max / dct264 /
 * quant_psnr / rd / bit). */
static void ctx_case(const char *tag, cmpfn f, int stride, int h, int pat, int qscale, int mb_intra)
{
    fill_pix(pat);
    set_ctx(qscale, mb_intra);
    printf("%s %d %d %d %d %d %016llx %016llx %d\n", tag, stride, h, pat, qscale, mb_intra,
           (unsigned long long)fnv1a64(p1), (unsigned long long)fnv1a64(p2),
           f(&ctx, p1, p2, stride, h));
}

/* ------------------------------------------------------------------ */
/* Battery                                                             */
/* ------------------------------------------------------------------ */

static const int cfg16[][2] = { {16,2},{16,8},{16,16},{32,8},{32,16},{17,16} };
static const int cfg8[][2]  = { {8,2},{8,4},{8,8},{8,16},{24,8},{24,16},{9,16} };
static const int cfg4[][2]  = { {4,2},{4,4},{4,8},{20,8} };
#define NCFG16 (int)(sizeof cfg16 / sizeof cfg16[0])
#define NCFG8  (int)(sizeof cfg8  / sizeof cfg8[0])
#define NCFG4  (int)(sizeof cfg4  / sizeof cfg4[0])

static void run_pixel_group(const char *tag, cmpfn f, const int cfg[][2], int ncfg, int ctx_mode)
{
    int c, pat;
    for (c = 0; c < ncfg; c++)
        for (pat = 0; pat < 4; pat++)
            pix_case(tag, f, cfg[c][0], cfg[c][1], pat, ctx_mode);
}

static void run_ctx_group(const char *tag, cmpfn f, const int cfg[][2], int ncfg,
                          const int *qs, int nq, int mb)
{
    int c, qi, pat;
    for (c = 0; c < ncfg; c++)
        for (qi = 0; qi < nq; qi++)
            for (pat = 0; pat < 2; pat++)
                ctx_case(tag, f, cfg[c][0], cfg[c][1], pat, qs[qi], mb);
}

int main(void)
{
    static const int qs[] = { 1, 2, 5, 8, 16, 31 };
    int c, pat;

    setup_global();

    /* ---- Group A: pure-pixel 8-wide (NULL context) ---- */
    run_pixel_group("sse4",        sse4_c,        cfg4, NCFG4, 0);
    run_pixel_group("sse8",        sse8_c,        cfg8, NCFG8, 0);
    run_pixel_group("sad8",        pix_abs8_c,    cfg8, NCFG8, 0);
    run_pixel_group("sad8x2",      pix_abs8_x2_c, cfg8, NCFG8, 0);
    run_pixel_group("sad8y2",      pix_abs8_y2_c, cfg8, NCFG8, 0);
    run_pixel_group("sad8xy2",     pix_abs8_xy2_c,cfg8, NCFG8, 0);
    run_pixel_group("med8",        pix_median_abs8_c, cfg8, NCFG8, 0);
    run_pixel_group("vsad8",       vsad8_c,       cfg8, NCFG8, 0);
    run_pixel_group("vsad8i",      vsad_intra8_c, cfg8, NCFG8, 0);
    run_pixel_group("vsse8",       vsse8_c,       cfg8, NCFG8, 0);
    run_pixel_group("vsse8i",      vsse_intra8_c, cfg8, NCFG8, 0);
    run_pixel_group("had8",        hadamard8_diff8x8_c,  cfg8, NCFG8, 0);
    run_pixel_group("had8i",       hadamard8_intra8x8_c, cfg8, NCFG8, 0);

    /* ---- Group B: pure-pixel 16-wide (NULL context) ---- */
    run_pixel_group("sse16",       sse16_c,       cfg16, NCFG16, 0);
    run_pixel_group("sad16",       pix_abs16_c,   cfg16, NCFG16, 0);
    run_pixel_group("sad16x2",     pix_abs16_x2_c,cfg16, NCFG16, 0);
    run_pixel_group("sad16y2",     pix_abs16_y2_c,cfg16, NCFG16, 0);
    run_pixel_group("sad16xy2",    pix_abs16_xy2_c,cfg16, NCFG16, 0);
    run_pixel_group("med16",       pix_median_abs16_c, cfg16, NCFG16, 0);
    run_pixel_group("vsad16",      vsad16_c,      cfg16, NCFG16, 0);
    run_pixel_group("vsad16i",     vsad_intra16_c,cfg16, NCFG16, 0);
    run_pixel_group("vsse16",      vsse16_c,      cfg16, NCFG16, 0);
    run_pixel_group("vsse16i",     vsse_intra16_c,cfg16, NCFG16, 0);
    run_pixel_group("had16",       hadamard8_diff16_c,  cfg16, NCFG16, 0);
    run_pixel_group("had16i",      hadamard8_intra16_c, cfg16, NCFG16, 0);

    /* ---- Group C: context 8x8 ---- */
    run_pixel_group("dctsad8",     dct_sad8x8_c,     cfg8, NCFG8, 1);
    run_pixel_group("dct264_8",    dct264_sad8x8_c,  cfg8, NCFG8, 1);
    run_pixel_group("dctmax8",     dct_max8x8_c,     cfg8, NCFG8, 1);
    run_ctx_group("qpsnr8",        quant_psnr8x8_c,  cfg8, NCFG8, qs, 6, 0);
    run_ctx_group("rd8",           rd8x8_c,          cfg8, NCFG8, qs, 6, 0);
    run_ctx_group("rd8i",          rd8x8_c,          cfg8, NCFG8, qs, 6, 1);
    run_ctx_group("bit8",          bit8x8_c,         cfg8, NCFG8, qs, 6, 0);
    run_ctx_group("bit8i",         bit8x8_c,         cfg8, NCFG8, qs, 6, 1);

    /* ---- Group D: context 16-wide ---- */
    run_pixel_group("dctsad16",    dct_sad16_c,      cfg16, NCFG16, 1);
    run_pixel_group("dct264_16",   dct264_sad16_c,   cfg16, NCFG16, 1);
    run_pixel_group("dctmax16",    dct_max16_c,      cfg16, NCFG16, 1);
    run_ctx_group("qpsnr16",       quant_psnr16_c,   cfg16, NCFG16, qs, 6, 0);
    run_ctx_group("rd16",          rd16_c,           cfg16, NCFG16, qs, 6, 0);
    run_ctx_group("rd16i",         rd16_c,           cfg16, NCFG16, qs, 6, 1);
    run_ctx_group("bit16",         bit16_c,          cfg16, NCFG16, qs, 6, 0);
    run_ctx_group("bit16i",        bit16_c,          cfg16, NCFG16, qs, 6, 1);

    /* ---- Group E: nsse (NULL context => weight 8, and explicit weights) ---- */
    for (c = 0; c < NCFG8; c++)
        for (pat = 0; pat < 2; pat++) {
            nsse_case("nsse8",  nsse8_c,  cfg8[c][0], cfg8[c][1], pat, -1);
            nsse_case("nsse8",  nsse8_c,  cfg8[c][0], cfg8[c][1], pat, 1);
            nsse_case("nsse8",  nsse8_c,  cfg8[c][0], cfg8[c][1], pat, 8);
            nsse_case("nsse8",  nsse8_c,  cfg8[c][0], cfg8[c][1], pat, 0);
            nsse_case("nsse8",  nsse8_c,  cfg8[c][0], cfg8[c][1], pat, -3);
        }
    for (c = 0; c < NCFG16; c++)
        for (pat = 0; pat < 2; pat++) {
            nsse_case("nsse16", nsse16_c, cfg16[c][0], cfg16[c][1], pat, -1);
            nsse_case("nsse16", nsse16_c, cfg16[c][0], cfg16[c][1], pat, 1);
            nsse_case("nsse16", nsse16_c, cfg16[c][0], cfg16[c][1], pat, 8);
            nsse_case("nsse16", nsse16_c, cfg16[c][0], cfg16[c][1], pat, 0);
            nsse_case("nsse16", nsse16_c, cfg16[c][0], cfg16[c][1], pat, -3);
        }

    /* ---- Group F: zero_cmp ---- */
    fill_pix(0);
    printf("zero %d %d %d %016llx %016llx %d\n", 16, 16, 0,
           (unsigned long long)fnv1a64(p1), (unsigned long long)fnv1a64(p2),
           zero_cmp(NULL, p1, p2, 16, 16));

    /* ---- Group G: sum_abs_dctelem_c ---- */
    {
        static const int16_t blk_ramp[64] = {
            0,1,-1,2,-2,3,-3,4,-4,5,-5,6,-6,7,-7,8,
            -8,9,-9,10,-10,11,-11,12,-12,13,-13,14,-14,15,-15,16,
            -16,17,-17,18,-18,19,-19,20,-20,21,-21,22,-22,23,-23,24,
            -24,25,-25,26,-26,27,-27,28,-28,29,-29,30,-30,31,-31,32
        };
        int16_t blk[64];
        int i;
        printf("sumabs ramp %d\n", sum_abs_dctelem_c(blk_ramp));
        for (i = 0; i < 64; i++) blk[i] = (int16_t)(i * 503 - 16000);
        printf("sumabs lcg %d\n", sum_abs_dctelem_c(blk));
        for (i = 0; i < 64; i++) blk[i] = (i & 1) ? INT16_MAX : INT16_MIN;
        printf("sumabs ext %d\n", sum_abs_dctelem_c(blk));
        for (i = 0; i < 64; i++) blk[i] = 0;
        printf("sumabs zero %d\n", sum_abs_dctelem_c(blk));
    }

    /* ---- Group H: ff_set_cmp ---- */
    {
        static const int types[] = { 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,255,256,257 };
        int ti, mpvenc, i;
        for (ti = 0; ti < (int)(sizeof types / sizeof types[0]); ti++) {
            for (mpvenc = 0; mpvenc < 2; mpvenc++) {
                me_cmp_func cmp[6];
                int ret = ff_set_cmp(&mecc, cmp, types[ti], mpvenc);
                fill_pix(0);
                set_ctx(8, 0);
                printf("setcmp %d %d %d", types[ti], mpvenc, ret);
                for (i = 0; i < 6; i++) {
                    if (ret == 0 && cmp[i])
                        printf(" %d", cmp[i](&ctx, p1, p2, 16, 16));
                    else
                        printf(" none");
                }
                printf("\n");
            }
        }
    }

    /* ---- Group I: ff_me_cmp_init wiring ---- */
    {
        static const char *names[15] = {
            "sad","sse","hadamard8_diff","dct_sad","quant_psnr","bit","rd",
            "vsad","vsse","nsse","w53","w97","dct_max","dct264_sad","median_sad"
        };
        me_cmp_func *arrs[15];
        int ai, i;
        memset(&mecc, 0xFF, sizeof mecc); /* ff_me_cmp_init must memset it */
        ff_me_cmp_init(&mecc, &avctx);
        arrs[0] = mecc.sad; arrs[1] = mecc.sse; arrs[2] = mecc.hadamard8_diff;
        arrs[3] = mecc.dct_sad; arrs[4] = mecc.quant_psnr; arrs[5] = mecc.bit;
        arrs[6] = mecc.rd; arrs[7] = mecc.vsad; arrs[8] = mecc.vsse;
        arrs[9] = mecc.nsse; arrs[10] = mecc.w53; arrs[11] = mecc.w97;
        arrs[12] = mecc.dct_max; arrs[13] = mecc.dct264_sad; arrs[14] = mecc.median_sad;
        fill_pix(0);
        set_ctx(8, 0);
        for (ai = 0; ai < 15; ai++) {
            for (i = 0; i < 6; i++) {
                printf("init %s %d ", names[ai], i);
                if (arrs[ai][i])
                    printf("%d\n", arrs[ai][i](&ctx, p1, p2, 16, 16));
                else
                    printf("none\n");
            }
        }
        for (i = 0; i < 4; i++) {
            printf("init pix_abs0 %d ", i);
            if (mecc.pix_abs[0][i]) printf("%d\n", mecc.pix_abs[0][i](&ctx, p1, p2, 16, 16));
            else printf("none\n");
            printf("init pix_abs1 %d ", i);
            if (mecc.pix_abs[1][i]) printf("%d\n", mecc.pix_abs[1][i](&ctx, p1, p2, 8, 16));
            else printf("none\n");
        }
        if (mecc.sum_abs_dctelem) {
            int16_t blk[64];
            for (i = 0; i < 64; i++) blk[i] = (int16_t)(i * 321 - 10000);
            printf("init sum_abs_dctelem %d\n", mecc.sum_abs_dctelem(blk));
        } else {
            printf("init sum_abs_dctelem none\n");
        }
    }

    return 0;
}
