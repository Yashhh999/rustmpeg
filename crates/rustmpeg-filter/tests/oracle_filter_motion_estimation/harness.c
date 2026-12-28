/*
 * C oracle harness for libavfilter/motion_estimation.c (FFmpeg release/9.1).
 *
 * The verbatim upstream motion_estimation.c (downloaded from
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/motion_estimation.c,
 * byte-identical to the copy committed next to this file) is #included so
 * the file-scope static search-pattern tables are visible.  Only
 * libavutil/common.h is needed (FFABS/FFMAX/FFMIN/ROUNDED_DIV are macros),
 * so no libavutil library link is required.
 *
 * Build (paths match the swarm image):
 *
 *   mkdir -p /tmp/opencode/me_oracle
 *   gcc -O2 -fwrapv -Wall -Wextra \
 *       -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavfilter \
 *       -o /tmp/opencode/me_oracle/harness harness.c
 *
 * Generate the fixture:
 *
 *   /tmp/opencode/me_oracle/harness gen > motion_estimation_oracle.txt
 *
 * Replay-verify the fixture (stdout is a byte-for-byte echo of every
 * record, so `diff` against the fixture must be empty; exit status 0 iff
 * every record re-executes to the recorded cost/mv):
 *
 *   /tmp/opencode/me_oracle/harness verify motion_estimation_oracle.txt \
 *       > /tmp/opencode/me_oracle/replayed.txt
 *   diff motion_estimation_oracle.txt /tmp/opencode/me_oracle/replayed.txt
 *
 * The harness was also built with -fsanitize=address,undefined and
 * produced a byte-identical transcript, so no exercised path relies on
 * upstream UB (all plane accesses are in-bounds by construction).
 *
 * # Fixture record format (line oriented, key value ...)
 *
 *   VER 9.1
 *   CASE <idx>
 *   kind sad|syn|cmp          sad = search w/ ff_me_cmp_sad, syn = search
 *                             w/ synthetic get_cost, cmp = direct
 *                             ff_me_cmp_sad call
 *   method <0..8>             0=esa 1=tss 2=tdls 3=ntss 4=fss 5=ds
 *                             6=hexbs 7=epzs 8=umh
 *   mb_size <int>  search_param <int>  width <int>  height <int>
 *   x_min <int>  x_max <int>  y_min <int>  y_max <int>
 *   x_mb <int>  y_mb <int>
 *   mv_init <int> <int>       caller's initial mv[2] (C: int mv[2])
 *   pred <int> <int>          me_ctx->pred_x / pred_y
 *   p0_nb <int>  p0_mvs <20 ints>   preds[0].nb + full mvs[10][2]
 *   p1_nb <int>  p1_mvs <20 ints>   preds[1].nb + full mvs[10][2]
 *   linesize_cur <int>  linesize_ref <int>
 *   cur_seed <u64>  cur_pattern <int>  cur_off <int> <int>  cur_hash <hex>
 *   ref_seed <u64>  ref_pattern <int>  ref_off <int> <int>  ref_hash <hex>
 *   synth <int> <int> <int> <u64>     zero_x zero_y mod seed (kind syn)
 *   cmp_mv <int> <int>                direct x_mv/y_mv (kind cmp)
 *   cost <hex u64>                    search return value
 *   mv <int> <int>                    final mv[0]/mv[1]
 *   END
 *
 * Planes are NOT shipped: both sides regenerate them from
 * (seed, pattern, off_x, off_y) with the pure integer recipe below and
 * check the FNV-1a 64 hash of the full linesize*height buffer.
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#include "libavutil/common.h"
#include "motion_estimation.h"
#include "motion_estimation.c"

/* ------------------------------------------------------------------ */
/* deterministic integer recipe (mirrored 1:1 in the Rust replay)       */
/* ------------------------------------------------------------------ */

static uint64_t sm64_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t fnv1a(const uint8_t *buf, size_t n)
{
    uint64_t h = 0xcbf29ce484222325ULL;
    size_t i;
    for (i = 0; i < n; i++) {
        h ^= buf[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static uint64_t hash2d(int x, int y, uint64_t seed)
{
    uint64_t h = (uint64_t)(uint32_t)x * 0x9E3779B97F4A7C15ULL;
    h ^= (uint64_t)(uint32_t)y * 0xC2B2AE3D27D4EB4FULL;
    h ^= seed;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 29;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 32;
    return h;
}

/* pattern: 0 random(splitmix64), 1 ramp, 2 gradient, 3 checker,
 *          4 constant, 5 hash2d(x+off_x, y+off_y, seed) */
static void gen_plane(uint8_t *buf, int linesize, int height, uint64_t seed,
                      int pattern, int off_x, int off_y)
{
    uint64_t s = seed;
    int x, y;
    for (y = 0; y < height; y++) {
        for (x = 0; x < linesize; x++) {
            uint8_t v;
            switch (pattern) {
            case 0:
                v = (uint8_t)(sm64_next(&s) & 0xFF);
                break;
            case 1:
                v = (uint8_t)((x * 7 + y * 13 + (int)(seed & 0xFF)) & 0xFF);
                break;
            case 2:
                v = (uint8_t)((x * 3 + y * 5) & 0xFF);
                break;
            case 3:
                v = (uint8_t)(((x ^ y) & 1) ? 0xFF : 0x00);
                break;
            case 4:
                v = (uint8_t)(seed & 0xFF);
                break;
            default:
                v = (uint8_t)(hash2d(x + off_x, y + off_y, seed) & 0xFF);
                break;
            }
            buf[y * linesize + x] = v;
        }
    }
}

/* ------------------------------------------------------------------ */
/* synthetic get_cost (kind syn)                                       */
/* ------------------------------------------------------------------ */

static int g_zero_x, g_zero_y, g_mod;
static uint64_t g_seed;

static uint64_t synth_cost(AVMotionEstContext *me_ctx, int x_mb, int y_mb,
                           int x_mv, int y_mv)
{
    uint64_t h;
    (void)me_ctx;
    if (x_mv == g_zero_x && y_mv == g_zero_y)
        return 0;
    h = (uint64_t)(uint32_t)x_mv * 0x9E3779B97F4A7C15ULL;
    h ^= (uint64_t)(uint32_t)y_mv * 0xC2B2AE3D27D4EB4FULL;
    h ^= (uint64_t)(uint32_t)x_mb * 0x165667B19E3779F9ULL;
    h ^= (uint64_t)(uint32_t)y_mb * 0x27D4EB2F165667C5ULL;
    h ^= g_seed;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 29;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 32;
    return 1 + h % (uint64_t)g_mod;
}

/* ------------------------------------------------------------------ */
/* case record                                                         */
/* ------------------------------------------------------------------ */

typedef struct Case {
    int kind;                   /* 0 sad, 1 syn, 2 cmp */
    int method;
    int mb_size, search_param, width, height;
    int x_min, x_max, y_min, y_max;
    int x_mb, y_mb;
    int mv_init[2];
    int pred[2];
    int p0_nb, p1_nb;
    int p0_mvs[10][2], p1_mvs[10][2];
    int ls_cur, ls_ref;
    uint64_t cur_seed, ref_seed;
    int cur_pattern, ref_pattern;
    int cur_off[2], ref_off[2];
    uint64_t cur_hash, ref_hash;
    int zero_x, zero_y, mod;
    uint64_t synth_seed;
    int cmp_mv[2];
    uint64_t cost;
    int mv[2];
} Case;

static void case_zero(Case *c)
{
    memset(c, 0, sizeof(*c));
    c->mod = 1;
}

/* Run the case through the verbatim C code; fills c->cost / c->mv.
 * Returns 0 on success, 1 on a plane-hash mismatch (gen mode only). */
static int run_case(Case *c)
{
    AVMotionEstContext me_ctx;
    uint8_t *cur = NULL, *ref = NULL;
    int mv[2];
    uint64_t cost;

    memset(&me_ctx, 0, sizeof(me_ctx));
    ff_me_init_context(&me_ctx, c->mb_size, c->search_param, c->width,
                       c->height, c->x_min, c->x_max, c->y_min, c->y_max);
    me_ctx.pred_x = c->pred[0];
    me_ctx.pred_y = c->pred[1];
    me_ctx.preds[0].nb = c->p0_nb;
    me_ctx.preds[1].nb = c->p1_nb;
    memcpy(me_ctx.preds[0].mvs, c->p0_mvs, sizeof(me_ctx.preds[0].mvs));
    memcpy(me_ctx.preds[1].mvs, c->p1_mvs, sizeof(me_ctx.preds[1].mvs));

    if (c->kind != 1) {
        size_t ncur = (size_t)c->ls_cur * c->height;
        size_t nref = (size_t)c->ls_ref * c->height;
        cur = malloc(ncur ? ncur : 1);
        ref = malloc(nref ? nref : 1);
        if (!cur || !ref) {
            free(cur);
            free(ref);
            return 1;
        }
        gen_plane(cur, c->ls_cur, c->height, c->cur_seed, c->cur_pattern,
                  c->cur_off[0], c->cur_off[1]);
        gen_plane(ref, c->ls_ref, c->height, c->ref_seed, c->ref_pattern,
                  c->ref_off[0], c->ref_off[1]);
        c->cur_hash = fnv1a(cur, ncur);
        c->ref_hash = fnv1a(ref, nref);
        me_ctx.data_cur = cur;
        me_ctx.data_ref = ref;
        me_ctx.linesize_cur = c->ls_cur;
        me_ctx.linesize_ref = c->ls_ref;
    } else {
        g_zero_x = c->zero_x;
        g_zero_y = c->zero_y;
        g_mod = c->mod;
        g_seed = c->synth_seed;
        me_ctx.get_cost = synth_cost;
    }

    mv[0] = c->mv_init[0];
    mv[1] = c->mv_init[1];

    if (c->kind == 2) {
        cost = ff_me_cmp_sad(&me_ctx, c->x_mb, c->y_mb, c->cmp_mv[0],
                             c->cmp_mv[1]);
    } else {
        switch (c->method) {
        case 0: cost = ff_me_search_esa(&me_ctx, c->x_mb, c->y_mb, mv); break;
        case 1: cost = ff_me_search_tss(&me_ctx, c->x_mb, c->y_mb, mv); break;
        case 2: cost = ff_me_search_tdls(&me_ctx, c->x_mb, c->y_mb, mv); break;
        case 3: cost = ff_me_search_ntss(&me_ctx, c->x_mb, c->y_mb, mv); break;
        case 4: cost = ff_me_search_fss(&me_ctx, c->x_mb, c->y_mb, mv); break;
        case 5: cost = ff_me_search_ds(&me_ctx, c->x_mb, c->y_mb, mv); break;
        case 6: cost = ff_me_search_hexbs(&me_ctx, c->x_mb, c->y_mb, mv); break;
        case 7: cost = ff_me_search_epzs(&me_ctx, c->x_mb, c->y_mb, mv); break;
        default: cost = ff_me_search_umh(&me_ctx, c->x_mb, c->y_mb, mv); break;
        }
    }

    c->cost = cost;
    c->mv[0] = mv[0];
    c->mv[1] = mv[1];
    free(cur);
    free(ref);
    return 0;
}

/* ------------------------------------------------------------------ */
/* record IO                                                           */
/* ------------------------------------------------------------------ */

static void print_case(const Case *c, int idx)
{
    int i;
    printf("CASE %d\n", idx);
    printf("kind %s\n", c->kind == 0 ? "sad" : c->kind == 1 ? "syn" : "cmp");
    printf("method %d\n", c->method);
    printf("mb_size %d\n", c->mb_size);
    printf("search_param %d\n", c->search_param);
    printf("width %d\n", c->width);
    printf("height %d\n", c->height);
    printf("x_min %d\n", c->x_min);
    printf("x_max %d\n", c->x_max);
    printf("y_min %d\n", c->y_min);
    printf("y_max %d\n", c->y_max);
    printf("x_mb %d\n", c->x_mb);
    printf("y_mb %d\n", c->y_mb);
    printf("mv_init %d %d\n", c->mv_init[0], c->mv_init[1]);
    printf("pred %d %d\n", c->pred[0], c->pred[1]);
    printf("p0_nb %d\n", c->p0_nb);
    printf("p0_mvs");
    for (i = 0; i < 10; i++)
        printf(" %d %d", c->p0_mvs[i][0], c->p0_mvs[i][1]);
    printf("\n");
    printf("p1_nb %d\n", c->p1_nb);
    printf("p1_mvs");
    for (i = 0; i < 10; i++)
        printf(" %d %d", c->p1_mvs[i][0], c->p1_mvs[i][1]);
    printf("\n");
    printf("linesize_cur %d\n", c->ls_cur);
    printf("linesize_ref %d\n", c->ls_ref);
    printf("cur_seed %llu\n", (unsigned long long)c->cur_seed);
    printf("cur_pattern %d\n", c->cur_pattern);
    printf("cur_off %d %d\n", c->cur_off[0], c->cur_off[1]);
    printf("cur_hash 0x%016llx\n", (unsigned long long)c->cur_hash);
    printf("ref_seed %llu\n", (unsigned long long)c->ref_seed);
    printf("ref_pattern %d\n", c->ref_pattern);
    printf("ref_off %d %d\n", c->ref_off[0], c->ref_off[1]);
    printf("ref_hash 0x%016llx\n", (unsigned long long)c->ref_hash);
    printf("synth %d %d %d %llu\n", c->zero_x, c->zero_y, c->mod,
           (unsigned long long)c->synth_seed);
    printf("cmp_mv %d %d\n", c->cmp_mv[0], c->cmp_mv[1]);
    printf("cost 0x%016llx\n", (unsigned long long)c->cost);
    printf("mv %d %d\n", c->mv[0], c->mv[1]);
    printf("END\n");
}

/* ------------------------------------------------------------------ */
/* case matrix (gen mode)                                              */
/* ------------------------------------------------------------------ */

static int g_idx;

static void emit(Case *c)
{
    run_case(c);
    print_case(c, g_idx++);
}

/* Fill a search case with sane defaults. */
static void search_case(Case *c, int kind, int method)
{
    case_zero(c);
    c->kind = kind;
    c->method = method;
    c->mb_size = 16;
    c->search_param = 16;
    c->width = 64;
    c->height = 64;
    c->x_min = 0;
    c->x_max = 48;
    c->y_min = 0;
    c->y_max = 48;
    c->x_mb = 16;
    c->y_mb = 16;
    c->mv_init[0] = 16;
    c->mv_init[1] = 16;
    c->ls_cur = 64;
    c->ls_ref = 64;
    c->cur_seed = 0x123456789abcdefULL;
    c->cur_pattern = 0;
    c->ref_seed = 0xfedcba987654321ULL;
    c->ref_pattern = 0;
}

static void set_preds(Case *c, int p0_nb, const int p0[10][2], int p1_nb,
                      const int p1[10][2])
{
    int i;
    c->p0_nb = p0_nb;
    c->p1_nb = p1_nb;
    for (i = 0; i < 10; i++) {
        c->p0_mvs[i][0] = p0[i][0];
        c->p0_mvs[i][1] = p0[i][1];
        c->p1_mvs[i][0] = p1[i][0];
        c->p1_mvs[i][1] = p1[i][1];
    }
}

/* ------------------------------------------------------------------ */
/* gen                                                                 */
/* ------------------------------------------------------------------ */

static void gen_cmp(void)
{
    static const int mbsizes[] = { 1, 2, 4, 8, 16 };
    static const int pats[] = { 0, 1, 2, 3, 4, 5 };
    int mi, pi;
    for (mi = 0; mi < 5; mi++) {
        for (pi = 0; pi < 6; pi++) {
            Case c;
            int mb = mbsizes[mi];
            int pat = pats[pi];
            int ls = 16 + 8 * mi;      /* 16,24,32,40,48 */
            int h = 16 + 8 * mi;
            case_zero(&c);
            c.kind = 2;
            c.mb_size = mb;
            c.width = ls;
            c.height = h;
            c.x_min = 0;
            c.x_max = ls - mb;
            c.y_min = 0;
            c.y_max = h - mb;
            c.x_mb = (ls - mb) / 2;
            c.y_mb = (h - mb) / 2;
            c.ls_cur = ls;
            c.ls_ref = ls;
            c.cur_seed = 0x1111111111111111ULL + mi;
            c.cur_pattern = pat;
            c.ref_seed = 0x2222222222222222ULL + pi;
            c.ref_pattern = pat;
            c.cmp_mv[0] = c.x_mb + (mi - 2);
            c.cmp_mv[1] = c.y_mb + (pi - 2);
            emit(&c);
        }
    }
    /* identical planes -> sad 0; shifted hash2d planes; linesize > width */
    {
        Case c;
        case_zero(&c);
        c.kind = 2;
        c.mb_size = 8;
        c.width = 40; c.height = 40;
        c.x_min = 0; c.x_max = 32; c.y_min = 0; c.y_max = 32;
        c.x_mb = 8; c.y_mb = 8;
        c.ls_cur = 48; c.ls_ref = 48;   /* linesize > width (padding) */
        c.cur_seed = 0xabcdef0123456789ULL;
        c.cur_pattern = 5;
        c.cur_off[0] = 0; c.cur_off[1] = 0;
        c.ref_seed = 0xabcdef0123456789ULL;
        c.ref_pattern = 5;
        c.ref_off[0] = 3; c.ref_off[1] = 2;
        c.cmp_mv[0] = 11; c.cmp_mv[1] = 10;
        emit(&c);

        case_zero(&c);
        c.kind = 2;
        c.mb_size = 16;
        c.width = 64; c.height = 64;
        c.x_min = 0; c.x_max = 48; c.y_min = 0; c.y_max = 48;
        c.x_mb = 16; c.y_mb = 16;
        c.ls_cur = 64; c.ls_ref = 64;
        c.cur_seed = 0x9999999999999999ULL;
        c.cur_pattern = 0;
        c.ref_seed = 0x9999999999999999ULL;
        c.ref_pattern = 0;              /* identical planes -> sad 0 */
        c.cmp_mv[0] = 16; c.cmp_mv[1] = 16;
        emit(&c);

        /* mb_size 16 at the very corner, mv at the opposite corner */
        case_zero(&c);
        c.kind = 2;
        c.mb_size = 16;
        c.width = 64; c.height = 64;
        c.x_min = 0; c.x_max = 48; c.y_min = 0; c.y_max = 48;
        c.x_mb = 0; c.y_mb = 0;
        c.ls_cur = 64; c.ls_ref = 64;
        c.cur_seed = 0x1234; c.cur_pattern = 2;
        c.ref_seed = 0x5678; c.ref_pattern = 3;
        c.cmp_mv[0] = 48; c.cmp_mv[1] = 48;
        emit(&c);
    }
}

static void gen_sad(void)
{
    static const int sps[] = { 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63 };
    static const int pats[][2] = {
        { 0, 0 }, { 0, 0 }, { 1, 1 }, { 2, 2 }, { 3, 3 }, { 4, 4 },
        { 5, 5 }, { 0, 4 }, { 4, 0 }, { 2, 0 }, { 0, 2 }, { 5, 5 },
    };
    int method, si, pi;
    for (method = 0; method < 9; method++) {
        for (si = 0; si < 13; si++) {
            for (pi = 0; pi < 12; pi += 3) {
                Case c;
                int sp = sps[si];
                search_case(&c, 0, method);
                c.search_param = sp;
                c.cur_pattern = pats[pi][0];
                c.ref_pattern = pats[pi][1];
                c.cur_seed = 0x1000 + method * 100 + si * 10 + pi;
                c.ref_seed = 0x2000 + method * 100 + si * 10 + pi;
                emit(&c);
            }
        }
        /* shifted hash2d pair: ref(x,y) == cur(x+2, y+1) */
        {
            Case c;
            search_case(&c, 0, method);
            c.cur_pattern = 5;
            c.ref_pattern = 5;
            c.cur_off[0] = 0; c.cur_off[1] = 0;
            c.ref_off[0] = 2; c.ref_off[1] = 1;
            c.cur_seed = c.ref_seed = 0x7777;
            c.search_param = 9;
            emit(&c);
        }
        /* boundary / edge variants per method */
        {
            Case c;
            /* x_mb/y_mb at 0 */
            search_case(&c, 0, method);
            c.x_mb = 0; c.y_mb = 0; c.mv_init[0] = 0; c.mv_init[1] = 0;
            c.search_param = 7;
            emit(&c);
            /* x_mb/y_mb at max */
            search_case(&c, 0, method);
            c.x_mb = 48; c.y_mb = 48; c.mv_init[0] = 48; c.mv_init[1] = 48;
            c.search_param = 7;
            emit(&c);
            /* tight bounds around x_mb */
            search_case(&c, 0, method);
            c.x_min = 14; c.x_max = 18; c.y_min = 14; c.y_max = 18;
            c.search_param = 32;
            emit(&c);
            /* empty range (x_min > x_max) */
            search_case(&c, 0, method);
            c.x_min = 20; c.x_max = 10; c.y_min = 20; c.y_max = 10;
            emit(&c);
            /* single-point range */
            search_case(&c, 0, method);
            c.x_min = 16; c.x_max = 16; c.y_min = 16; c.y_max = 16;
            emit(&c);
            /* mb_size 4 and 8 */
            search_case(&c, 0, method);
            c.mb_size = 4; c.search_param = 5;
            c.x_max = 60; c.y_max = 60;
            emit(&c);
            search_case(&c, 0, method);
            c.mb_size = 8; c.search_param = 9;
            c.x_max = 56; c.y_max = 56;
            emit(&c);
            /* mv_init far from x_mb (esa/epzs/umh must keep it on miss) */
            search_case(&c, 0, method);
            c.mv_init[0] = 0; c.mv_init[1] = 0;
            c.search_param = 3;
            emit(&c);
            /* identical planes -> initial sad 0 -> early return */
            search_case(&c, 0, method);
            c.cur_seed = c.ref_seed = 0x4242424242424242ULL;
            c.cur_pattern = c.ref_pattern = 0;
            emit(&c);
            /* constant planes */
            search_case(&c, 0, method);
            c.cur_pattern = c.ref_pattern = 4;
            c.cur_seed = 0xAB; c.ref_seed = 0xAB;
            emit(&c);
        }
    }
    /* epzs / umh predictor variants */
    {
        static const int p0s[][10][2] = {
            { {0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0} },
            { {0,0},{4,0},{-4,0},{0,4},{0,-4},{0,0},{0,0},{0,0},{0,0},{0,0} },
            { {0,0},{16,16},{-16,-16},{1000,1000},{-1000,-1000},{0,0},{0,0},{0,0},{0,0},{0,0} },
            { {0,0},{1,0},{0,1},{-1,0},{0,-1},{1,1},{-1,-1},{1,-1},{-1,1},{0,0} },
            { {0,0},{48,48},{0,48},{48,0},{-48,-48},{24,24},{-24,-24},{0,0},{0,0},{0,0} },
        };
        static const int p1s[][10][2] = {
            { {0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0} },
            { {0,0},{8,0},{0,8},{-8,0},{0,-8},{16,16},{-16,-16},{0,0},{0,0},{0,0} },
            { {0,0},{2,2},{-2,-2},{1000,-1000},{-1000,1000},{0,0},{0,0},{0,0},{0,0},{0,0} },
        };
        int method, pi, qi;
        for (method = 7; method < 9; method++) {
            for (pi = 0; pi < 5; pi++) {
                for (qi = 0; qi < 3; qi++) {
                    Case c;
                    search_case(&c, 0, method);
                    set_preds(&c, pi + 1, p0s[pi], qi + 1, p1s[qi]);
                    c.pred[0] = (pi % 2) ? 4 : -4;
                    c.pred[1] = (qi % 2) ? 4 : -4;
                    c.search_param = 16;
                    emit(&c);
                }
            }
            /* pred_x/pred_y out of range */
            {
                Case c;
                search_case(&c, 0, method);
                set_preds(&c, 2, p0s[1], 2, p1s[1]);
                c.pred[0] = 1000; c.pred[1] = -1000;
                emit(&c);
            }
            /* umh/epzs with all predictors filtered (cost_min stays MAX) */
            {
                Case c;
                search_case(&c, 0, method);
                set_preds(&c, 3, p0s[2], 3, p1s[2]);
                c.x_min = 16; c.x_max = 16; c.y_min = 16; c.y_max = 16;
                c.pred[0] = 0; c.pred[1] = 0;
                c.mv_init[0] = 16; c.mv_init[1] = 16;
                emit(&c);
            }
        }
    }
}

static void gen_syn(void)
{
    static const int sps[] = { 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 100, 1000 };
    static const int mods[] = { 1, 2, 3, 100, 1000, 1000000 };
    int method, si, mi;
    for (method = 0; method < 9; method++) {
        /* zero target at the initial position -> early return */
        {
            Case c;
            search_case(&c, 1, method);
            c.zero_x = 16; c.zero_y = 16; c.mod = 1000; c.synth_seed = 1;
            emit(&c);
        }
        /* zero target one step away -> unit-step refinement paths */
        {
            Case c;
            search_case(&c, 1, method);
            c.zero_x = 17; c.zero_y = 16; c.mod = 1000; c.synth_seed = 2;
            c.search_param = 8;
            emit(&c);
        }
        /* zero target a few steps away */
        {
            Case c;
            search_case(&c, 1, method);
            c.zero_x = 20; c.zero_y = 18; c.mod = 1000; c.synth_seed = 3;
            c.search_param = 16;
            emit(&c);
        }
        /* zero target out of range -> never hit */
        {
            Case c;
            search_case(&c, 1, method);
            c.zero_x = 1000; c.zero_y = 1000; c.mod = 1000; c.synth_seed = 4;
            emit(&c);
        }
        for (si = 0; si < 15; si++) {
            for (mi = 0; mi < 6; mi += 2) {
                Case c;
                search_case(&c, 1, method);
                c.search_param = sps[si];
                c.mod = mods[mi];
                c.zero_x = 16 + (si % 5) - 2;
                c.zero_y = 16 + (si % 3) - 1;
                c.synth_seed = 0x100 + method * 100 + si * 6 + mi;
                emit(&c);
            }
        }
        /* tight / empty / single-point bounds */
        {
            Case c;
            search_case(&c, 1, method);
            c.x_min = 14; c.x_max = 18; c.y_min = 14; c.y_max = 18;
            c.search_param = 32; c.mod = 100; c.zero_x = 16; c.zero_y = 16;
            c.synth_seed = 0xAA;
            emit(&c);
        }
        {
            Case c;
            search_case(&c, 1, method);
            c.x_min = 20; c.x_max = 10; c.y_min = 20; c.y_max = 10;
            c.mod = 100; c.zero_x = 16; c.zero_y = 16; c.synth_seed = 0xBB;
            emit(&c);
        }
        {
            Case c;
            search_case(&c, 1, method);
            c.x_min = 16; c.x_max = 16; c.y_min = 16; c.y_max = 16;
            c.mod = 100; c.zero_x = 16; c.zero_y = 16; c.synth_seed = 0xCC;
            emit(&c);
        }
        /* mv_init far from x_mb */
        {
            Case c;
            search_case(&c, 1, method);
            c.mv_init[0] = 0; c.mv_init[1] = 0;
            c.mod = 100; c.zero_x = 1000; c.zero_y = 1000; c.synth_seed = 0xDD;
            c.search_param = 5;
            emit(&c);
        }
        /* negative search_param */
        {
            Case c;
            search_case(&c, 1, method);
            c.search_param = -1; c.mod = 100; c.zero_x = 16; c.zero_y = 16;
            c.synth_seed = 0xEE;
            emit(&c);
        }
        {
            Case c;
            search_case(&c, 1, method);
            c.search_param = -2; c.mod = 100; c.zero_x = 16; c.zero_y = 16;
            c.synth_seed = 0xEF;
            emit(&c);
        }
        /* search_param INT_MAX: tss/tdls/ntss/fss/esa/ds/hexbs/epzs
         * terminate (ROUNDED_DIV wraps step negative); umh would loop
         * forever in C (d += 2 past INT_MAX) so it is excluded. */
        if (method != 8) {
            Case c;
            search_case(&c, 1, method);
            c.search_param = 0x7fffffff; c.mod = 100;
            c.zero_x = 16; c.zero_y = 16; c.synth_seed = 0xF0;
            emit(&c);
        }
    }
    /* epzs / umh predictor variants with synth cost */
    {
        static const int p0s[][10][2] = {
            { {0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0} },
            { {0,0},{4,0},{-4,0},{0,4},{0,-4},{0,0},{0,0},{0,0},{0,0},{0,0} },
            { {0,0},{16,16},{-16,-16},{1000,1000},{-1000,-1000},{0,0},{0,0},{0,0},{0,0},{0,0} },
            { {0,0},{1,0},{0,1},{-1,0},{0,-1},{1,1},{-1,-1},{1,-1},{-1,1},{0,0} },
        };
        int method, pi;
        for (method = 7; method < 9; method++) {
            for (pi = 0; pi < 4; pi++) {
                Case c;
                search_case(&c, 1, method);
                set_preds(&c, pi + 1, p0s[pi], pi + 1, p0s[pi]);
                c.pred[0] = (pi % 2) ? 4 : -4;
                c.pred[1] = (pi % 2) ? -4 : 4;
                c.mod = 1000; c.zero_x = 16; c.zero_y = 16; c.synth_seed = 0x100 + pi;
                emit(&c);
            }
            /* all predictors filtered -> cost_min stays UINT64_MAX */
            {
                Case c;
                search_case(&c, 1, method);
                set_preds(&c, 3, p0s[2], 3, p0s[2]);
                c.x_min = 16; c.x_max = 16; c.y_min = 16; c.y_max = 16;
                c.pred[0] = 0; c.pred[1] = 0;
                c.mv_init[0] = 16; c.mv_init[1] = 16;
                c.mod = 1000; c.zero_x = 1000; c.zero_y = 1000; c.synth_seed = 0x200;
                emit(&c);
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* verify                                                              */
/* ------------------------------------------------------------------ */

static int parse_int(const char *s) { return (int)strtol(s, NULL, 10); }
static uint64_t parse_u64(const char *s) { return strtoull(s, NULL, 0); }

static int verify(const char *path)
{
    FILE *f = fopen(path, "r");
    char line[4096];
    Case c;
    int idx = -1, n = 0, bad = 0;
    int have_case = 0;

    if (!f) {
        perror(path);
        return 2;
    }
    case_zero(&c);
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        char *key;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\n' || *p == '\r' || *p == '\0' || *p == '#')
            continue;
        key = p;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r')
            p++;
        if (*p) *p++ = '\0';
        while (*p == ' ' || *p == '\t') p++;
        {
            char *end = p + strlen(p);
            while (end > p && (end[-1] == '\n' || end[-1] == '\r'))
                *--end = '\0';
        }
        if (!strcmp(key, "VER")) {
            printf("VER %s\n", p);
            continue;
        } else if (!strcmp(key, "CASE")) {
            if (have_case) {
                fprintf(stderr, "CASE %d: missing END\n", idx);
                bad++;
            }
            idx = parse_int(p);
            case_zero(&c);
            have_case = 1;
        } else if (!strcmp(key, "END")) {
            if (!have_case) {
                fprintf(stderr, "END without CASE\n");
                bad++;
                continue;
            }
            uint64_t want_cost = c.cost;
            int want_mv0 = c.mv[0], want_mv1 = c.mv[1];
            uint64_t want_ch = c.cur_hash, want_rh = c.ref_hash;
            int rc;
            rc = run_case(&c);
            if (rc) {
                fprintf(stderr, "CASE %d: run_case failed\n", idx);
                bad++;
            } else {
                if (c.cost != want_cost || c.mv[0] != want_mv0 ||
                    c.mv[1] != want_mv1) {
                    fprintf(stderr,
                            "CASE %d: mismatch cost %016llx!=%016llx mv %d,%d!=%d,%d\n",
                            idx, (unsigned long long)c.cost,
                            (unsigned long long)want_cost, c.mv[0], c.mv[1],
                            want_mv0, want_mv1);
                    bad++;
                }
                if (c.kind != 1 && (c.cur_hash != want_ch || c.ref_hash != want_rh)) {
                    fprintf(stderr, "CASE %d: plane hash mismatch\n", idx);
                    bad++;
                }
            }
            print_case(&c, idx);
            n++;
            have_case = 0;
        } else if (!strcmp(key, "kind")) {
            c.kind = !strcmp(p, "sad") ? 0 : !strcmp(p, "syn") ? 1 : 2;
        } else if (!strcmp(key, "method")) {
            c.method = parse_int(p);
        } else if (!strcmp(key, "mb_size")) {
            c.mb_size = parse_int(p);
        } else if (!strcmp(key, "search_param")) {
            c.search_param = parse_int(p);
        } else if (!strcmp(key, "width")) {
            c.width = parse_int(p);
        } else if (!strcmp(key, "height")) {
            c.height = parse_int(p);
        } else if (!strcmp(key, "x_min")) {
            c.x_min = parse_int(p);
        } else if (!strcmp(key, "x_max")) {
            c.x_max = parse_int(p);
        } else if (!strcmp(key, "y_min")) {
            c.y_min = parse_int(p);
        } else if (!strcmp(key, "y_max")) {
            c.y_max = parse_int(p);
        } else if (!strcmp(key, "x_mb")) {
            c.x_mb = parse_int(p);
        } else if (!strcmp(key, "y_mb")) {
            c.y_mb = parse_int(p);
        } else if (!strcmp(key, "mv_init")) {
            c.mv_init[0] = parse_int(strtok(p, " "));
            c.mv_init[1] = parse_int(strtok(NULL, " "));
        } else if (!strcmp(key, "pred")) {
            c.pred[0] = parse_int(strtok(p, " "));
            c.pred[1] = parse_int(strtok(NULL, " "));
        } else if (!strcmp(key, "p0_nb")) {
            c.p0_nb = parse_int(p);
        } else if (!strcmp(key, "p0_mvs")) {
            int i;
            for (i = 0; i < 10; i++) {
                c.p0_mvs[i][0] = parse_int(strtok(i ? NULL : p, " "));
                c.p0_mvs[i][1] = parse_int(strtok(NULL, " "));
            }
        } else if (!strcmp(key, "p1_nb")) {
            c.p1_nb = parse_int(p);
        } else if (!strcmp(key, "p1_mvs")) {
            int i;
            for (i = 0; i < 10; i++) {
                c.p1_mvs[i][0] = parse_int(strtok(i ? NULL : p, " "));
                c.p1_mvs[i][1] = parse_int(strtok(NULL, " "));
            }
        } else if (!strcmp(key, "linesize_cur")) {
            c.ls_cur = parse_int(p);
        } else if (!strcmp(key, "linesize_ref")) {
            c.ls_ref = parse_int(p);
        } else if (!strcmp(key, "cur_seed")) {
            c.cur_seed = parse_u64(p);
        } else if (!strcmp(key, "cur_pattern")) {
            c.cur_pattern = parse_int(p);
        } else if (!strcmp(key, "cur_off")) {
            c.cur_off[0] = parse_int(strtok(p, " "));
            c.cur_off[1] = parse_int(strtok(NULL, " "));
        } else if (!strcmp(key, "cur_hash")) {
            c.cur_hash = parse_u64(p);
        } else if (!strcmp(key, "ref_seed")) {
            c.ref_seed = parse_u64(p);
        } else if (!strcmp(key, "ref_pattern")) {
            c.ref_pattern = parse_int(p);
        } else if (!strcmp(key, "ref_off")) {
            c.ref_off[0] = parse_int(strtok(p, " "));
            c.ref_off[1] = parse_int(strtok(NULL, " "));
        } else if (!strcmp(key, "ref_hash")) {
            c.ref_hash = parse_u64(p);
        } else if (!strcmp(key, "synth")) {
            c.zero_x = parse_int(strtok(p, " "));
            c.zero_y = parse_int(strtok(NULL, " "));
            c.mod = parse_int(strtok(NULL, " "));
            c.synth_seed = parse_u64(strtok(NULL, " "));
        } else if (!strcmp(key, "cmp_mv")) {
            c.cmp_mv[0] = parse_int(strtok(p, " "));
            c.cmp_mv[1] = parse_int(strtok(NULL, " "));
        } else if (!strcmp(key, "cost")) {
            c.cost = parse_u64(p);
        } else if (!strcmp(key, "mv")) {
            c.mv[0] = parse_int(strtok(p, " "));
            c.mv[1] = parse_int(strtok(NULL, " "));
        } else {
            fprintf(stderr, "unknown key %s\n", key);
            bad++;
        }
    }
    fclose(f);
    if (bad) {
        fprintf(stderr, "VERIFY FAILED: %d bad records out of %d\n", bad, n);
        return 1;
    }
    fprintf(stderr, "VERIFY OK: %d records\n", n);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 3 && !strcmp(argv[1], "verify"))
        return verify(argv[2]);
    if (argc >= 2 && !strcmp(argv[1], "gen")) {
        printf("VER 9.1\n");
        g_idx = 0;
        gen_cmp();
        gen_sad();
        gen_syn();
        return 0;
    }
    fprintf(stderr, "usage: %s gen | verify <fixture>\n", argv[0]);
    return 2;
}
