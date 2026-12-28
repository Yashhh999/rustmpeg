/*
 * Oracle harness for libavcodec/rv60dsp.c (FFmpeg release/9.1).
 *
 * Compiles the VERBATIM upstream sources:
 *     src/libavcodec/rv60dsp.c   (git blob a891c0d09281cb4ccf848c6e4346b6750bfb3a95)
 *     src/libavcodec/rv60dsp.h   (git blob 99448517b6630208611b1a91af4f0a8479919c12)
 * with only libavutil/common.h stubbed (av_clip_uint8_c / av_clip_intp2_c
 * verbatim bodies).  Built with:
 *
 *     gcc -O2 -fwrapv -I stub -I src -o harness harness.c
 *
 * Modes:
 *     ./harness        -> 2217 digest lines (FNV-1a 64 of input block,
 *                         input dst and output dst, whole 1024-byte buffer)
 *     ./harness raw    -> 9 raw hex lines (full block / dst_in / dst_out)
 *     ./harness kat    -> small known-answer lines for the in-crate tests
 *
 * The Rust test mirrors the LCG / pattern / fill / case-order exactly and
 * compares every line.  Because each digest line carries the FNV of the
 * INPUTS as well as the output, a divergence of the Rust mirror is caught
 * on every single case, not only on the raw fixtures.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavcodec/rv60dsp.c"

#define DST_SIZE 1024
#define MAX_COEF 256

/* ------------------------------------------------------------------ */
/* deterministic generators (mirrored in the Rust test)                */
/* ------------------------------------------------------------------ */

static uint32_t lcg_state;

static uint32_t lcg_next(void)
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state;
}

static void fill_u8(uint8_t *p, size_t n, uint32_t seed)
{
    lcg_state = seed;
    for (size_t i = 0; i < n; i++)
        p[i] = (uint8_t)(lcg_next() >> 24);
}

static void fill_i16(int16_t *p, size_t n, uint32_t seed)
{
    lcg_state = seed;
    for (size_t i = 0; i < n; i++)
        p[i] = (int16_t)(uint16_t)(lcg_next() & 0xFFFFu);
}

static uint64_t fnv1a(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void hex(char *out, const void *p, size_t n)
{
    static const char dig[] = "0123456789abcdef";
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) {
        out[2 * i + 0] = dig[b[i] >> 4];
        out[2 * i + 1] = dig[b[i] & 15];
    }
    out[2 * n] = 0;
}

/* ------------------------------------------------------------------ */
/* case battery                                                        */
/* ------------------------------------------------------------------ */

typedef struct Kind {
    int n;
    const char *name;
} Kind;

static const Kind KINDS[3] = {
    { 4, "idct4x4" },
    { 8, "idct8x8" },
    { 16, "idct16x16" },
};

/* pattern ids: 0 zero, 1 all-MIN, 2 all-MAX, 3..3+ncoef-1 single nonzero
 * (i16::MAX at i), then checkerboard, ramp, lcg1, dc_max, dc_min, alt1,
 * lcg2.  npat = ncoef + 10. */
static int npat_of(int ncoef) { return ncoef + 10; }

#define BP_CHECKER(nc) ((nc) + 3)
#define BP_RAMP(nc)    ((nc) + 4)
#define BP_LCG1(nc)    ((nc) + 5)
#define BP_DCMAX(nc)   ((nc) + 6)
#define BP_DCMIN(nc)   ((nc) + 7)
#define BP_ALT1(nc)    ((nc) + 8)
#define BP_LCG2(nc)    ((nc) + 9)

static void make_block(int16_t *blk, int ncoef, int bp)
{
    int i;
    switch (bp) {
    case 0:
        memset(blk, 0, ncoef * sizeof(int16_t));
        break;
    case 1:
        for (i = 0; i < ncoef; i++) blk[i] = INT16_MIN;
        break;
    case 2:
        for (i = 0; i < ncoef; i++) blk[i] = INT16_MAX;
        break;
    default:
        if (bp >= 3 && bp < 3 + ncoef) {
            memset(blk, 0, ncoef * sizeof(int16_t));
            blk[bp - 3] = INT16_MAX;
        } else if (bp == BP_CHECKER(ncoef)) {
            for (i = 0; i < ncoef; i++) blk[i] = (i & 1) ? INT16_MIN : INT16_MAX;
        } else if (bp == BP_RAMP(ncoef)) {
            for (i = 0; i < ncoef; i++) blk[i] = (int16_t)(i * 257);
        } else if (bp == BP_LCG1(ncoef)) {
            fill_i16(blk, ncoef, 0x12345678u);
        } else if (bp == BP_DCMAX(ncoef)) {
            memset(blk, 0, ncoef * sizeof(int16_t));
            blk[0] = INT16_MAX;
        } else if (bp == BP_DCMIN(ncoef)) {
            memset(blk, 0, ncoef * sizeof(int16_t));
            blk[0] = INT16_MIN;
        } else if (bp == BP_ALT1(ncoef)) {
            for (i = 0; i < ncoef; i++) blk[i] = (i & 1) ? -1 : 1;
        } else if (bp == BP_LCG2(ncoef)) {
            fill_i16(blk, ncoef, 0xDEADBEEFu);
        } else {
            fprintf(stderr, "bad bp %d\n", bp);
            abort();
        }
        break;
    }
}

/* stride candidates {1,2,3,n-1,n,n+1,2n,2n+1,64,65}, dedup, order kept */
static int make_strides(int n, int *out)
{
    static const int base[10] = { 1, 2, 3, 0, 0, 0, 0, 0, 64, 65 };
    int cand[10];
    int ns = 0, i, j;
    cand[0] = 1; cand[1] = 2; cand[2] = 3;
    cand[3] = n - 1; cand[4] = n; cand[5] = n + 1;
    cand[6] = 2 * n; cand[7] = 2 * n + 1; cand[8] = 64; cand[9] = 65;
    (void)base;
    for (i = 0; i < 10; i++) {
        if (cand[i] < 1) continue;
        for (j = 0; j < ns; j++)
            if (out[j] == cand[i]) break;
        if (j == ns) out[ns++] = cand[i];
    }
    return ns;
}

/* the 12 representative patterns of phase B */
static void bset_of(int ncoef, int *out)
{
    out[0]  = 0;
    out[1]  = 1;
    out[2]  = 2;
    out[3]  = 3;
    out[4]  = 3 + ncoef - 1;
    out[5]  = BP_CHECKER(ncoef);
    out[6]  = BP_RAMP(ncoef);
    out[7]  = BP_LCG1(ncoef);
    out[8]  = BP_DCMAX(ncoef);
    out[9]  = BP_DCMIN(ncoef);
    out[10] = BP_ALT1(ncoef);
    out[11] = BP_LCG2(ncoef);
}

static void make_dst(uint8_t *dst, int pf)
{
    int i;
    switch (pf) {
    case 0: memset(dst, 0x00, DST_SIZE); break;
    case 1: memset(dst, 0xFF, DST_SIZE); break;
    case 2: memset(dst, 0xA5, DST_SIZE); break;
    case 3: fill_u8(dst, DST_SIZE, 0x9ABCDEF0u); break;
    case 4:
        for (i = 0; i < DST_SIZE; i++) dst[i] = (uint8_t)(i * 37 + 11);
        break;
    default: abort();
    }
}

static void run_one(const Kind *k, int stride, int bp, int pf,
                    int has_dc, int dc, int raw, int *seq)
{
    int ncoef = k->n * k->n;
    int16_t block[MAX_COEF];
    int16_t block_in[MAX_COEF];
    uint8_t dst[DST_SIZE], dst_in[DST_SIZE];

    if (has_dc) {
        memset(block, 0, ncoef * sizeof(int16_t));
        block[0] = (int16_t)dc;
    } else {
        make_block(block, ncoef, bp);
    }
    memcpy(block_in, block, sizeof(block));
    make_dst(dst, pf);
    memcpy(dst_in, dst, sizeof(dst));

    switch (k->n) {
    case 4:  ff_rv60_idct4x4_add(block, dst, stride);  break;
    case 8:  ff_rv60_idct8x8_add(block, dst, stride);  break;
    case 16: ff_rv60_idct16x16_add(block, dst, stride); break;
    default: abort();
    }

    if (raw) {
        /* ncoef * 2 bytes -> 2 hex chars per byte (+ NUL) */
        char hb[MAX_COEF * 4 + 1];
        char hd[DST_SIZE * 2 + 1];
        char ho[DST_SIZE * 2 + 1];
        hex(hb, block_in, ncoef * 2);
        hex(hd, dst_in, DST_SIZE);
        hex(ho, dst, DST_SIZE);
        if (has_dc)
            printf("raw %s s=%d dc=%d pf=%d blk=%s dst_in=%s dst_out=%s\n",
                   k->name, stride, dc, pf, hb, hd, ho);
        else
            printf("raw %s s=%d bp=%d pf=%d blk=%s dst_in=%s dst_out=%s\n",
                   k->name, stride, bp, pf, hb, hd, ho);
    } else if (has_dc) {
        printf("%s %d s=%d dc=%d pf=%d blk=%016llx din=%016llx fnv=%016llx\n",
               k->name, (*seq)++, stride, dc, pf,
               (unsigned long long)fnv1a(block_in, ncoef * 2),
               (unsigned long long)fnv1a(dst_in, DST_SIZE),
               (unsigned long long)fnv1a(dst, DST_SIZE));
    } else {
        printf("%s %d s=%d bp=%d pf=%d blk=%016llx din=%016llx fnv=%016llx\n",
               k->name, (*seq)++, stride, bp, pf,
               (unsigned long long)fnv1a(block_in, ncoef * 2),
               (unsigned long long)fnv1a(dst_in, DST_SIZE),
               (unsigned long long)fnv1a(dst, DST_SIZE));
    }
}

static void run_all(void)
{
    int seq = 0;
    for (int ki = 0; ki < 3; ki++) {
        const Kind *k = &KINDS[ki];
        int ncoef = k->n * k->n;
        int npat = npat_of(ncoef);
        int strides[16];
        int ns = make_strides(k->n, strides);
        int bset[12];
        bset_of(ncoef, bset);

        /* phase A: natural stride, every pattern x every fill */
        for (int bp = 0; bp < npat; bp++)
            for (int pf = 0; pf < 5; pf++)
                run_one(k, k->n, bp, pf, 0, 0, 0, &seq);

        /* phase B: every stride x representative patterns, fill = lcg */
        for (int si = 0; si < ns; si++)
            for (int bi = 0; bi < 12; bi++)
                run_one(k, strides[si], bset[bi], 3, 0, 0, 0, &seq);

        /* phase C: wide stride, lcg block, every fill */
        for (int pf = 0; pf < 5; pf++)
            run_one(k, 2 * k->n + 1, BP_LCG1(ncoef), pf, 0, 0, 0, &seq);

        /* phase D: DC sweep, stride n+1, fill 0xA5 */
        {
            static const int dcs[8] = { 0, 1, -1, 32767, -32768, 1000, -1000, 16384 };
            for (int di = 0; di < 8; di++)
                run_one(k, k->n + 1, 0, 2, 1, dcs[di], 0, &seq);
        }
    }
}

static void run_raw(void)
{
    int seq = 0;
    /* 4x4: lcg block @ stride 17; all-MAX @ stride 4; DC @ stride 1 */
    run_one(&KINDS[0], 17, BP_LCG1(16), 3, 0, 0, 1, &seq);
    run_one(&KINDS[0], 4, 2, 1, 0, 0, 1, &seq);
    run_one(&KINDS[0], 1, 0, 2, 1, 1000, 1, &seq);
    /* 8x8: lcg2 @ stride 33; checkerboard @ stride 8; single[63] @ stride 2 */
    run_one(&KINDS[1], 33, BP_LCG2(64), 3, 0, 0, 1, &seq);
    run_one(&KINDS[1], 8, BP_CHECKER(64), 0, 0, 0, 1, &seq);
    run_one(&KINDS[1], 2, 3 + 63, 4, 0, 0, 1, &seq);
    /* 16x16: lcg @ stride 65; all-MIN @ stride 16; single[255] @ stride 3 */
    run_one(&KINDS[2], 65, BP_LCG1(256), 3, 0, 0, 1, &seq);
    run_one(&KINDS[2], 16, 1, 1, 0, 0, 1, &seq);
    run_one(&KINDS[2], 3, 3 + 255, 0, 0, 0, 1, &seq);
}

/* small known-answer cases for the in-crate unit tests */
static void run_kat(void)
{
    int16_t block[MAX_COEF];
    uint8_t dst[DST_SIZE];
    char hb[MAX_COEF * 4 + 1], hd[DST_SIZE * 2 + 1];

    /* 4x4 DC-only: block[0]=1000, dst 0xA5, stride 4 */
    memset(block, 0, sizeof(block));
    block[0] = 1000;
    memset(dst, 0xA5, DST_SIZE);
    ff_rv60_idct4x4_add(block, dst, 4);
    hex(hb, block, 32);
    hex(hd, dst, 16);
    printf("kat4 blk=%s dst=%s\n", hb, hd);

    /* 4x4 zero block, dst 0x00, stride 4 */
    memset(block, 0, sizeof(block));
    memset(dst, 0x00, DST_SIZE);
    ff_rv60_idct4x4_add(block, dst, 4);
    hex(hd, dst, 16);
    printf("kat4z dst=%s\n", hd);

    /* 8x8 DC-only: block[0]=-32768, dst 0x00, stride 8 */
    memset(block, 0, sizeof(block));
    block[0] = -32768;
    memset(dst, 0x00, DST_SIZE);
    ff_rv60_idct8x8_add(block, dst, 8);
    hex(hd, dst, 64);
    printf("kat8 dst=%s\n", hd);

    /* 16x16 DC-only: block[0]=32767, dst 0xFF, stride 16 */
    memset(block, 0, sizeof(block));
    block[0] = 32767;
    memset(dst, 0xFF, DST_SIZE);
    ff_rv60_idct16x16_add(block, dst, 16);
    hex(hd, dst, 256);
    printf("kat16 dst=%s\n", hd);

    /* 16x16 single impulse at [0]=1, dst 0x00, stride 16 */
    memset(block, 0, sizeof(block));
    block[0] = 1;
    memset(dst, 0x00, DST_SIZE);
    ff_rv60_idct16x16_add(block, dst, 16);
    hex(hd, dst, 256);
    printf("kat16i dst=%s\n", hd);

    /* 4x4 ramp block (i*257 truncated to i16), dst 0x00, stride 4 */
    for (int i = 0; i < 16; i++) block[i] = (int16_t)(i * 257);
    memset(dst, 0x00, DST_SIZE);
    ff_rv60_idct4x4_add(block, dst, 4);
    hex(hd, dst, 16);
    printf("kat4r dst=%s\n", hd);

    /* 8x8 checkerboard block, dst 0xA5, stride 8 */
    for (int i = 0; i < 64; i++) block[i] = (i & 1) ? INT16_MIN : INT16_MAX;
    memset(dst, 0xA5, DST_SIZE);
    ff_rv60_idct8x8_add(block, dst, 8);
    hex(hd, dst, 64);
    printf("kat8c dst=%s\n", hd);

    /* 16x16 lcg1 block, dst 0x00, stride 16 */
    fill_i16(block, 256, 0x12345678u);
    memset(dst, 0x00, DST_SIZE);
    ff_rv60_idct16x16_add(block, dst, 16);
    hex(hd, dst, 256);
    printf("kat16l dst=%s\n", hd);

    /* 16x16 impulse at [17]=32767, dst 0x55, stride 16 */
    memset(block, 0, sizeof(block));
    block[17] = 32767;
    memset(dst, 0x55, DST_SIZE);
    ff_rv60_idct16x16_add(block, dst, 16);
    hex(hd, dst, 256);
    printf("kat16p dst=%s\n", hd);

    /* 4x4 single impulse at [5]=-32768, dst 0x00, stride 5 (rows overlap
     * the byte after each 4-wide row: sequential RMW order matters) */
    memset(block, 0, sizeof(block));
    block[5] = -32768;
    memset(dst, 0x00, DST_SIZE);
    ff_rv60_idct4x4_add(block, dst, 5);
    hex(hd, dst, 20);
    printf("kat4o dst=%s\n", hd);
}

int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "raw"))
        run_raw();
    else if (argc > 1 && !strcmp(argv[1], "kat"))
        run_kat();
    else
        run_all();
    return 0;
}
