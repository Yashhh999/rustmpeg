/*
 * harness.c — deterministic oracle for libavfilter/wavelet97.c
 *
 * Compiles the VERBATIM wavelet97.c (master, extracted from vf_owdenoise.c;
 * the release/9.1 tree carries the identical kernels inline) with
 * `gcc -O2 -fwrapv -ffp-contract=off` against the configured FFmpeg 9.1
 * source tree (/home/vscode/ffmpeg9) for avpriv_mirror / M_SQRT2.
 *
 * Every kernel is driven over deterministic inputs (xorshift32 patterns:
 * small ints, large ints, full-mantissa uniforms, ldexp-scaled, alternating
 * +/-1, ramp), both parities, dilation step 1/2/4, widths 1..17, sub-line
 * ranges, custom coefficient tables, and 2D band decompositions.  All
 * planes are allocated exactly to the computed touched bound + 64 floats;
 * the harness is also built with -fsanitize=address,undefined (clean).
 *
 * Fixture record format (line oriented, raw little-endian bytes as hex):
 *
 *   VER wavelet97
 *   COEFF <10 u64 hex>          ff_wavelet97_coeff bits, row-major
 *   CUSTOM <10 u64 hex>         custom exactly-representable coeff bits
 *   CASE <idx>
 *   kind <0..5>
 *   coeff <0=ff_wavelet97_coeff 1=custom>
 *   xlinesize <i> ylinesize <i> step <i> w <i> line0 <i> line1 <i>
 *   xstride <i> ystride <i> len <i>
 *   linesize <i> h <i>
 *   nin <k> ndst <m>
 *   in0 <nbytes> <hex> ...            read-only source planes
 *   pre0 <nbytes> <hex> ...           dst/temp planes before the call
 *   out0 <nbytes> <hex> ...           dst/temp planes after the call
 *   END
 *
 * kind 0 decompose_lines:        in=[src],           dst=[dst_l,dst_h]
 * kind 1 compose_lines:          in=[src_l,src_h],   dst=[dst]
 * kind 2 dec_decompose_lines:    in=[src],           dst=[dst]
 * kind 3 dec_compose_lines:      in=[src],           dst=[dst]
 * kind 4 decompose:              in=[src],           dst=[dst0..3,temp0..1]
 * kind 5 compose:                in=[src0..3],       dst=[temp0,temp1,dst]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#include "libavfilter/wavelet97.h"

/* ------------------------------------------------------------------ PRNG */
static uint32_t rng_state = 0x243F6A88u;
static uint32_t xs(void)
{
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return rng_state = x;
}

/* Exactly-representable custom analysis taps (proves coeff is plumbed). */
static const double custom_coeff[2][5] = {
    { 1.0, 0.5, -0.25, 0.125, -0.0625 },
    { 0.75, -0.375, 0.1875, -0.09375, 0.046875 },
};

static const double (*pick_coeff(int which))[5]
{
    return which ? custom_coeff : ff_wavelet97_coeff;
}

/* Sentinel fill for dst/temp planes: 2^23, finite and distinctive. */
static const uint32_t SENTINEL_BITS = 0x4B000000u;
static float sentinel(void)
{
    float f;
    memcpy(&f, &SENTINEL_BITS, 4);
    return f;
}

/* ------------------------------------------------------------ fill kinds */
static float gen(int pattern, size_t i)
{
    uint32_t r = xs();
    switch (pattern) {
    case 0: /* small integers */
        return (float)(int32_t)(r % 2001u) - 1000.0f;
    case 1: /* larger integers */
        return (float)(int32_t)(r % 2000001u) - 1000000.0f;
    case 2: /* full-mantissa uniform [-1,1): hits f32-add rounding */
        return (float)(r >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
    case 3: /* ldexp-scaled: wide exponent range */
        return ldexpf((float)(int32_t)(r % 2001u) - 1000.0f, (int)(r % 41u) - 20);
    case 4: /* alternating +/-1 */
        return (i & 1) ? -1.0f : 1.0f;
    case 5: /* ramp */
        return (float)i * 0.25f - 3.0f;
    default:
        return 0.0f;
    }
}

static void fill(float *buf, size_t n, int pattern)
{
    for (size_t i = 0; i < n; i++)
        buf[i] = gen(pattern, i);
}

static void fill_sentinel(float *buf, size_t n)
{
    for (size_t i = 0; i < n; i++)
        buf[i] = sentinel();
}

/* ------------------------------------------------------- touched bounds */
/* Max element index touched by decompose_lines / compose_lines. */
static long long lines_maxidx(int xl, int yl, int step, int w, int line0, int line1)
{
    long long mx = -1;
    for (int y = line0; y < line1; y++) {
        for (int x = 0; x < step; x++) {
            int wsub = (w - x + step - 1) / step;
            long long off = (long long)y * yl + (long long)x * xl;
            if (wsub > 0) {
                long long m = off + (long long)(wsub - 1) * step * xl;
                if (m > mx)
                    mx = m;
            }
        }
    }
    return mx;
}

/* Max element index touched by the decimated line kernels. */
static long long dec_maxidx(int xstride, int ystride, int len, int line0, int line1)
{
    if (line1 <= line0 || len <= 0)
        return -1;
    return (long long)(line1 - 1) * ystride + (long long)(len - 1) * xstride;
}

#define MARGIN 32

/* ------------------------------------------------------------- dumping */
static int case_idx;

static void dump_hex(const char *tag, int idx, const float *buf, size_t n)
{
    const unsigned char *p = (const unsigned char *)buf;
    printf("%s%d %zu ", tag, idx, n * 4);
    for (size_t i = 0; i < n * 4; i++)
        printf("%02x", p[i]);
    printf("\n");
}

static void dump_coeff(const char *tag, const double c[2][5])
{
    printf("%s", tag);
    for (int r = 0; r < 2; r++)
        for (int col = 0; col < 5; col++) {
            uint64_t bits;
            memcpy(&bits, &c[r][col], sizeof(bits));
            printf(" %016llx", (unsigned long long)bits);
        }
    printf("\n");
}

/* Named-field params: designated initializers zero the unused fields, so
 * every call site states exactly which knobs the kernel under test uses. */
typedef struct {
    int kind, coeff;
    int xl, yl, step, w, line0, line1;
    int xstride, ystride, len, linesize, h;
    int nin, ndst;
} Params;

static void dump_params(Params p)
{
    printf("CASE %d\n", case_idx++);
    printf("kind %d\n", p.kind);
    printf("coeff %d\n", p.coeff);
    printf("xlinesize %d\n", p.xl);
    printf("ylinesize %d\n", p.yl);
    printf("step %d\n", p.step);
    printf("w %d\n", p.w);
    printf("line0 %d\n", p.line0);
    printf("line1 %d\n", p.line1);
    printf("xstride %d\n", p.xstride);
    printf("ystride %d\n", p.ystride);
    printf("len %d\n", p.len);
    printf("linesize %d\n", p.linesize);
    printf("h %d\n", p.h);
    printf("nin %d ndst %d\n", p.nin, p.ndst);
}

/* ---------------------------------------------------------------- cases */
static void case_lines(int kind, int xl, int yl, int step, int w, int line0,
                       int line1, int coeff, int pattern)
{
    long long mx = lines_maxidx(xl, yl, step, w, line0, line1);
    size_t n = (size_t)(mx + 1 + MARGIN);
    if (mx < 0)
        n = 1;
    const double (*cf)[5] = pick_coeff(coeff);

    float *a = malloc(n * sizeof(float));
    float *b = malloc(n * sizeof(float));
    float *c = malloc(n * sizeof(float));
    if (!a || !b || !c) { fprintf(stderr, "oom\n"); exit(1); }

    if (kind == 0) {
        /* decompose_lines(dst_l, dst_h, src, ...): src pattern, dsts sentinel */
        fill(a, n, pattern);
        fill_sentinel(b, n);
        fill_sentinel(c, n);
        dump_params((Params){.kind=0, .coeff=coeff, .xl=xl, .yl=yl, .step=step, .w=w, .line0=line0, .line1=line1, .nin=1, .ndst=2});
        dump_hex("in", 0, a, n);
        dump_hex("pre", 0, b, n);
        dump_hex("pre", 1, c, n);
        ff_wavelet97_decompose_lines(b, c, a, cf, xl, yl, step, w, line0, line1);
        dump_hex("out", 0, b, n);
        dump_hex("out", 1, c, n);
    } else {
        /* compose_lines(dst, src_l, src_h, ...): sources pattern, dst sentinel */
        fill(a, n, pattern);
        fill(b, n, pattern);
        fill_sentinel(c, n);
        dump_params((Params){.kind=1, .coeff=coeff, .xl=xl, .yl=yl, .step=step, .w=w, .line0=line0, .line1=line1, .nin=2, .ndst=1});
        dump_hex("in", 0, a, n); /* src_l */
        dump_hex("in", 1, b, n); /* src_h */
        dump_hex("pre", 0, c, n); /* dst */
        ff_wavelet97_compose_lines(c, a, b, xl, yl, step, w, line0, line1);
        dump_hex("out", 0, c, n);
    }
    printf("END\n");
    free(a); free(b); free(c);
}

static void case_dec(int kind, int xstride, int ystride, int len, int line0,
                     int line1, int coeff, int pattern)
{
    long long mx = dec_maxidx(xstride, ystride, len, line0, line1);
    size_t n = (size_t)(mx + 1 + MARGIN);
    if (mx < 0)
        n = 1;
    const double (*cf)[5] = pick_coeff(coeff);

    float *src = malloc(n * sizeof(float));
    float *dst = malloc(n * sizeof(float));
    if (!src || !dst) { fprintf(stderr, "oom\n"); exit(1); }

    fill(src, n, pattern);
    fill_sentinel(dst, n);

    if (kind == 2) {
        dump_params((Params){.kind=2, .coeff=coeff, .xstride=xstride, .ystride=ystride, .len=len, .line0=line0, .line1=line1, .nin=1, .ndst=1});
        dump_hex("in", 0, src, n);
        dump_hex("pre", 0, dst, n);
        ff_wavelet97_decompose_decimated_lines(dst, src, cf, xstride, ystride, len, line0, line1);
        dump_hex("out", 0, dst, n);
    } else {
        dump_params((Params){.kind=3, .coeff=coeff, .xstride=xstride, .ystride=ystride, .len=len, .line0=line0, .line1=line1, .nin=1, .ndst=1});
        dump_hex("in", 0, src, n);
        dump_hex("pre", 0, dst, n);
        ff_wavelet97_compose_decimated_lines(dst, src, xstride, ystride, len, line0, line1);
        dump_hex("out", 0, dst, n);
    }
    printf("END\n");
    free(src); free(dst);
}

static void case_2d(int kind, int linesize, int step, int w, int h, int coeff,
                    int pattern)
{
    size_t n = (size_t)linesize * h;
    const double (*cf)[5] = pick_coeff(coeff);

    float *src  = malloc(n * sizeof(float));
    float *dst  = malloc(n * sizeof(float));
    float *dst1 = malloc(n * sizeof(float));
    float *dst2 = malloc(n * sizeof(float));
    float *dst3 = malloc(n * sizeof(float));
    float *tmp0 = malloc(n * sizeof(float));
    float *tmp1 = malloc(n * sizeof(float));
    if (!src || !dst || !dst1 || !dst2 || !dst3 || !tmp0 || !tmp1) {
        fprintf(stderr, "oom\n"); exit(1);
    }

    if (kind == 4) {
        fill(src, n, pattern);
        fill_sentinel(dst, n); fill_sentinel(dst1, n);
        fill_sentinel(dst2, n); fill_sentinel(dst3, n);
        fill_sentinel(tmp0, n); fill_sentinel(tmp1, n);

        float *dstp[4] = { dst, dst1, dst2, dst3 };
        float *tempp[2] = { tmp0, tmp1 };
        dump_params((Params){.kind=4, .coeff=coeff, .step=step, .w=w, .linesize=linesize, .h=h, .nin=1, .ndst=6});
        dump_hex("in", 0, src, n);
        dump_hex("pre", 0, dst, n);  dump_hex("pre", 1, dst1, n);
        dump_hex("pre", 2, dst2, n); dump_hex("pre", 3, dst3, n);
        dump_hex("pre", 4, tmp0, n); dump_hex("pre", 5, tmp1, n);
        ff_wavelet97_decompose(dstp, src, tempp, cf, linesize, step, w, h);
        dump_hex("out", 0, dst, n);  dump_hex("out", 1, dst1, n);
        dump_hex("out", 2, dst2, n); dump_hex("out", 3, dst3, n);
        dump_hex("out", 4, tmp0, n); dump_hex("out", 5, tmp1, n);
    } else {
        /* kind 5: compose(dst, src[4], temp[2], ...) */
        fill(src, n, pattern);  /* src0 */
        fill(dst1, n, pattern); /* src1 */
        fill(dst2, n, pattern); /* src2 */
        fill(dst3, n, pattern); /* src3 */
        fill_sentinel(tmp0, n); fill_sentinel(tmp1, n); fill_sentinel(dst, n);

        float *srcp[4] = { src, dst1, dst2, dst3 };
        float *tempp[2] = { tmp0, tmp1 };
        dump_params((Params){.kind=5, .coeff=coeff, .step=step, .w=w, .linesize=linesize, .h=h, .nin=4, .ndst=3});
        dump_hex("in", 0, src, n);  dump_hex("in", 1, dst1, n);
        dump_hex("in", 2, dst2, n); dump_hex("in", 3, dst3, n);
        dump_hex("pre", 0, tmp0, n); dump_hex("pre", 1, tmp1, n);
        dump_hex("pre", 2, dst, n);
        ff_wavelet97_compose(dst, srcp, tempp, linesize, step, w, h);
        dump_hex("out", 0, tmp0, n); dump_hex("out", 1, tmp1, n);
        dump_hex("out", 2, dst, n);
    }
    printf("END\n");
    free(src); free(dst); free(dst1); free(dst2); free(dst3); free(tmp0); free(tmp1);
}

int main(void)
{
    printf("VER wavelet97\n");
    dump_coeff("COEFF ", ff_wavelet97_coeff);
    dump_coeff("CUSTOM ", custom_coeff);

    /* ---- kind 0/1: undecimated line analysis / synthesis ---- */
    static const int xl_yl[][2] = { {1,16}, {16,1}, {1,1}, {16,16}, {1,8}, {8,1} };
    static const int steps[] = { 1, 2, 4 };
    static const int widths[] = { 1, 2, 3, 5, 8, 9, 16, 17 };
    static const int ranges[][2] = { {0,16}, {1,15}, {0,1}, {15,16}, {3,3} };
    int pat = 0;
    for (int g = 0; g < 6; g++) {
        int xl = xl_yl[g][0], yl = xl_yl[g][1];
        for (int s = 0; s < 3; s++) {
            int step = steps[s];
            for (int wi = 0; wi < 8; wi++) {
                int w = widths[wi];
                /* keep the touched bound small for the big strides */
                int r0 = ranges[(g + s + wi) % 5][0];
                int r1 = ranges[(g + s + wi) % 5][1];
                if (r1 > 16) r1 = 16;
                case_lines(0, xl, yl, step, w, r0, r1, (g + s + wi) & 1, pat++ % 6);
                case_lines(1, xl, yl, step, w, r0, r1, (g + s + wi) & 1, pat++ % 6);
            }
        }
    }

    /* ---- kind 2/3: decimated line analysis / synthesis ---- */
    static const int strides[][2] = { {1,16}, {16,1}, {1,1}, {2,16}, {16,2} };
    static const int lens[] = { 1, 2, 3, 5, 8, 9, 16, 17 };
    for (int g = 0; g < 5; g++) {
        int xstride = strides[g][0], ystride = strides[g][1];
        for (int li = 0; li < 8; li++) {
            int len = lens[li];
            int r0 = ranges[(g + li) % 5][0];
            int r1 = ranges[(g + li) % 5][1];
            case_dec(2, xstride, ystride, len, r0, r1, (g + li) & 1, pat++ % 6);
            case_dec(3, xstride, ystride, len, r0, r1, (g + li) & 1, pat++ % 6);
        }
    }

    /* ---- kind 4/5: full 2D analysis / synthesis ---- */
    static const int ls[] = { 16, 17, 32 };
    static const int st2[] = { 1, 2, 4 };
    static const int wh[] = { 2, 3, 5, 8, 9, 16 };
    for (int g = 0; g < 3; g++) {
        int linesize = ls[g];
        for (int s = 0; s < 3; s++) {
            int step = st2[s];
            for (int wi = 0; wi < 6; wi++) {
                int w = wh[wi], h = wh[(wi + g) % 6];
                if (w > linesize) w = linesize;
                case_2d(4, linesize, step, w, h, (g + s + wi) & 1, pat++ % 6);
                case_2d(5, linesize, step, w, h, (g + s + wi) & 1, pat++ % 6);
            }
        }
    }

    fprintf(stderr, "cases: %d\n", case_idx);
    return 0;
}
