/*
 * Oracle harness for libavfilter/colorspacedsp.c (FFmpeg release/9.1).
 *
 * The verbatim upstream sources (colorspacedsp.c, colorspacedsp.h,
 * colorspacedsp_template.c, colorspacedsp_yuv2yuv_template.c — downloaded
 * from https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/)
 * are compiled together with this harness against the configured FFmpeg 9.1
 * source tree / static libavutil:
 *
 *   git -C /home/vscode/ffmpeg9 rev-parse HEAD   # 08fe207
 *   grep -E 'ARCH_X86|HAVE_X86ASM' /home/vscode/ffmpeg9/config.h
 *       # ARCH_X86 0 / HAVE_X86ASM 0  -> scalar C paths only
 *
 * Build (from this directory; the binary is kept out of the source tree):
 *   mkdir -p /tmp/opencode/csdsp
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9-inst/include \
 *       -o /tmp/opencode/csdsp/harness harness.c \
 *       /home/vscode/ffmpeg9/libavfilter/colorspacedsp.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -latomic -pthread
 *
 * Sanity build (optional):
 *   gcc -O1 -g -fwrapv -fsanitize=undefined,address \
 *       -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9-inst/include \
 *       -o /tmp/opencode/csdsp/harness_san harness.c \
 *       /home/vscode/ffmpeg9/libavfilter/colorspacedsp.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -latomic -pthread
 *
 * Run and regenerate the fixture (the fixture is the hex of the text):
 *   /tmp/opencode/csdsp/harness > /tmp/opencode/csdsp/oracle.txt
 *   python3 -c 'import sys; sys.stdout.write(open("/tmp/opencode/csdsp/oracle.txt","rb").read().hex()+"\n")' \
 *       > ../fixtures/oracle_filter_colorspacedsp.hex
 *
 * Output format (one case per block of named lines, terminated by END):
 *
 *   CASE <kind> <idx>          kind = yuv2rgb | rgb2yuv | fsb | yuv2yuv | mul3x3
 *   w <int> h <int> bpp <int> ss <int> bpp2 <int>
 *   ys0 <int> ys1 <int> ys2 <int> rs <int>
 *   ds0 <int> ds1 <int> ds2 <int>
 *   p0len <int> p1len <int> p2len <int>
 *   q0len <int> q1len <int> q2len <int>
 *   sclen <int>
 *   coeffs <hex 144 bytes>     3x3x8 int16 coefficient matrix
 *   offs <hex 16 or 32 bytes>  yuv_offset[8] or yuv_offset[2][8]
 *   p0 <hex>  p1 <hex>  p2 <hex>   input planes  (full allocations)
 *   q0 <hex>  q1 <hex>  q2 <hex>   output planes (full allocations)
 *   scratch <hex>                fsb only: 6 rnd_scratch base allocations
 *   END
 *
 * Semantics per kind (strides in bytes except rs, which is in int16
 * elements — exactly as vf_colorspace.c passes them):
 *
 *   yuv2rgb   ys* = yuv in strides, rs = rgb_stride; p = Y,U,V (in),
 *             q = R,G,B (out); bpp2 = bpp.
 *   rgb2yuv   ys* = yuv out strides, rs = rgb_stride; p = R,G,B (in),
 *             q = Y,U,V (out); bpp2 = bpp.
 *   fsb       same as rgb2yuv but via rgb2yuv_fsb; scratch = the six
 *             base allocations (luma rows w+4 ints, chroma rows
 *             AV_CEIL_RSHIFT(w,SS_W)+4 ints, zero-initialised, exactly
 *             like vf_colorspace.c's dither_scratch_base).
 *   yuv2yuv   ys* = src strides, ds* = dst strides; p = src, q = dst;
 *             bpp = input depth index, bpp2 = output depth index.
 *   mul3x3    rs = stride (elements); p = R,G,B before, q = R,G,B after
 *             the in-place multiply; offs empty.
 *
 * All planes are allocated with 2 elements of right padding and 2 rows of
 * bottom padding beyond what the kernels can touch, filled byte-wise with
 * a deterministic xorshift32 stream (inputs) or zero (outputs), and the
 * FULL allocation is dumped so the Rust side can verify the padding is
 * untouched.  All multi-byte data is native little-endian x86-64.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>

#include "libavfilter/colorspacedsp.h"

static ColorSpaceDSPContext dsp;

/* ---------------- deterministic PRNG (xorshift32) ---------------- */

static uint32_t rng;

static uint32_t xs(void)
{
    uint32_t x = rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng = x;
    return x;
}

static void fill(uint8_t *p, size_t n)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t v = xs();
        memcpy(p + i, &v, 4);
    }
    for (; i < n; i++)
        p[i] = (uint8_t)xs();
}

static void ph(const uint8_t *p, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++)
        printf("%02x", p[i]);
}

/* ---------------- helpers ---------------- */

static int cbr(int a, int sh) { return sh ? (a + (1 << sh) - 1) >> sh : a; }
static int depth_of(int bpp) { return bpp == 0 ? 8 : bpp == 1 ? 10 : 12; }

typedef struct {
    uint8_t *buf;
    size_t   len;
} Blob;

static Blob alloc_blob(size_t len)
{
    Blob b;
    b.buf = calloc(1, len ? len : 1);
    b.len = len;
    if (!b.buf) {
        fprintf(stderr, "oom\n");
        exit(1);
    }
    return b;
}

static void free_blob(Blob *b)
{
    free(b->buf);
    b->buf = NULL;
    b->len = 0;
}

/* ---------------- coefficient generation ----------------
 *
 * mode 0: small fixed matrix (basic arithmetic, no overflow)
 * mode 1: second fixed matrix with negatives + non-zero offsets
 * mode 2: fully random int16 (stresses the -fwrapv wrapping paths)
 */

static void gen_common(int16_t c[3][3][8], int mode, uint32_t seed)
{
    int i, j, k;
    rng = seed;
    memset(c, 0, 3 * 3 * 8 * sizeof(int16_t));
    if (mode == 0) {
        c[0][0][0] = 16384; c[0][1][0] = 0;     c[0][2][0] = 8192;
        c[1][0][0] = 16384; c[1][1][0] = -4096; c[1][2][0] = -8192;
        c[2][0][0] = 16384; c[2][1][0] = -2048; c[2][2][0] = 0;
    } else if (mode == 1) {
        c[0][0][0] = 19077; c[0][1][0] = 0;      c[0][2][0] = 26143;
        c[1][0][0] = 19077; c[1][1][0] = -4681;  c[1][2][0] = -13320;
        c[2][0][0] = 19077; c[2][1][0] = -3213;  c[2][2][0] = 0;
        /* rgb2yuv-flavoured entries (used by the rgb2yuv kernels) */
        c[1][2][0] = 17152; c[2][0][0] = 17152;
        c[0][0][0] = 8414;  c[0][1][0] = 16514; c[0][2][0] = 3208;
        c[1][0][0] = -4859; c[1][1][0] = -9718;
        c[2][1][0] = -14187; c[2][2][0] = -1856;
    } else {
        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++)
                for (k = 0; k < 8; k++)
                    c[i][j][k] = (int16_t)xs();
    }
}

static void gen_offs(int16_t off[2][8], int mode, uint32_t seed, int depth)
{
    int i, k;
    rng = seed ^ 0x9e3779b9u;
    if (mode == 0) {
        memset(off, 0, sizeof(*off) * 2);
        off[0][0] = 0;
        off[1][0] = 0;
    } else if (mode == 1) {
        memset(off, 0, sizeof(*off) * 2);
        off[0][0] = (int16_t)(16 << (depth - 8));
        off[1][0] = (int16_t)(16 << (depth - 8));
        off[0][1] = 128; off[1][1] = -128;
    } else {
        for (i = 0; i < 2; i++)
            for (k = 0; k < 8; k++)
                off[i][k] = (int16_t)xs();
    }
}

/* ---------------- case emitters ---------------- */

static void emit_header(const char *kind, int idx, int w, int h,
                        int bpp, int ss, int bpp2,
                        size_t ys0, size_t ys1, size_t ys2, size_t rs,
                        size_t ds0, size_t ds1, size_t ds2,
                        const Blob *p, const Blob *q, size_t sclen)
{
    printf("CASE %s %d\n", kind, idx);
    printf("w %d h %d bpp %d ss %d bpp2 %d\n", w, h, bpp, ss, bpp2);
    printf("ys0 %zu ys1 %zu ys2 %zu rs %zu\n", ys0, ys1, ys2, rs);
    printf("ds0 %zu ds1 %zu ds2 %zu\n", ds0, ds1, ds2);
    printf("p0len %zu p1len %zu p2len %zu\n", p[0].len, p[1].len, p[2].len);
    printf("q0len %zu q1len %zu q2len %zu\n", q[0].len, q[1].len, q[2].len);
    printf("sclen %zu\n", sclen);
}

static void emit_planes(const Blob *p, const Blob *q, const Blob *sc)
{
    printf("p0 "); ph(p[0].buf, p[0].len); printf("\n");
    printf("p1 "); ph(p[1].buf, p[1].len); printf("\n");
    printf("p2 "); ph(p[2].buf, p[2].len); printf("\n");
    printf("q0 "); ph(q[0].buf, q[0].len); printf("\n");
    printf("q1 "); ph(q[1].buf, q[1].len); printf("\n");
    printf("q2 "); ph(q[2].buf, q[2].len); printf("\n");
    if (sc) {
        int i;
        printf("scratch ");
        for (i = 0; i < 6; i++)
            ph(sc[i].buf, sc[i].len);
        printf("\n");
    } else {
        printf("scratch \n");
    }
    printf("END\n");
}

/* yuv2rgb: p = Y,U,V (filled inputs), q = R,G,B (zeroed outputs) */
static void case_yuv2rgb(int bpp, int ss, int w, int h, int mode, int idx)
{
    int depth = depth_of(bpp);
    int bps = depth == 8 ? 1 : 2;
    int ss_w = ss == 0 ? 0 : 1;
    int ss_h = ss == 2 ? 1 : 0;
    int cw = cbr(w, ss_w), ch = cbr(h, ss_h);
    size_t ys0 = (size_t)(w + 2) * bps;
    size_t ys1 = (size_t)(cw + 2) * bps;
    size_t lrows = (size_t)h + 2, crows = (size_t)ch + 2;
    size_t rs = (size_t)w + 2;
    size_t rrows = (size_t)h + 2;
    Blob Y = alloc_blob(ys0 * lrows);
    Blob U = alloc_blob(ys1 * crows);
    Blob V = alloc_blob(ys1 * crows);
    Blob R = alloc_blob(rs * 2 * rrows);
    Blob G = alloc_blob(rs * 2 * rrows);
    Blob B = alloc_blob(rs * 2 * rrows);
    Blob p[3] = { Y, U, V }, q[3] = { R, G, B };
    int16_t coeffs[3][3][8], off[2][8];
    uint8_t *yuv[3] = { Y.buf, U.buf, V.buf };
    ptrdiff_t ystride[3] = { (ptrdiff_t)ys0, (ptrdiff_t)ys1, (ptrdiff_t)ys1 };
    int16_t *rgb[3] = { (int16_t *)R.buf, (int16_t *)G.buf, (int16_t *)B.buf };

    rng = 0x243f6a88u ^ (uint32_t)idx * 2654435761u;
    fill(Y.buf, Y.len);
    fill(U.buf, U.len);
    fill(V.buf, V.len);
    gen_common(coeffs, mode, (uint32_t)idx * 40503u + 1u);
    gen_offs(off, mode, (uint32_t)idx, depth);

    dsp.yuv2rgb[bpp][ss](rgb, (ptrdiff_t)rs, yuv, ystride, w, h, coeffs, off[0]);

    emit_header("yuv2rgb", idx, w, h, bpp, ss, bpp,
                ys0, ys1, ys1, rs, 0, 0, 0, p, q, 0);
    printf("coeffs "); ph((uint8_t *)coeffs, 144); printf("\n");
    printf("offs "); ph((uint8_t *)off[0], 16); printf("\n");
    emit_planes(p, q, NULL);

    free_blob(&Y); free_blob(&U); free_blob(&V);
    free_blob(&R); free_blob(&G); free_blob(&B);
}

/* rgb2yuv / fsb: p = R,G,B (filled inputs), q = Y,U,V (zeroed outputs) */
static void case_rgb2yuv(int bpp, int ss, int w, int h, int mode, int idx, int fsb)
{
    int depth = depth_of(bpp);
    int bps = depth == 8 ? 1 : 2;
    int ss_w = ss == 0 ? 0 : 1;
    int ss_h = ss == 2 ? 1 : 0;
    int cw = cbr(w, ss_w), ch = cbr(h, ss_h);
    size_t ys0 = (size_t)(w + 2) * bps;
    size_t ys1 = (size_t)(cw + 2) * bps;
    size_t lrows = (size_t)h + 2, crows = (size_t)ch + 2;
    size_t rs = (size_t)w + 2;
    size_t rrows = (size_t)h + 2;
    Blob R = alloc_blob(rs * 2 * rrows);
    Blob G = alloc_blob(rs * 2 * rrows);
    Blob B = alloc_blob(rs * 2 * rrows);
    Blob Y = alloc_blob(ys0 * lrows);
    Blob U = alloc_blob(ys1 * crows);
    Blob V = alloc_blob(ys1 * crows);
    Blob p[3] = { R, G, B }, q[3] = { Y, U, V };
    int16_t coeffs[3][3][8], off[2][8];
    uint8_t *yuv[3] = { Y.buf, U.buf, V.buf };
    ptrdiff_t ystride[3] = { (ptrdiff_t)ys0, (ptrdiff_t)ys1, (ptrdiff_t)ys1 };
    int16_t *rgb[3] = { (int16_t *)R.buf, (int16_t *)G.buf, (int16_t *)B.buf };
    Blob sc[6];
    int *base[3][2], *scratch[3][2];
    size_t lscratch = (size_t)w + 4;
    size_t cscratch = (size_t)cbr(w, ss_w) + 4;
    int i, j;

    rng = 0x13198a2eu ^ (uint32_t)idx * 2654435761u;
    fill(R.buf, R.len);
    fill(G.buf, G.len);
    fill(B.buf, B.len);
    gen_common(coeffs, mode, (uint32_t)idx * 40503u + 1u);
    gen_offs(off, mode, (uint32_t)idx, depth);

    for (i = 0; i < 3; i++) {
        for (j = 0; j < 2; j++) {
            size_t n = i == 0 ? lscratch : cscratch;
            base[i][j] = calloc(n, sizeof(int));
            scratch[i][j] = base[i][j] + 1;
            if (!base[i][j]) {
                fprintf(stderr, "oom\n");
                exit(1);
            }
        }
    }

    if (fsb)
        dsp.rgb2yuv_fsb[bpp][ss](yuv, ystride, rgb, (ptrdiff_t)rs, w, h,
                                 coeffs, off[1], scratch);
    else
        dsp.rgb2yuv[bpp][ss](yuv, ystride, rgb, (ptrdiff_t)rs, w, h,
                             coeffs, off[1]);

    for (i = 0; i < 3; i++) {
        for (j = 0; j < 2; j++) {
            size_t n = (i == 0 ? lscratch : cscratch) * sizeof(int);
            sc[i * 2 + j].buf = (uint8_t *)base[i][j];
            sc[i * 2 + j].len = n;
        }
    }

    emit_header(fsb ? "fsb" : "rgb2yuv", idx, w, h, bpp, ss, bpp,
                ys0, ys1, ys1, rs, 0, 0, 0, p, q,
                fsb ? sc[0].len + sc[1].len + sc[2].len +
                      sc[3].len + sc[4].len + sc[5].len : 0);
    printf("coeffs "); ph((uint8_t *)coeffs, 144); printf("\n");
    printf("offs "); ph((uint8_t *)off[1], 16); printf("\n");
    emit_planes(p, q, fsb ? sc : NULL);

    for (i = 0; i < 3; i++)
        for (j = 0; j < 2; j++)
            free(base[i][j]);
    free_blob(&R); free_blob(&G); free_blob(&B);
    free_blob(&Y); free_blob(&U); free_blob(&V);
}

/* yuv2yuv: p = src (filled), q = dst (zeroed) */
static void case_yuv2yuv(int bpp_in, int bpp_out, int ss, int w, int h,
                         int mode, int idx)
{
    int depth_in = depth_of(bpp_in), depth_out = depth_of(bpp_out);
    int bps_in = depth_in == 8 ? 1 : 2;
    int bps_out = depth_out == 8 ? 1 : 2;
    int ss_w = ss == 0 ? 0 : 1;
    int ss_h = ss == 2 ? 1 : 0;
    int cw = cbr(w, ss_w), ch = cbr(h, ss_h);
    size_t ss0 = (size_t)(w + 2) * bps_in;
    size_t ss1 = (size_t)(cw + 2) * bps_in;
    size_t ds0 = (size_t)(w + 2) * bps_out;
    size_t ds1 = (size_t)(cw + 2) * bps_out;
    size_t lrows = (size_t)h + 2, crows = (size_t)ch + 2;
    Blob S0 = alloc_blob(ss0 * lrows);
    Blob S1 = alloc_blob(ss1 * crows);
    Blob S2 = alloc_blob(ss1 * crows);
    Blob D0 = alloc_blob(ds0 * lrows);
    Blob D1 = alloc_blob(ds1 * crows);
    Blob D2 = alloc_blob(ds1 * crows);
    Blob p[3] = { S0, S1, S2 }, q[3] = { D0, D1, D2 };
    int16_t coeffs[3][3][8], off[2][8];
    uint8_t *src[3] = { S0.buf, S1.buf, S2.buf };
    ptrdiff_t sstride[3] = { (ptrdiff_t)ss0, (ptrdiff_t)ss1, (ptrdiff_t)ss1 };
    uint8_t *dst[3] = { D0.buf, D1.buf, D2.buf };
    ptrdiff_t dstride[3] = { (ptrdiff_t)ds0, (ptrdiff_t)ds1, (ptrdiff_t)ds1 };

    rng = 0x9e3779b9u ^ (uint32_t)idx * 2654435761u;
    fill(S0.buf, S0.len);
    fill(S1.buf, S1.len);
    fill(S2.buf, S2.len);
    gen_common(coeffs, mode, (uint32_t)idx * 40503u + 1u);
    gen_offs(off, mode, (uint32_t)idx, depth_in);

    dsp.yuv2yuv[bpp_in][bpp_out][ss](dst, dstride, src, sstride, w, h,
                                     coeffs, off);

    emit_header("yuv2yuv", idx, w, h, bpp_in, ss, bpp_out,
                ss0, ss1, ss1, 0, ds0, ds1, ds1, p, q, 0);
    printf("coeffs "); ph((uint8_t *)coeffs, 144); printf("\n");
    printf("offs "); ph((uint8_t *)off, 32); printf("\n");
    emit_planes(p, q, NULL);

    free_blob(&S0); free_blob(&S1); free_blob(&S2);
    free_blob(&D0); free_blob(&D1); free_blob(&D2);
}

/* mul3x3: in-place on p -> q */
static void case_mul3x3(int w, int h, int mode, int idx)
{
    size_t rs = (size_t)w + 2;
    size_t rrows = (size_t)h + 2;
    Blob R = alloc_blob(rs * 2 * rrows);
    Blob G = alloc_blob(rs * 2 * rrows);
    Blob B = alloc_blob(rs * 2 * rrows);
    Blob R2 = alloc_blob(R.len);
    Blob G2 = alloc_blob(G.len);
    Blob B2 = alloc_blob(B.len);
    int16_t m[3][3][8];
    int16_t *rgb[3] = { (int16_t *)R.buf, (int16_t *)G.buf, (int16_t *)B.buf };

    rng = 0x452821e6u ^ (uint32_t)idx * 2654435761u;
    fill(R.buf, R.len);
    fill(G.buf, G.len);
    fill(B.buf, B.len);
    /* keep pre-call copies as the fixture inputs (p); the in-place
     * buffers R/G/B become the outputs (q) after the call */
    memcpy(R2.buf, R.buf, R.len);
    memcpy(G2.buf, G.buf, G.len);
    memcpy(B2.buf, B.buf, B.len);
    gen_common(m, mode, (uint32_t)idx * 40503u + 1u);

    dsp.multiply3x3(rgb, (ptrdiff_t)rs, w, h, m);

    {
        Blob p[3] = { R2, G2, B2 }, q[3] = { R, G, B };
        emit_header("mul3x3", idx, w, h, 0, 0, 0,
                    0, 0, 0, rs, 0, 0, 0, p, q, 0);
        printf("coeffs "); ph((uint8_t *)m, 144); printf("\n");
        printf("offs \n");
        emit_planes(p, q, NULL);
    }

    free_blob(&R); free_blob(&G); free_blob(&B);
    free_blob(&R2); free_blob(&G2); free_blob(&B2);
}

/* ---------------- main ---------------- */

int main(void)
{
    /* (w, h) pairs: degenerate, odd/even, small, medium, large */
    static const int sizes[][2] = {
        { 0, 0 }, { 1, 1 }, { 2, 2 }, { 3, 3 }, { 5, 4 }, { 7, 5 },
        { 8, 8 }, { 16, 9 }, { 17, 11 }, { 31, 17 }, { 32, 32 }, { 33, 11 },
    };
    int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    int si, bpp, ss, bi, bo, idx = 0;

    ff_colorspacedsp_init(&dsp);

    for (si = 0; si < nsizes; si++) {
        int w = sizes[si][0], h = sizes[si][1];
        if (si < 9) {
            /* full kernel matrix on the small/medium sizes */
            for (bpp = 0; bpp < 3; bpp++) {
                for (ss = 0; ss < 3; ss++) {
                    int mode = idx % 3;
                    case_yuv2rgb(bpp, ss, w, h, mode, idx++);
                    mode = idx % 3;
                    case_rgb2yuv(bpp, ss, w, h, mode, idx++, 0);
                    mode = idx % 3;
                    case_rgb2yuv(bpp, ss, w, h, mode, idx++, 1);
                }
            }
            for (bi = 0; bi < 3; bi++)
                for (bo = 0; bo < 3; bo++)
                    for (ss = 0; ss < 3; ss++) {
                        int mode = idx % 3;
                        case_yuv2yuv(bi, bo, ss, w, h, mode, idx++);
                    }
            {
                int mode = idx % 3;
                case_mul3x3(w, h, mode, idx++);
            }
        } else {
            /* large sizes: representative subset (kernel logic is
             * size-independent; odd/even + ceil already covered) */
            int mode = idx % 3;
            case_yuv2rgb(0, 2, w, h, mode, idx++);   /* 420p8  */
            mode = idx % 3;
            case_yuv2rgb(1, 2, w, h, mode, idx++);   /* 420p10 */
            mode = idx % 3;
            case_yuv2rgb(2, 0, w, h, mode, idx++);   /* 444p12 */
            mode = idx % 3;
            case_rgb2yuv(0, 2, w, h, mode, idx++, 0);
            mode = idx % 3;
            case_rgb2yuv(2, 2, w, h, mode, idx++, 0);
            mode = idx % 3;
            case_rgb2yuv(0, 2, w, h, mode, idx++, 1);
            mode = idx % 3;
            case_rgb2yuv(1, 2, w, h, mode, idx++, 1);
            mode = idx % 3;
            case_yuv2yuv(0, 1, 2, w, h, mode, idx++);
            mode = idx % 3;
            case_yuv2yuv(1, 0, 2, w, h, mode, idx++);
            mode = idx % 3;
            case_yuv2yuv(2, 2, 0, w, h, mode, idx++);
            mode = idx % 3;
            case_mul3x3(w, h, mode, idx++);
        }
    }
    return 0;
}
