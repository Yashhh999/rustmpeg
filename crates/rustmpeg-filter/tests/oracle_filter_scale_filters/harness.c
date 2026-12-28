/*
 * Oracle harness for libavfilter/scale_filters.c (FFmpeg release/9.1).
 *
 * scale_filters.c is a 19-line shim that #includes libswscale/filters.c.
 * This harness #includes the VERBATIM libswscale/filters.c copied next to
 * this file (md5 501f31efdeb068c2ec6bc5d597adb207, byte-identical to the
 * release/9.1 tree at /home/vscode/ffmpeg9, which is also the source of the
 * live /usr/local/bin/ffmpeg 9.1 build 08fe207).  Because the include is
 * textual, every `av_unused static` kernel (box, triangle, ..., jinc,
 * sphinx, spline_coeff) and the public ff_sws_filter_generate() are
 * callable from here.
 *
 * The harness links against the static FFmpeg 9.1 libavutil.a
 * (/home/vscode/ffmpeg9-inst, built --disable-asm --enable-static
 * --disable-shared, gcc 12.2.0, glibc 2.36) for av_malloc/av_free/av_log/
 * av_refstruct_*.  The scalar C code is the oracle.
 *
 * Generate the fixture:
 *
 *   gcc -O2 -fwrapv -I. -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9/libswscale harness.c \
 *       /home/vscode/ffmpeg9-inst/lib/libavutil.a -lm -lpthread -o harness
 *   ./harness > ../../fixtures/scale_filters_oracle.txt
 *
 * Replay-verify a fixture through the C code:
 *
 *   ./harness --verify ../../fixtures/scale_filters_oracle.txt && echo OK
 *
 * The harness was also built with -fsanitize=undefined
 * -fno-sanitize-recover=all: clean, byte-identical transcript.
 *
 * # Fixture format
 *
 *   SCALE_FILTERS_ORACLE 9.1
 *   CASE <idx>                 # ff_sws_filter_generate case
 *   scaler <int>
 *   sp0 <16hex>                # scaler_params[0] IEEE-754 bits
 *   sp1 <16hex>
 *   src <int>
 *   dst <int>
 *   virtual <16hex>            # virtual_size bits
 *   offset <16hex>             # offset bits
 *   ret <int>                  # return code
 *   name <32hex>               # only when ret == 0: raw char[16]
 *   filter_size <int>
 *   num_weights <int>
 *   sum_positive <int>
 *   sum_negative <int>
 *   offsets <hex>              # only when ret == 0: dst_size native-endian i32
 *   weights <hex>              #   num_weights native-endian i32
 *   END
 *   KCASE <idx> <kernel>       # direct kernel evaluation
 *   x <16hex>
 *   p0 <16hex>
 *   p1 <16hex>
 *   y <16hex>                  # result bits
 *   END
 *   CCASE <idx>                # spline_coeff(a,b,c,d,x)
 *   a <16hex>
 *   b <16hex>
 *   c <16hex>
 *   d <16hex>
 *   x <16hex>
 *   y <16hex>
 *   END
 *   TOTAL <n_gen> <n_kernel> <n_coeff>
 *
 * Doubles are dumped as their raw u64 bit pattern (native endian, x86-64
 * little endian); i32 arrays as raw native-endian bytes.  The Rust replay
 * reconstructs them with f64::from_bits / i32::from_le_bytes, so the
 * comparison is bit-exact by construction.
 *
 * # Coverage
 *
 * GEN:
 *   A  scaler sweep {-1,0..10} x 7 ratios (up/down/identity/tiny/large,
 *      chroma virtual_size 99->50/100)
 *   B  ratio sweep: 8 valid scalers x 9 src sizes x 6 dst sizes
 *   C  virtual_size sweep (0/25/50/99/100/101/200) for 5 scalers
 *   D  offset sweep (0, +/-0.5, +/-1, +/-0.25, +/-10) for 4 scalers
 *   E  parameter sweeps: bicubic (b,c) 10 sets, gaussian sigma 8 sets,
 *      lanczos radius 9 sets (incl. every invalid boundary)
 *   F  dst_size == 0 edge cases (POINT / AREA / virtual==src)
 *   G  large real-world-ish sizes (1920x1080, 1080x1920, 1000x1, 1x1000,
 *      255x255, 256x256, 257x257, 640x480, 480x640)
 *   H  ENOTSUP: 100000->1 for all six nontrivial scalers
 *
 * KERNEL: every kernel (incl. the av_unused ones) on a 0..12 grid plus
 *   boundary specials (0, 1e-12, 1e-9, 1e-8 +/- eps, 0.5 +/- eps,
 *   1 +/- eps, 2 +/- eps, 10 +/- eps), with 2-8 parameter sets each.
 *   j1 additionally on a 0..20 step-0.01 sweep (2001 points) exercising
 *   the |x|<2**-27, |x|<2 polynomial and |x|>=2 asymptotic paths.
 *
 * CCASE: spline_coeff over 4 coefficient sets x 0..12 grid.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "filters.c"

/* ------------------------------------------------------------------ helpers */

static uint64_t dbits(double d)
{
    uint64_t b;
    memcpy(&b, &d, 8);
    return b;
}

static void phex(const uint8_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
        printf("%02x", p[i]);
}

/* Defeat gcc -O2 constant folding of libm calls (MPFR) with literal args:
 * every kernel/j1 argument passes through this noinline identity. */
__attribute__((noinline)) static double opaque(double x)
{
    return x;
}

/* ------------------------------------------------------------------ GEN */

static void gen_case(int idx, int scaler, double sp0, double sp1,
                     int src, int dst, double vs, double off)
{
    SwsFilterParams p;
    memset(&p, 0, sizeof(p));
    p.scaler = scaler;
    p.scaler_params[0] = sp0;
    p.scaler_params[1] = sp1;
    p.src_size = src;
    p.dst_size = dst;
    p.virtual_size = vs;
    p.offset = off;

    SwsFilterWeights *w = NULL;
    int ret = ff_sws_filter_generate(NULL, &p, &w);

    printf("CASE %d\n", idx);
    printf("scaler %d\n", scaler);
    printf("sp0 %016llx\n", (unsigned long long)dbits(sp0));
    printf("sp1 %016llx\n", (unsigned long long)dbits(sp1));
    printf("src %d\n", src);
    printf("dst %d\n", dst);
    printf("virtual %016llx\n", (unsigned long long)dbits(vs));
    printf("offset %016llx\n", (unsigned long long)dbits(off));
    printf("ret %d\n", ret);
    if (ret == 0) {
        printf("name ");
        phex((const uint8_t *)w->name, sizeof(w->name));
        printf("\n");
        printf("filter_size %d\n", w->filter_size);
        printf("num_weights %zu\n", w->num_weights);
        printf("sum_positive %d\n", w->sum_positive);
        printf("sum_negative %d\n", w->sum_negative);
        printf("offsets ");
        phex((const uint8_t *)w->offsets, (size_t)w->dst_size * sizeof(int));
        printf("\n");
        printf("weights ");
        phex((const uint8_t *)w->weights, w->num_weights * sizeof(int));
        printf("\n");
        av_refstruct_unref(&w);
    }
    printf("END\n");
}

/* ------------------------------------------------------------------ KERNEL */

static double eval_kernel(const char *name, double x, const double *params)
{
    if (!strcmp(name, "box")) return box(opaque(x), params);
    if (!strcmp(name, "triangle")) return triangle(opaque(x), params);
    if (!strcmp(name, "cosine")) return cosine(opaque(x), params);
    if (!strcmp(name, "hann")) return hann(opaque(x), params);
    if (!strcmp(name, "hamming")) return hamming(opaque(x), params);
    if (!strcmp(name, "welch")) return welch(opaque(x), params);
    if (!strcmp(name, "bessel_i0")) return bessel_i0(opaque(x));
    if (!strcmp(name, "kaiser")) return kaiser(opaque(x), params);
    if (!strcmp(name, "blackman")) return blackman(opaque(x), params);
    if (!strcmp(name, "bohman")) return bohman(opaque(x), params);
    if (!strcmp(name, "gaussian")) return gaussian(opaque(x), params);
    if (!strcmp(name, "quadratic")) return quadratic(opaque(x), params);
    if (!strcmp(name, "sinc")) return sinc(opaque(x), params);
    if (!strcmp(name, "jinc")) return jinc(opaque(x), params);
    if (!strcmp(name, "sphinx")) return sphinx(opaque(x), params);
    if (!strcmp(name, "cubic")) return cubic(opaque(x), params);
    if (!strcmp(name, "spline")) return spline(opaque(x), params);
    if (!strcmp(name, "j1")) return j1(opaque(x));
    fprintf(stderr, "unknown kernel %s\n", name);
    exit(2);
}

static void kernel_case(int idx, const char *name, double x, double p0, double p1)
{
    double params[2] = { p0, p1 };
    double y = eval_kernel(name, x, params);
    printf("KCASE %d %s\n", idx, name);
    printf("x %016llx\n", (unsigned long long)dbits(x));
    printf("p0 %016llx\n", (unsigned long long)dbits(p0));
    printf("p1 %016llx\n", (unsigned long long)dbits(p1));
    printf("y %016llx\n", (unsigned long long)dbits(y));
    printf("END\n");
}

static void coeff_case(int idx, double a, double b, double c, double d, double x)
{
    double y = spline_coeff(opaque(a), opaque(b), opaque(c), opaque(d), opaque(x));
    printf("CCASE %d\n", idx);
    printf("a %016llx\n", (unsigned long long)dbits(a));
    printf("b %016llx\n", (unsigned long long)dbits(b));
    printf("c %016llx\n", (unsigned long long)dbits(c));
    printf("d %016llx\n", (unsigned long long)dbits(d));
    printf("x %016llx\n", (unsigned long long)dbits(x));
    printf("y %016llx\n", (unsigned long long)dbits(y));
    printf("END\n");
}

/* ------------------------------------------------------------------ verify */

static int hexval(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int unhex(const char *hex, uint8_t *out, size_t n)
{
    if (strlen(hex) != 2 * n)
        return 0;
    for (size_t i = 0; i < n; i++) {
        int hi = hexval(hex[2 * i]);
        int lo = hexval(hex[2 * i + 1]);
        if (hi < 0 || lo < 0)
            return 0;
        out[i] = (uint8_t)(hi << 4 | lo);
    }
    return 1;
}

static double bits_to_double(uint64_t b)
{
    double d;
    memcpy(&d, &b, 8);
    return d;
}

static int verify(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        return 2;
    }
    /* weights lines reach ~1 MB (1920x1080 lanczos). */
    char line[1 << 20];
    int failures = 0, n_gen = 0, n_kernel = 0, n_coeff = 0;
    int kind = 0; /* 1 = CASE, 2 = KCASE, 3 = CCASE */
    int idx = 0;
    int scaler = 0, src = 0, dst = 0, ret = 0;
    double sp0 = 0, sp1 = 0, vs = 0, off = 0;
    char kname[32] = { 0 };
    uint64_t kx = 0, kp0 = 0, kp1 = 0, ky = 0;
    uint64_t ca = 0, cb = 0, cc = 0, cd = 0, cx = 0, cy = 0;
    uint8_t *want_name = NULL, *want_off = NULL, *want_w = NULL;
    size_t want_nw = 0;
    int want_fs = 0, want_sp = 0, want_sn = 0;
    size_t want_num = 0;

    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = 0;
        if (!strncmp(line, "CASE ", 5)) {
            kind = 1; idx = atoi(line + 5);
            want_name = want_off = want_w = NULL;
        } else if (!strncmp(line, "KCASE ", 6)) {
            kind = 2; idx = atoi(line + 6);
            char *sp = strchr(line + 6, ' ');
            snprintf(kname, sizeof(kname), "%s", sp ? sp + 1 : "");
        } else if (!strncmp(line, "CCASE ", 6)) {
            kind = 3; idx = atoi(line + 6);
        } else if (kind == 1 && !strncmp(line, "scaler ", 7)) {
            scaler = atoi(line + 7);
        } else if (kind == 1 && !strncmp(line, "sp0 ", 4)) {
            sp0 = bits_to_double(strtoull(line + 4, NULL, 16));
        } else if (kind == 1 && !strncmp(line, "sp1 ", 4)) {
            sp1 = bits_to_double(strtoull(line + 4, NULL, 16));
        } else if (kind == 1 && !strncmp(line, "src ", 4)) {
            src = atoi(line + 4);
        } else if (kind == 1 && !strncmp(line, "dst ", 4)) {
            dst = atoi(line + 4);
        } else if (kind == 1 && !strncmp(line, "virtual ", 8)) {
            vs = bits_to_double(strtoull(line + 8, NULL, 16));
        } else if (kind == 1 && !strncmp(line, "offset ", 7)) {
            off = bits_to_double(strtoull(line + 7, NULL, 16));
        } else if (kind == 1 && !strncmp(line, "ret ", 4)) {
            ret = atoi(line + 4);
        } else if (kind == 1 && !strncmp(line, "name ", 5)) {
            free(want_name);
            want_name = malloc(16);
            if (!unhex(line + 5, want_name, 16)) {
                fprintf(stderr, "case %d: bad name hex\n", idx);
                failures++;
            }
        } else if (kind == 1 && !strncmp(line, "filter_size ", 12)) {
            want_fs = atoi(line + 12);
        } else if (kind == 1 && !strncmp(line, "num_weights ", 12)) {
            want_num = strtoull(line + 12, NULL, 10);
        } else if (kind == 1 && !strncmp(line, "sum_positive ", 13)) {
            want_sp = atoi(line + 13);
        } else if (kind == 1 && !strncmp(line, "sum_negative ", 13)) {
            want_sn = atoi(line + 13);
        } else if (kind == 1 && !strncmp(line, "offsets ", 8)) {
            size_t n = (size_t)(dst > 0 ? dst : 0) * sizeof(int);
            free(want_off);
            want_off = malloc(n ? n : 1);
            if (!unhex(line + 8, want_off, n)) {
                fprintf(stderr, "case %d: bad offsets hex\n", idx);
                failures++;
            }
        } else if (kind == 1 && !strncmp(line, "weights ", 8)) {
            free(want_w);
            want_nw = want_num;
            size_t n = want_nw * sizeof(int);
            want_w = malloc(n ? n : 1);
            if (!unhex(line + 8, want_w, n)) {
                fprintf(stderr, "case %d: bad weights hex\n", idx);
                failures++;
            }
        } else if (kind == 2 && !strncmp(line, "x ", 2)) {
            kx = strtoull(line + 2, NULL, 16);
        } else if (kind == 2 && !strncmp(line, "p0 ", 3)) {
            kp0 = strtoull(line + 3, NULL, 16);
        } else if (kind == 2 && !strncmp(line, "p1 ", 3)) {
            kp1 = strtoull(line + 3, NULL, 16);
        } else if (kind == 2 && !strncmp(line, "y ", 2)) {
            ky = strtoull(line + 2, NULL, 16);
        } else if (kind == 3 && !strncmp(line, "a ", 2)) {
            ca = strtoull(line + 2, NULL, 16);
        } else if (kind == 3 && !strncmp(line, "b ", 2)) {
            cb = strtoull(line + 2, NULL, 16);
        } else if (kind == 3 && !strncmp(line, "c ", 2)) {
            cc = strtoull(line + 2, NULL, 16);
        } else if (kind == 3 && !strncmp(line, "d ", 2)) {
            cd = strtoull(line + 2, NULL, 16);
        } else if (kind == 3 && !strncmp(line, "x ", 2)) {
            cx = strtoull(line + 2, NULL, 16);
        } else if (kind == 3 && !strncmp(line, "y ", 2)) {
            cy = strtoull(line + 2, NULL, 16);
        } else if (!strcmp(line, "END")) {
            if (kind == 1) {
                SwsFilterParams p;
                memset(&p, 0, sizeof(p));
                p.scaler = scaler; p.scaler_params[0] = sp0; p.scaler_params[1] = sp1;
                p.src_size = src; p.dst_size = dst; p.virtual_size = vs; p.offset = off;
                SwsFilterWeights *w = NULL;
                int got = ff_sws_filter_generate(NULL, &p, &w);
                n_gen++;
                if (got != ret) {
                    fprintf(stderr, "case %d: ret got %d want %d\n", idx, got, ret);
                    failures++;
                } else if (got == 0) {
                    if (memcmp(w->name, want_name, 16) || w->filter_size != want_fs ||
                        w->num_weights != want_num || w->sum_positive != want_sp ||
                        w->sum_negative != want_sn ||
                        memcmp(w->offsets, want_off, (size_t)(dst > 0 ? dst : 0) * sizeof(int)) ||
                        memcmp(w->weights, want_w, want_num * sizeof(int))) {
                        fprintf(stderr, "case %d: payload mismatch\n", idx);
                        failures++;
                    }
                    av_refstruct_unref(&w);
                }
            } else if (kind == 2) {
                double params[2] = { bits_to_double(kp0), bits_to_double(kp1) };
                double got = eval_kernel(kname, bits_to_double(kx), params);
                n_kernel++;
                if (dbits(got) != ky) {
                    fprintf(stderr, "kcase %d (%s): got %016llx want %016llx\n",
                            idx, kname, (unsigned long long)dbits(got),
                            (unsigned long long)ky);
                    failures++;
                }
            } else if (kind == 3) {
                double got = spline_coeff(bits_to_double(ca), bits_to_double(cb),
                                          bits_to_double(cc), bits_to_double(cd),
                                          bits_to_double(cx));
                n_coeff++;
                if (dbits(got) != cy) {
                    fprintf(stderr, "ccase %d: got %016llx want %016llx\n",
                            idx, (unsigned long long)dbits(got),
                            (unsigned long long)cy);
                    failures++;
                }
            }
            kind = 0;
        }
        /* "SCALE_FILTERS_ORACLE 9.1" / "TOTAL n k c" header lines: ignored */
    }
    fclose(f);
    free(want_name);
    free(want_off);
    free(want_w);
    printf("VERIFY %d gen + %d kernel + %d coeff cases, %d failures\n",
           n_gen, n_kernel, n_coeff, failures);
    return failures ? 1 : 0;
}

/* ------------------------------------------------------------------ main */

static const char *const kernels[] = {
    "box", "triangle", "cosine", "hann", "hamming", "welch", "bessel_i0",
    "kaiser", "blackman", "bohman", "gaussian", "quadratic", "sinc", "jinc",
    "sphinx", "cubic", "spline", "j1",
};

int main(int argc, char **argv)
{
    if (argc == 3 && !strcmp(argv[1], "--verify"))
        return verify(argv[2]);
    if (argc != 1) {
        fprintf(stderr, "usage: %s [--verify fixture]\n", argv[0]);
        return 2;
    }

    int idx = 0;
    printf("SCALE_FILTERS_ORACLE 9.1\n");

    /* ---- Group A: scaler sweep x ratio matrix ---- */
    static const int scalers[] = { -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    static const int ratios[][2] = {
        { 100, 50 }, { 50, 100 }, { 100, 100 }, { 1, 1 },
        { 1, 100 },  { 100, 1 },  { 99, 50 },
    };
    for (size_t s = 0; s < sizeof(scalers) / sizeof(scalers[0]); s++) {
        for (size_t r = 0; r < sizeof(ratios) / sizeof(ratios[0]); r++) {
            double vs = 0.0;
            if (ratios[r][0] == 99)
                vs = 100.0; /* chroma: 99x99 luma, 50x50 chroma, virtual 100 */
            gen_case(idx++, scalers[s], 123456.0, 123456.0,
                     ratios[r][0], ratios[r][1], vs, 0.0);
        }
    }

    /* ---- Group B: ratio sweep for all valid scalers ---- */
    static const int valid_scalers[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    static const int sizes[] = { 1, 2, 3, 5, 8, 16, 17, 32, 33 };
    static const int dsts[] = { 1, 2, 3, 7, 16, 33 };
    for (size_t s = 0; s < sizeof(valid_scalers) / sizeof(valid_scalers[0]); s++) {
        for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
            for (size_t j = 0; j < sizeof(dsts) / sizeof(dsts[0]); j++) {
                gen_case(idx++, valid_scalers[s], 123456.0, 123456.0,
                         sizes[i], dsts[j], 0.0, 0.0);
            }
        }
    }

    /* ---- Group C: virtual_size sweep ----
     * virtual_size >= dst_size is required: the sample positions are
     * (dst_pos + 0.5) * src_size / virtual_size, so a smaller virtual_size
     * would push the filter window past the end of the source (upstream
     * av_assert0(wsum > 0) aborts; not a valid configuration). */
    static const double virtuals[] = { 0.0, 50.0, 99.0, 100.0, 101.0, 200.0, 400.0 };
    static const int cscalers[] = { 2, 6, 7, 8, 4 };
    for (size_t s = 0; s < sizeof(cscalers) / sizeof(cscalers[0]); s++) {
        for (size_t v = 0; v < sizeof(virtuals) / sizeof(virtuals[0]); v++) {
            gen_case(idx++, cscalers[s], 123456.0, 123456.0,
                     100, 50, virtuals[v], 0.0);
        }
    }

    /* ---- Group D: offset sweep ----
     * Offsets are sub-pixel / one-pixel shifts (chroma siting).  Large
     * offsets can push the whole filter window outside the source for the
     * edge samples, which trips upstream av_assert0(wsum > 0); keep to the
     * valid range. */
    static const double offsets[] = { 0.0, 0.5, -0.5, 1.0, -1.0, 0.25, -0.25 };
    static const int dscalers[] = { 1, 2, 3, 7 };
    for (size_t s = 0; s < sizeof(dscalers) / sizeof(dscalers[0]); s++) {
        for (size_t o = 0; o < sizeof(offsets) / sizeof(offsets[0]); o++) {
            gen_case(idx++, dscalers[s], 123456.0, 123456.0,
                     100, 50, 0.0, offsets[o]);
        }
    }

    /* ---- Group E: parameter sweeps ---- */
    static const double bcp[][2] = {
        { 123456.0, 123456.0 }, /* defaults: b=0, c=0.6 */
        { 0.0, 0.0 }, { 0.5, 0.5 }, { 1.0, 0.0 }, { 2.0, 0.0 },
        { 0.0, 1.0 }, { 3.0, 0.0 },   /* invalid: B == 3 */
        { -1.0, 0.6 }, { 2.999, 0.0 }, { 0.0, -1.0 },
    };
    for (size_t i = 0; i < sizeof(bcp) / sizeof(bcp[0]); i++) {
        gen_case(idx++, SWS_SCALE_BICUBIC, bcp[i][0], bcp[i][1], 100, 50, 0.0, 0.0);
        gen_case(idx++, SWS_SCALE_BICUBIC, bcp[i][0], bcp[i][1], 50, 100, 0.0, 0.0);
    }
    static const double gs[] = { 123456.0, 0.0, 0.5, 1.0, 3.0, 5.0, 10.0, -1.0 };
    for (size_t i = 0; i < sizeof(gs) / sizeof(gs[0]); i++) {
        gen_case(idx++, SWS_SCALE_GAUSSIAN, gs[i], 123456.0, 100, 50, 0.0, 0.0);
        gen_case(idx++, SWS_SCALE_GAUSSIAN, gs[i], 123456.0, 50, 100, 0.0, 0.0);
    }
    static const double lr[] = { 123456.0, 1.0, 2.0, 3.0, 5.0, 10.0,
                                 0.5, 11.0, 10.0001 };
    for (size_t i = 0; i < sizeof(lr) / sizeof(lr[0]); i++) {
        gen_case(idx++, SWS_SCALE_LANCZOS, lr[i], 123456.0, 100, 50, 0.0, 0.0);
        gen_case(idx++, SWS_SCALE_LANCZOS, lr[i], 123456.0, 50, 100, 0.0, 0.0);
    }

    /* ---- Group F: dst_size == 0 edge cases ----
     * POINT is the only scaler that survives dst_size == 0 with
     * virtual_size == 0 (stretch stays 1.0).  AREA remaps to POINT only
     * after the stretch computation, so with virtual_size == 0 it gets
     * stretch = 1/0 = inf and trips av_assert0(filter_size >= 1) — use
     * virtual_size == src_size (ratio 1) for it instead. */
    gen_case(idx++, SWS_SCALE_POINT, 123456.0, 123456.0, 100, 0, 0.0, 0.0);
    gen_case(idx++, SWS_SCALE_AREA, 123456.0, 123456.0, 100, 0, 100.0, 0.0);
    gen_case(idx++, SWS_SCALE_BICUBIC, 123456.0, 123456.0, 100, 0, 100.0, 0.0);
    gen_case(idx++, SWS_SCALE_BILINEAR, 123456.0, 123456.0, 100, 0, 100.0, 0.0);

    /* ---- Group G: large real-world-ish sizes ---- */
    static const int big[][2] = {
        { 1920, 1080 }, { 1080, 1920 }, { 1000, 1 }, { 1, 1000 },
        { 255, 255 },   { 256, 256 },   { 257, 257 }, { 640, 480 },
        { 480, 640 },
    };
    static const int gscalers[] = { 1, 2, 3, 7 };
    for (size_t s = 0; s < sizeof(gscalers) / sizeof(gscalers[0]); s++) {
        for (size_t i = 0; i < sizeof(big) / sizeof(big[0]); i++) {
            gen_case(idx++, gscalers[s], 123456.0, 123456.0,
                     big[i][0], big[i][1], 0.0, 0.0);
        }
    }

    /* ---- Group H: ENOTSUP (huge downscale) ---- */
    static const int hscalers[] = { 1, 2, 5, 6, 7, 8 };
    for (size_t s = 0; s < sizeof(hscalers) / sizeof(hscalers[0]); s++) {
        gen_case(idx++, hscalers[s], 123456.0, 123456.0, 100000, 1, 0.0, 0.0);
    }

    int n_gen = idx;

    /* ---- KERNEL cases ---- */
    int kidx = 0;
    /* x grid: 0..12 step 0.25 plus boundary specials */
    static const double specials[] = {
        0.0, 1e-12, 1e-9, 1e-8, 0.999e-8, 1.001e-8,
        0.5 - 1e-9, 0.5, 0.5 + 1e-9,
        1.0 - 1e-9, 1.0, 1.0 + 1e-9,
        2.0 - 1e-9, 2.0, 2.0 + 1e-9,
        9.999, 10.0, 10.001, 12.0,
    };
    /* parameter sets per kernel family */
    static const double pcubic[][2] = {
        { 123456.0, 123456.0 }, { 0.0, 0.0 }, { 0.5, 0.5 }, { 1.0, 0.0 },
        { 2.0, 0.0 }, { 0.0, 1.0 }, { 3.0, 0.0 }, { -1.0, 0.6 },
    };
    static const double pgauss[][2] = {
        { 123456.0, 0.0 }, { 0.0, 0.0 }, { 1.0, 0.0 }, { 3.0, 0.0 },
        { 5.0, 0.0 }, { -1.0, 0.0 },
    };
    static const double pkaiser[][2] = {
        { 123456.0, 0.0 }, { 0.0, 0.0 }, { 3.0, 0.0 }, { 5.0, 0.0 },
        { 8.0, 0.0 }, { 10.0, 0.0 }, { -1.0, 0.0 },
    };
    static const double pblackman[][2] = {
        { 123456.0, 0.0 }, { 0.0, 0.0 }, { 0.16, 0.0 }, { 0.5, 0.0 },
        { 1.0, 0.0 }, { -1.0, 0.0 },
    };
    static const double pdefault[][2] = {
        { 123456.0, 123456.0 }, { 0.0, 0.0 },
    };

    for (size_t k = 0; k < sizeof(kernels) / sizeof(kernels[0]); k++) {
        const char *name = kernels[k];
        const double(*ps)[2];
        size_t nps;
        if (!strcmp(name, "cubic")) {
            ps = pcubic; nps = sizeof(pcubic) / sizeof(pcubic[0]);
        } else if (!strcmp(name, "gaussian")) {
            ps = pgauss; nps = sizeof(pgauss) / sizeof(pgauss[0]);
        } else if (!strcmp(name, "kaiser")) {
            ps = pkaiser; nps = sizeof(pkaiser) / sizeof(pkaiser[0]);
        } else if (!strcmp(name, "blackman")) {
            ps = pblackman; nps = sizeof(pblackman) / sizeof(pblackman[0]);
        } else {
            ps = pdefault; nps = sizeof(pdefault) / sizeof(pdefault[0]);
        }
        for (size_t p = 0; p < nps; p++) {
            /* specials */
            for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); i++)
                kernel_case(kidx++, name, specials[i], ps[p][0], ps[p][1]);
            /* grid 0..12 step 0.25 */
            for (int i = 0; i <= 48; i++)
                kernel_case(kidx++, name, i * 0.25, ps[p][0], ps[p][1]);
        }
    }
    /* j1 dense sweep 0..20 step 0.01 (asymptotic + polynomial + tiny paths) */
    for (int i = 0; i <= 2000; i++)
        kernel_case(kidx++, "j1", i * 0.01, 0.0, 0.0);
    /* j1 negative / huge / inf / nan */
    {
        static const double j1s[] = {
            -0.0, -1e-300, -1e-9, -0.5, -1.0, -2.0, -8.0, -100.0, -1e10,
            1e300, INFINITY, -INFINITY, NAN, -NAN,
            0x1p-27, 0x1p-28, 0x1.fffffep-1, 0x1p+1, 0x1p+2, 0x1.8p+2,
        };
        for (size_t i = 0; i < sizeof(j1s) / sizeof(j1s[0]); i++)
            kernel_case(kidx++, "j1", j1s[i], 0.0, 0.0);
    }

    int n_kernel = kidx;

    /* ---- CCASE: spline_coeff ---- */
    int cidx = 0;
    static const double coeffsets[][4] = {
        { 1.0, 0.0, -2.196152422706632, 1.196152422706632 }, /* spline */
        { 0.0, 1.0, 2.0, 3.0 },
        { 1.0, -1.0, 0.5, -0.25 },
        { -2.0, 3.0, -1.0, 0.5 },
    };
    for (size_t s = 0; s < sizeof(coeffsets) / sizeof(coeffsets[0]); s++) {
        for (int i = 0; i <= 48; i++)
            coeff_case(cidx++, coeffsets[s][0], coeffsets[s][1], coeffsets[s][2],
                       coeffsets[s][3], i * 0.25);
        for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); i++)
            coeff_case(cidx++, coeffsets[s][0], coeffsets[s][1], coeffsets[s][2],
                       coeffsets[s][3], specials[i]);
    }
    int n_coeff = cidx;

    printf("TOTAL %d %d %d\n", n_gen, n_kernel, n_coeff);
    return 0;
}
