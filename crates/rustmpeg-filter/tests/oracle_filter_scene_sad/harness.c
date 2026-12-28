/*
 * Oracle harness for libavfilter/scene_sad.c (FFmpeg release/9.1).
 *
 * Compiles the VERBATIM scene_sad.c / scene_sad.h copied next to this file
 * (byte-identical to the configured /home/vscode/ffmpeg9 tree at 08fe207,
 * md5 caf23f25907f272c0af2fb70ca6ab973 / ec60660724d907da9a1be2a1e13aa7bb,
 * which is also what the live /usr/local/bin/ffmpeg 9.1 was built from)
 * against the minimal avfilter.h / config.h stubs (ARCH_X86 0,
 * HAVE_X86ASM 0 — the build is --disable-asm), so the scalar C kernels are
 * the oracle.
 *
 * Generate the fixture:
 *
 *   gcc -O2 -fwrapv -Wall -Wextra -I. harness.c scene_sad.c -o harness
 *   ./harness > ../fixtures/scene_sad_oracle.txt
 *
 * Replay-verify a fixture through the C code:
 *
 *   ./harness --verify ../fixtures/scene_sad_oracle.txt && echo OK
 *
 * Also built with -fsanitize=undefined -fno-sanitize-recover=all: clean,
 * byte-identical transcript (no exercised UB — all u16 reads are 2-byte
 * aligned because the 16-bit row step 2*(stride/2) is always even, and the
 * unsigned accumulator wraps by definition).
 *
 * Case table:
 *   A  dispatch boundary: depth -100..1000 across the <=8 / <=16 / NULL edges
 *   B  8-bit width/height/stride sweeps (tight, padded, odd, zero,
 *      overlapping strides), asymmetric strides, negative/zero dims,
 *      direct ff_scene_sad_c calls, u64-accumulator scale (stride 0)
 *   C  8-bit 19-pair pattern matrix at width 33
 *   E  16-bit width/height/stride sweeps incl. ODD byte strides (the
 *      stride /= 2 truncation trap), asymmetric strides, negative/zero
 *      dims, direct ff_scene_sad16_c calls, u64-accumulator scale
 *   F  16-bit 19-pair pattern matrix at width 33, even and odd strides
 *   G  16-bit depth variants 10/12/14 (same kernel as 16)
 *
 * Patterns: zero, max, ramp (sample = index truncated to the sample width),
 * alt (0/max alternating), rand (splitmix64), imp (single max sample at
 * index 0). Buffers are raw native-endian bytes (u8 for the 8-bit kernel,
 * u16 for the 16-bit one), sized exactly for the kernel that runs so every
 * read stays in bounds.
 *
 * Fixture record format:
 *
 *   CASE <idx>
 *   mode <0|1|2>       # 0 = ff_scene_sad_get_fn(depth) dispatch,
 *                      # 1 = direct ff_scene_sad_c, 2 = direct ff_scene_sad16_c
 *   depth <int>        # dispatch argument (informational for modes 1/2)
 *   kern <0|8|16>      # kernel that ran (0 = NULL, nothing called)
 *   width <int>        # ptrdiff_t, may be negative
 *   height <int>
 *   stride1 <int>      # BYTE strides (ptrdiff_t, >= 0)
 *   stride2 <int>
 *   src1 <hex>         # full plane buffer
 *   src2 <hex>
 *   sum <16 hex>       # *sum after the call
 *   END
 *   TOTAL <n>
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "scene_sad.h"

/* ---- splitmix64: deterministic PRNG for the RAND patterns ---- */
static uint64_t sm_state;

static uint64_t splitmix64(void)
{
    uint64_t z = (sm_state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

enum {
    PAT_ZERO = 0, /* all zero */
    PAT_MAX,      /* all max (0xff / 0xffff) */
    PAT_RAMP,     /* sample = index (truncated to the sample width) */
    PAT_ALT,      /* alternating 0 / max */
    PAT_RAND,     /* splitmix64-derived */
    PAT_IMP,      /* single max sample at index 0, rest zero */
    PAT_NB
};

static uint8_t pat8(int pat, int i)
{
    switch (pat) {
    case PAT_ZERO: return 0x00;
    case PAT_MAX:  return 0xff;
    case PAT_RAMP: return (uint8_t)i;
    case PAT_ALT:  return (i & 1) ? 0xff : 0x00;
    case PAT_RAND: return (uint8_t)(splitmix64() >> 24);
    case PAT_IMP:  return i == 0 ? 0xff : 0x00;
    }
    return 0;
}

static uint16_t pat16(int pat, int i)
{
    switch (pat) {
    case PAT_ZERO: return 0x0000;
    case PAT_MAX:  return 0xffff;
    case PAT_RAMP: return (uint16_t)i;
    case PAT_ALT:  return (i & 1) ? 0xffff : 0x0000;
    case PAT_RAND: return (uint16_t)(splitmix64() >> 16);
    case PAT_IMP:  return i == 0 ? 0xffff : 0x0000;
    }
    return 0;
}

static void hexdump(const uint8_t *buf, size_t n)
{
    for (size_t i = 0; i < n; i++)
        printf("%02x", buf[i]);
}

/* Allocate + fill one plane buffer for the kernel that will run (is16).
 * The size is exactly the highest byte the kernel can read:
 *   8-bit:  (height - 1) * stride + width
 *   16-bit: (height - 1) * 2 * (stride / 2) + 2 * width   (C stride /= 2)
 * For width <= 0 or height <= 0 nothing is read; a small 64-byte buffer is
 * used so the fixture still carries deterministic bytes.
 */
static uint8_t *make_plane(int pat, ptrdiff_t width, ptrdiff_t height,
                           ptrdiff_t stride, int is16, uint64_t seed,
                           size_t *nbytes_out)
{
    size_t nbytes;
    if (width <= 0 || height <= 0) {
        nbytes = 64;
    } else if (is16) {
        ptrdiff_t byte_step = 2 * (stride / 2);
        nbytes = (size_t)((height - 1) * byte_step + 2 * width);
    } else {
        nbytes = (size_t)((height - 1) * stride + width);
    }
    uint8_t *buf = malloc(nbytes ? nbytes : 1);
    if (!buf) {
        fprintf(stderr, "oom\n");
        exit(1);
    }
    sm_state = seed;
    if (is16) {
        uint16_t *w = (uint16_t *)buf;
        for (size_t i = 0; i < nbytes / 2; i++)
            w[i] = pat16(pat, (int)i);
    } else {
        for (size_t i = 0; i < nbytes; i++)
            buf[i] = pat8(pat, (int)i);
    }
    *nbytes_out = nbytes;
    return buf;
}

static void run_case(int idx, int mode, int depth,
                     ptrdiff_t width, ptrdiff_t height,
                     ptrdiff_t stride1, ptrdiff_t stride2,
                     int pat1, int pat2, uint64_t seed)
{
    /* Size the buffers for the kernel that will actually run. */
    int is16;
    if (mode == 1) {
        is16 = 0;
    } else if (mode == 2) {
        is16 = 1;
    } else {
        ff_scene_sad_fn fn = ff_scene_sad_get_fn(depth);
        is16 = (fn == ff_scene_sad16_c);
    }
    size_t n1, n2;
    uint8_t *b1 = make_plane(pat1, width, height, stride1, is16, seed, &n1);
    uint8_t *b2 = make_plane(pat2, width, height, stride2, is16,
                             seed ^ UINT64_C(0x9e3779b97f4a7c15), &n2);

    ff_scene_sad_fn fn = NULL;
    if (mode == 0)
        fn = ff_scene_sad_get_fn(depth);
    else if (mode == 1)
        fn = ff_scene_sad_c;
    else
        fn = ff_scene_sad16_c;

    uint64_t sum = 0;
    if (fn)
        fn(b1, stride1, b2, stride2, width, height, &sum);

    int kern = fn == ff_scene_sad_c ? 8 : fn == ff_scene_sad16_c ? 16 : 0;

    printf("CASE %d\n", idx);
    printf("mode %d\n", mode);
    printf("depth %d\n", depth);
    printf("kern %d\n", kern);
    printf("width %lld\n", (long long)width);
    printf("height %lld\n", (long long)height);
    printf("stride1 %lld\n", (long long)stride1);
    printf("stride2 %lld\n", (long long)stride2);
    printf("src1 ");
    hexdump(b1, n1);
    printf("\nsrc2 ");
    hexdump(b2, n2);
    printf("\nsum %016llx\n", (unsigned long long)sum);
    printf("END\n");

    free(b1);
    free(b2);
}

/* ---- fixture replay verifier ---- */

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

static int verify(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        return 2;
    }
    /* src hex lines reach ~262 KB (65536-sample planes). */
    char line[1 << 20];
    int idx = -1, mode = 0, depth = 0, kern = 0, failures = 0, cases = 0;
    long long width = 0, height = 0, stride1 = 0, stride2 = 0;
    uint8_t *b1 = NULL, *b2 = NULL;
    size_t n1 = 0, n2 = 0;
    uint64_t want = 0;
    int have1 = 0, have2 = 0;

    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = 0;
        if (!strncmp(line, "CASE ", 5)) {
            idx = atoi(line + 5);
            have1 = have2 = 0;
        } else if (!strncmp(line, "mode ", 5)) {
            mode = atoi(line + 5);
        } else if (!strncmp(line, "depth ", 6)) {
            depth = atoi(line + 6);
        } else if (!strncmp(line, "kern ", 5)) {
            kern = atoi(line + 5);
        } else if (!strncmp(line, "width ", 6)) {
            width = strtoll(line + 6, NULL, 10);
        } else if (!strncmp(line, "height ", 7)) {
            height = strtoll(line + 7, NULL, 10);
        } else if (!strncmp(line, "stride1 ", 8)) {
            stride1 = strtoll(line + 8, NULL, 10);
        } else if (!strncmp(line, "stride2 ", 8)) {
            stride2 = strtoll(line + 8, NULL, 10);
        } else if (!strncmp(line, "src1 ", 5)) {
            n1 = strlen(line + 5) / 2;
            free(b1);
            b1 = malloc(n1 ? n1 : 1);
            if (!unhex(line + 5, b1, n1)) {
                fprintf(stderr, "case %d: bad src1 hex\n", idx);
                failures++;
            }
            have1 = 1;
        } else if (!strncmp(line, "src2 ", 5)) {
            n2 = strlen(line + 5) / 2;
            free(b2);
            b2 = malloc(n2 ? n2 : 1);
            if (!unhex(line + 5, b2, n2)) {
                fprintf(stderr, "case %d: bad src2 hex\n", idx);
                failures++;
            }
            have2 = 1;
        } else if (!strncmp(line, "sum ", 4)) {
            want = strtoull(line + 4, NULL, 16);
        } else if (!strcmp(line, "END")) {
            ff_scene_sad_fn fn = NULL;
            if (mode == 0) {
                fn = ff_scene_sad_get_fn(depth);
                int k = fn == ff_scene_sad_c ? 8 : fn == ff_scene_sad16_c ? 16 : 0;
                if (k != kern) {
                    fprintf(stderr, "case %d: dispatch kern %d want %d\n",
                            idx, k, kern);
                    failures++;
                }
            } else if (mode == 1) {
                fn = ff_scene_sad_c;
                if (kern != 8) {
                    fprintf(stderr, "case %d: mode 1 kern %d\n", idx, kern);
                    failures++;
                }
            } else if (mode == 2) {
                fn = ff_scene_sad16_c;
                if (kern != 16) {
                    fprintf(stderr, "case %d: mode 2 kern %d\n", idx, kern);
                    failures++;
                }
            } else {
                fprintf(stderr, "case %d: bad mode %d\n", idx, mode);
                failures++;
            }
            uint64_t got = 0;
            if (fn)
                fn(b1, (ptrdiff_t)stride1, b2, (ptrdiff_t)stride2,
                   (ptrdiff_t)width, (ptrdiff_t)height, &got);
            if (!have1 || !have2 || got != want) {
                fprintf(stderr, "case %d (mode %d depth %d w %lld h %lld): "
                        "got %016llx want %016llx\n",
                        idx, mode, depth, width, height,
                        (unsigned long long)got, (unsigned long long)want);
                failures++;
            }
            cases++;
        }
        /* "SCENE_SAD_ORACLE 9.1" / "TOTAL n" header lines: ignored */
    }
    fclose(f);
    free(b1);
    free(b2);
    printf("VERIFY %d cases, %d failures\n", cases, failures);
    return failures ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (argc == 3 && !strcmp(argv[1], "--verify"))
        return verify(argv[2]);
    if (argc != 1) {
        fprintf(stderr, "usage: %s [--verify fixture]\n", argv[0]);
        return 2;
    }

    static const int depths[] = {
        -100, -1, 0, 1, 7, 8, 9, 10, 12, 14, 16, 17, 32, 64, 255, 1000
    };
    static const int widths[] = {
        0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33,
        63, 64, 65, 100, 255, 256, 257, 1000
    };
    static const int heights[] = { 0, 1, 2, 3, 5, 8, 16, 17, 33 };
    static const int strides[] = { 0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 16, 33, 100 };
    static const int pairs[][2] = {
        { PAT_ZERO, PAT_ZERO }, { PAT_MAX, PAT_MAX },
        { PAT_ZERO, PAT_MAX },  { PAT_MAX, PAT_ZERO },
        { PAT_RAMP, PAT_RAMP }, { PAT_RAMP, PAT_ZERO },
        { PAT_RAMP, PAT_MAX },  { PAT_ALT, PAT_ALT },
        { PAT_ALT, PAT_ZERO },  { PAT_ALT, PAT_MAX },
        { PAT_RAND, PAT_RAND }, { PAT_RAND, PAT_ZERO },
        { PAT_ZERO, PAT_RAND }, { PAT_RAND, PAT_MAX },
        { PAT_MAX, PAT_RAND },  { PAT_IMP, PAT_ZERO },
        { PAT_IMP, PAT_MAX },   { PAT_ZERO, PAT_IMP },
        { PAT_MAX, PAT_IMP },
    };
    const int ndepths = (int)(sizeof(depths) / sizeof(depths[0]));
    const int nwidths = (int)(sizeof(widths) / sizeof(widths[0]));
    const int nheights = (int)(sizeof(heights) / sizeof(heights[0]));
    const int nstrides = (int)(sizeof(strides) / sizeof(strides[0]));
    const int npairs = (int)(sizeof(pairs) / sizeof(pairs[0]));
    int idx = 0;

    printf("SCENE_SAD_ORACLE 9.1\n");

    /* Group A: dispatch boundary (depth <= 8 / <= 16 / NULL), 4x2 stride 8. */
    for (int k = 0; k < ndepths; k++)
        run_case(idx++, 0, depths[k], 4, 2, 8, 8,
                 PAT_RAND, PAT_RAND, UINT64_C(1000) + k);

    /* Group B: 8-bit width sweep, tight stride, rotating heights/pairs. */
    for (int k = 0; k < nwidths; k++) {
        int h = heights[(k * 7 + 3) % nheights];
        int p = k % npairs;
        run_case(idx++, 0, 8, widths[k], h, widths[k], widths[k],
                 pairs[p][0], pairs[p][1], UINT64_C(2000) + k);
    }

    /* Group B2: 8-bit height sweep at width 8. */
    for (int k = 0; k < nheights; k++) {
        int p = (k + 5) % npairs;
        run_case(idx++, 0, 8, 8, heights[k], 8, 8,
                 pairs[p][0], pairs[p][1], UINT64_C(2100) + k);
    }

    /* Group B3: 8-bit stride sweep at width 8, height 4 (0, odd, tight,
     * overlapping, padded). */
    for (int k = 0; k < nstrides; k++) {
        int p = (k + 11) % npairs;
        run_case(idx++, 0, 8, 8, 4, strides[k], strides[k],
                 pairs[p][0], pairs[p][1], UINT64_C(2200) + k);
    }

    /* Group B4: 8-bit asymmetric strides. */
    run_case(idx++, 0, 8, 16, 5, 16, 20, PAT_RAND, PAT_RAND, UINT64_C(2301));
    run_case(idx++, 0, 8, 16, 5, 20, 16, PAT_RAND, PAT_RAND, UINT64_C(2302));
    run_case(idx++, 0, 8, 16, 5, 0, 16, PAT_ALT, PAT_ZERO, UINT64_C(2303));
    run_case(idx++, 0, 8, 16, 5, 16, 0, PAT_ALT, PAT_ZERO, UINT64_C(2304));
    run_case(idx++, 0, 8, 16, 5, 3, 5, PAT_RAMP, PAT_MAX, UINT64_C(2305));

    /* Group B5: 8-bit negative / zero dimensions (loops never run). */
    run_case(idx++, 0, 8, -1, 5, 8, 8, PAT_MAX, PAT_ZERO, UINT64_C(2401));
    run_case(idx++, 0, 8, 5, -1, 8, 8, PAT_MAX, PAT_ZERO, UINT64_C(2402));
    run_case(idx++, 0, 8, -3, -2, 8, 8, PAT_MAX, PAT_ZERO, UINT64_C(2403));
    run_case(idx++, 0, 8, 0, 0, 8, 8, PAT_MAX, PAT_ZERO, UINT64_C(2404));
    run_case(idx++, 0, 8, 0, 5, 8, 8, PAT_MAX, PAT_ZERO, UINT64_C(2405));
    run_case(idx++, 0, 8, 5, 0, 8, 8, PAT_MAX, PAT_ZERO, UINT64_C(2406));

    /* Group B6: direct ff_scene_sad_c with a depth that would dispatch
     * elsewhere (pins the 8-bit kernel independent of dispatch). */
    run_case(idx++, 1, 16, 33, 5, 40, 40, PAT_RAND, PAT_RAND, UINT64_C(2501));
    run_case(idx++, 1, 1000, 33, 5, 40, 40, PAT_ALT, PAT_MAX, UINT64_C(2502));

    /* Group B7: 8-bit u64-accumulator scale. Stride 0 keeps the buffer tiny
     * while width*height*255 exceeds 2^32 (a u32 accumulator would wrap). */
    run_case(idx++, 0, 8, 65536, 258, 0, 0, PAT_MAX, PAT_ZERO, UINT64_C(2601));
    run_case(idx++, 0, 8, 65536, 258, 0, 0, PAT_RAND, PAT_RAND, UINT64_C(2602));
    run_case(idx++, 0, 8, 1, 100000, 0, 0, PAT_MAX, PAT_ZERO, UINT64_C(2603));
    run_case(idx++, 0, 8, 65536, 1, 65536, 65536, PAT_RAMP, PAT_MAX, UINT64_C(2604));

    /* Group C: 8-bit 19-pair pattern matrix at width 33. */
    for (int p = 0; p < npairs; p++)
        run_case(idx++, 0, 8, 33, 5, 40, 40,
                 pairs[p][0], pairs[p][1], UINT64_C(3000) + p);

    /* Group E: 16-bit width sweep, tight stride (2*width bytes). */
    for (int k = 0; k < nwidths; k++) {
        int h = heights[(k * 5 + 1) % nheights];
        int p = (k + 3) % npairs;
        run_case(idx++, 0, 16, widths[k], h, 2 * widths[k], 2 * widths[k],
                 pairs[p][0], pairs[p][1], UINT64_C(5000) + k);
    }

    /* Group E2: 16-bit height sweep at width 8. */
    for (int k = 0; k < nheights; k++) {
        int p = (k + 9) % npairs;
        run_case(idx++, 0, 16, 8, heights[k], 16, 16,
                 pairs[p][0], pairs[p][1], UINT64_C(5100) + k);
    }

    /* Group E3: 16-bit stride sweep at width 8, height 4 — ODD byte strides
     * exercise the stride /= 2 truncation trap (step = 2*(stride/2)). */
    for (int k = 0; k < nstrides; k++) {
        int p = (k + 13) % npairs;
        run_case(idx++, 0, 16, 8, 4, strides[k], strides[k],
                 pairs[p][0], pairs[p][1], UINT64_C(5200) + k);
    }

    /* Group E4: 16-bit asymmetric strides. */
    run_case(idx++, 0, 16, 16, 5, 32, 40, PAT_RAND, PAT_RAND, UINT64_C(5301));
    run_case(idx++, 0, 16, 16, 5, 40, 32, PAT_RAND, PAT_RAND, UINT64_C(5302));
    run_case(idx++, 0, 16, 16, 5, 0, 32, PAT_ALT, PAT_ZERO, UINT64_C(5303));
    run_case(idx++, 0, 16, 16, 5, 32, 0, PAT_ALT, PAT_ZERO, UINT64_C(5304));
    run_case(idx++, 0, 16, 16, 5, 9, 11, PAT_RAMP, PAT_MAX, UINT64_C(5305));

    /* Group E5: 16-bit negative / zero dimensions. */
    run_case(idx++, 0, 16, -1, 5, 16, 16, PAT_MAX, PAT_ZERO, UINT64_C(5401));
    run_case(idx++, 0, 16, 5, -1, 16, 16, PAT_MAX, PAT_ZERO, UINT64_C(5402));
    run_case(idx++, 0, 16, -3, -2, 16, 16, PAT_MAX, PAT_ZERO, UINT64_C(5403));
    run_case(idx++, 0, 16, 0, 0, 16, 16, PAT_MAX, PAT_ZERO, UINT64_C(5404));
    run_case(idx++, 0, 16, 0, 5, 16, 16, PAT_MAX, PAT_ZERO, UINT64_C(5405));
    run_case(idx++, 0, 16, 5, 0, 16, 16, PAT_MAX, PAT_ZERO, UINT64_C(5406));

    /* Group E6: direct ff_scene_sad16_c with a depth that would dispatch
     * elsewhere (pins the 16-bit kernel independent of dispatch). */
    run_case(idx++, 2, 8, 33, 5, 70, 70, PAT_RAND, PAT_RAND, UINT64_C(5501));
    run_case(idx++, 2, 1, 33, 5, 70, 70, PAT_ALT, PAT_MAX, UINT64_C(5502));

    /* Group E7: 16-bit u64-accumulator scale (stride 0). */
    run_case(idx++, 0, 16, 256, 257, 0, 0, PAT_MAX, PAT_ZERO, UINT64_C(5601));
    run_case(idx++, 0, 16, 1024, 1024, 0, 0, PAT_RAND, PAT_RAND, UINT64_C(5602));
    run_case(idx++, 0, 16, 1, 100000, 0, 0, PAT_MAX, PAT_ZERO, UINT64_C(5603));
    run_case(idx++, 0, 16, 32768, 1, 65536, 65536, PAT_RAMP, PAT_MAX, UINT64_C(5604));

    /* Group F: 16-bit 19-pair pattern matrix at width 33, even stride 70
     * and odd stride 71 (halves to 35 elements = 70 bytes/row). */
    for (int p = 0; p < npairs; p++)
        run_case(idx++, 0, 16, 33, 5, 70, 70,
                 pairs[p][0], pairs[p][1], UINT64_C(6000) + p);
    for (int p = 0; p < npairs; p++)
        run_case(idx++, 0, 16, 33, 5, 71, 71,
                 pairs[p][0], pairs[p][1], UINT64_C(6100) + p);

    /* Group G: 16-bit depth variants 10/12/14 (same kernel as 16). */
    run_case(idx++, 0, 10, 33, 5, 70, 70, PAT_RAND, PAT_RAND, UINT64_C(7001));
    run_case(idx++, 0, 12, 33, 5, 70, 70, PAT_RAND, PAT_RAND, UINT64_C(7002));
    run_case(idx++, 0, 14, 33, 5, 70, 70, PAT_RAND, PAT_RAND, UINT64_C(7003));

    printf("TOTAL %d\n", idx);
    return 0;
}
