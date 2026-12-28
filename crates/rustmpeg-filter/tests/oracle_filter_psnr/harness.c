/*
 * Oracle harness for libavfilter/psnr.c (FFmpeg release/9.1).
 *
 * Compiles the VERBATIM psnr.c / psnr.h copied next to this file against the
 * minimal config.h stub (ARCH_X86 0, HAVE_X86ASM 0 — identical to the
 * configured /home/vscode/ffmpeg9 tree at 08fe207, which is also what the
 * live /usr/local/bin/ffmpeg 9.1 was built from). The scalar C kernels are
 * the oracle.
 *
 * Generate the fixture:
 *
 *   gcc -O2 -fwrapv -I. harness.c psnr.c -o harness
 *   ./harness > ../../fixtures/psnr_oracle.txt
 *
 * Replay-verify a fixture through the C code:
 *
 *   ./harness --verify ../../fixtures/psnr_oracle.txt && echo OK
 *
 * Also built with -fsanitize=undefined -fno-sanitize-recover=all: clean,
 * byte-identical transcript. (AddressSanitizer cannot initialize in this
 * container — DEADLYSIGNAL during shadow-memory setup — so only UBSan was
 * run; the C code has no allocation/aliasing hazards beyond malloc + char
 * aliasing, which UBSan covers for the exercised arithmetic.)
 *
 * Case table (102 cases):
 *   A  dispatch boundary: bpp -100..255 across the `bpp > 8` edge, outw 17
 *   B  8-bit outw sweep 0..4096, rotating pattern pairs
 *   C  8-bit 19-pair pattern matrix at outw 33
 *   D  8-bit u32 accumulator wrap boundary: 66051/66052 at max error,
 *      131072-wide scale cases
 *   E  16-bit outw sweep 0..4096 (bpp 10), rotating pattern pairs
 *   F  16-bit 19-pair pattern matrix at outw 33 (bpp 16)
 *   G  16-bit 65536-wide scale cases (bpp 16)
 *
 * Patterns: zero, max, ramp (sample = index), alt (0/max alternating),
 * rand (splitmix64), imp (single max sample at index 0). Buffers are raw
 * native-endian bytes (u8 for bpp <= 8, u16 for bpp > 8).
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "psnr.h"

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

/* Fill the main/ref pair from the patterns; one shared PRNG stream, main
 * sample i then ref sample i, ascending. Deterministic per seed. */
static void fill_pair(int mainpat, int refpat, int outw, int is16, uint64_t seed,
                      uint8_t **main_out, uint8_t **ref_out)
{
    size_t nbytes = (size_t)outw * (is16 ? 2u : 1u);
    uint8_t *mainb = malloc(nbytes ? nbytes : 1);
    uint8_t *refb = malloc(nbytes ? nbytes : 1);
    if (!mainb || !refb) {
        fprintf(stderr, "oom\n");
        exit(1);
    }
    sm_state = seed;
    if (is16) {
        uint16_t *m16 = (uint16_t *)mainb;
        uint16_t *r16 = (uint16_t *)refb;
        for (int i = 0; i < outw; i++) {
            m16[i] = pat16(mainpat, i);
            r16[i] = pat16(refpat, i);
        }
    } else {
        for (int i = 0; i < outw; i++) {
            mainb[i] = pat8(mainpat, i);
            refb[i] = pat8(refpat, i);
        }
    }
    *main_out = mainb;
    *ref_out = refb;
}

static void run_case(int idx, int bpp, int outw, int mainpat, int refpat, uint64_t seed)
{
    int is16 = bpp > 8;
    size_t nbytes = (size_t)outw * (is16 ? 2u : 1u);
    uint8_t *mainb, *refb;
    fill_pair(mainpat, refpat, outw, is16, seed, &mainb, &refb);

    PSNRDSPContext dsp;
    ff_psnr_init(&dsp, bpp);
    uint64_t sse = dsp.sse_line(mainb, refb, outw);

    printf("CASE %d\n", idx);
    printf("bpp %d\n", bpp);
    printf("outw %d\n", outw);
    printf("main ");
    hexdump(mainb, nbytes);
    printf("\nref ");
    hexdump(refb, nbytes);
    printf("\nsse %016llx\n", (unsigned long long)sse);
    printf("END\n");

    free(mainb);
    free(refb);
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
    /* main/ref hex lines reach ~524 KB (131072 samples * 2 bytes * 2). */
    char line[1 << 20];
    int idx = -1, bpp = 0, outw = 0, failures = 0, cases = 0;
    size_t nbytes = 0;
    uint8_t *mainb = NULL, *refb = NULL;
    uint64_t want = 0;
    int have_main = 0, have_ref = 0;

    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = 0;
        if (!strncmp(line, "CASE ", 5)) {
            idx = atoi(line + 5);
            have_main = have_ref = 0;
        } else if (!strncmp(line, "bpp ", 4)) {
            bpp = atoi(line + 4);
        } else if (!strncmp(line, "outw ", 5)) {
            outw = atoi(line + 5);
        } else if (!strncmp(line, "main ", 5)) {
            nbytes = (size_t)outw * ((bpp > 8) ? 2u : 1u);
            free(mainb);
            mainb = malloc(nbytes ? nbytes : 1);
            if (!unhex(line + 5, mainb, nbytes)) {
                fprintf(stderr, "case %d: bad main hex\n", idx);
                failures++;
            }
            have_main = 1;
        } else if (!strncmp(line, "ref ", 4)) {
            free(refb);
            refb = malloc(nbytes ? nbytes : 1);
            if (!unhex(line + 4, refb, nbytes)) {
                fprintf(stderr, "case %d: bad ref hex\n", idx);
                failures++;
            }
            have_ref = 1;
        } else if (!strncmp(line, "sse ", 4)) {
            want = strtoull(line + 4, NULL, 16);
        } else if (!strcmp(line, "END")) {
            PSNRDSPContext dsp;
            ff_psnr_init(&dsp, bpp);
            uint64_t got = dsp.sse_line(mainb, refb, outw);
            cases++;
            if (!have_main || !have_ref || got != want) {
                fprintf(stderr, "case %d (bpp %d outw %d): got %016llx want %016llx\n",
                        idx, bpp, outw, (unsigned long long)got,
                        (unsigned long long)want);
                failures++;
            }
        }
        /* "PSNR_ORACLE 9.1" / "TOTAL n" header lines: ignored */
    }
    fclose(f);
    free(mainb);
    free(refb);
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

    static const int bpps[] = { -100, -1, 0, 1, 7, 8, 9, 10, 12, 14, 16, 17, 255 };
    static const int outws[] = {
        0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33,
        63, 64, 65, 100, 255, 256, 257, 1000, 4096
    };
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
    const int nbpps = (int)(sizeof(bpps) / sizeof(bpps[0]));
    const int noutws = (int)(sizeof(outws) / sizeof(outws[0]));
    const int npairs = (int)(sizeof(pairs) / sizeof(pairs[0]));
    int idx = 0;

    printf("PSNR_ORACLE 9.1\n");

    /* Group A: dispatch boundary (bpp > 8), outw 17, rand vs rand. */
    for (int k = 0; k < nbpps; k++)
        run_case(idx++, bpps[k], 17, PAT_RAND, PAT_RAND, UINT64_C(1000) + k);

    /* Group B: 8-bit outw sweep, rotating pattern pairs. */
    for (int k = 0; k < noutws; k++) {
        int p = k % npairs;
        run_case(idx++, 8, outws[k], pairs[p][0], pairs[p][1], UINT64_C(2000) + k);
    }

    /* Group C: 8-bit pattern matrix at outw 33. */
    for (int p = 0; p < npairs; p++)
        run_case(idx++, 8, 33, pairs[p][0], pairs[p][1], UINT64_C(3000) + p);

    /* Group D: 8-bit u32 wrap boundary (66051/66052) and scale. */
    run_case(idx++, 8, 66051, PAT_MAX, PAT_ZERO, UINT64_C(4001));
    run_case(idx++, 8, 66052, PAT_MAX, PAT_ZERO, UINT64_C(4002));
    run_case(idx++, 8, 66052, PAT_ALT, PAT_ZERO, UINT64_C(4003));
    run_case(idx++, 8, 131072, PAT_MAX, PAT_ZERO, UINT64_C(4004));
    run_case(idx++, 8, 131072, PAT_RAND, PAT_RAND, UINT64_C(4005));

    /* Group E: 16-bit outw sweep (bpp 10), rotating pattern pairs. */
    for (int k = 0; k < noutws; k++) {
        int p = (k + 7) % npairs;
        run_case(idx++, 10, outws[k], pairs[p][0], pairs[p][1], UINT64_C(5000) + k);
    }

    /* Group F: 16-bit pattern matrix at outw 33 (bpp 16). */
    for (int p = 0; p < npairs; p++)
        run_case(idx++, 16, 33, pairs[p][0], pairs[p][1], UINT64_C(6000) + p);

    /* Group G: 16-bit scale (bpp 16). */
    run_case(idx++, 16, 65536, PAT_MAX, PAT_ZERO, UINT64_C(7001));
    run_case(idx++, 16, 65536, PAT_RAND, PAT_RAND, UINT64_C(7002));

    printf("TOTAL %d\n", idx);
    return 0;
}
