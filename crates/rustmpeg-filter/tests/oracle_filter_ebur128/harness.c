/*
 * C oracle harness for libavfilter/ebur128.c (FFmpeg release/9.1).
 *
 * The verbatim upstream ebur128.c (downloaded from
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/ebur128.c,
 * byte-identical to the copy committed next to this file) is #included so
 * the file-scope static histogram tables are visible, and the harness is
 * linked against the FFmpeg 9.1 static libavutil installed in
 * /home/vscode/ffmpeg9-inst (--disable-asm --enable-static).
 *
 * Build (paths match the swarm image):
 *
 *   mkdir -p /tmp/opencode/ebur128
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9/libavfilter \
 *       -o /tmp/opencode/ebur128/harness harness.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lpthread
 *
 * Run (replay-verify the fixture; stdout is a byte-for-byte echo of every
 * record, so `diff` against the fixture must be empty):
 *
 *   /tmp/opencode/ebur128/harness ../fixtures/ebur128_oracle.txt \
 *       > /tmp/opencode/ebur128/replayed.txt
 *   diff ../fixtures/ebur128_oracle.txt /tmp/opencode/ebur128/replayed.txt
 *
 * The harness re-executes *every* record of the fixture through the real C
 * code and checks every field:
 *
 *   VER/SC/ENDSC   echoed.
 *   HISTE/HISTB    histogram_energies[i] / histogram_energy_boundaries[i]
 *                  raw IEEE-754 bits (the tables are initialised explicitly
 *                  because these records precede the first INIT).
 *   INIT           ff_ebur128_init() success/failure flag.
 *   SECH           ff_ebur128_set_channel() return code.
 *   ADD            the deterministic sample stream is regenerated with the
 *                  same splitmix64/FNV-1a recipe the Rust replay uses; the
 *                  FNV-1a hash of the sample bits must match the recorded
 *                  hash, then the samples are fed to
 *                  ff_ebur128_add_frames_double().
 *   GLOBAL/SHORT/  the query return code and the raw bits of `out`
 *   LRA/REL        (pre-seeded with the SENTINEL -1234.5678 so unwritten
 *                  outputs are visible).
 *   PEAK/PEAKX     ff_ebur128_sample_peak() return code + out bits.
 *   LRAM           ff_ebur128_loudness_range_multiple() return code + out
 *                  bits (-1 in the slot list means a NULL state).
 *   DST            ff_ebur128_destroy().
 *
 * Exit status is 0 iff every record verified; mismatches are reported on
 * stderr.  This is a replay-verifier rather than a from-scratch generator:
 * the fixture's scenario parameters (INIT/ADD/SECH/...) are the inputs, and
 * the C code recomputes every expected output bit, so any edit to the
 * fixture that is not faithful to the C source is caught.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#include "ebur128.c"

#define SENTINEL (-1234.5678)

static FFEBUR128State *slots[8];
static uint64_t abs_idx[8];

static uint64_t splitmix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static double bits_to_double(uint64_t b)
{
    double v;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static uint64_t double_to_bits(double v)
{
    uint64_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

/* 1:1 with the Rust replay's gen_sample. */
static double gen_sample(int sig, uint64_t p1, uint64_t p2, uint64_t s,
                         uint64_t seed)
{
    switch (sig) {
    case 0:
        return 0.0;
    case 1: {
        uint64_t r = splitmix64(seed ^ (s * 0x9e3779b97f4a7c15ULL));
        return (double)(r >> 11) / 9007199254740992.0 * 2.0 - 1.0;
    }
    case 2:
        return bits_to_double(p1);
    case 3:
        return (s & 1) ? -bits_to_double(p1) : bits_to_double(p1);
    case 4:
        return (s % p1 == 0) ? bits_to_double(p2) : 0.0;
    case 5:
        return (double)(s % p1) / (double)p1 * 2.0 - 1.0;
    case 6: {
        uint64_t b = (s % 2000) + 1;
        if (s & 1)
            b |= 0x8000000000000000ULL;
        return bits_to_double(b);
    }
    case 7:
        return (s % p1 < p1 / 2) ? bits_to_double(p2) : -bits_to_double(p2);
    case 8: {
        uint64_t r = splitmix64(seed ^ (s * 0x9e3779b97f4a7c15ULL));
        return ((double)(r >> 11) / 9007199254740992.0 * 2.0 - 1.0) * 1e-30;
    }
    default:
        return 0.0;
    }
}

static int errors;

static void mismatch(const char *what, const char *line)
{
    fprintf(stderr, "MISMATCH %s: %s\n", what, line);
    errors++;
}

int main(int argc, char **argv)
{
    FILE *f;
    char line[8192];
    unsigned long nrec = 0;

    if (argc < 2) {
        fprintf(stderr, "usage: %s fixture\n", argv[0]);
        return 2;
    }
    f = fopen(argv[1], "r");
    if (!f) {
        perror(argv[1]);
        return 2;
    }

    /* The HISTE/HISTB records precede the first INIT, so initialise the
     * tables explicitly (ff_thread_once will redo it idempotently). */
    init_histogram();

    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        char *copy, *save = NULL, *tok[64];
        int nt = 0;

        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = 0;
        nrec++;

        copy = strdup(line);
        for (char *p = strtok_r(copy, " ", &save); p && nt < 64;
             p = strtok_r(NULL, " ", &save))
            tok[nt++] = p;

        if (nt == 0) {
            free(copy);
            continue;
        }

        if (!strcmp(tok[0], "VER") || !strcmp(tok[0], "SC") ||
            !strcmp(tok[0], "ENDSC")) {
            /* echo */
        } else if (!strcmp(tok[0], "HISTE")) {
            int i = atoi(tok[1]);
            uint64_t want = strtoull(tok[2], NULL, 16);
            uint64_t got = double_to_bits(histogram_energies[i]);
            if (got != want)
                mismatch("HISTE", line);
        } else if (!strcmp(tok[0], "HISTB")) {
            int i = atoi(tok[1]);
            uint64_t want = strtoull(tok[2], NULL, 16);
            uint64_t got = double_to_bits(histogram_energy_boundaries[i]);
            if (got != want)
                mismatch("HISTB", line);
        } else if (!strcmp(tok[0], "INIT")) {
            int slot = atoi(tok[1]);
            unsigned int ch = (unsigned int)strtoul(tok[2], NULL, 10);
            unsigned long sr = strtoul(tok[3], NULL, 10);
            unsigned long win = strtoul(tok[4], NULL, 10);
            int mode = atoi(tok[5]);
            int want_ok = atoi(tok[6]);
            FFEBUR128State *st = ff_ebur128_init(ch, sr, win, mode);
            slots[slot] = st;
            abs_idx[slot] = 0;
            if ((st != NULL) != want_ok)
                mismatch("INIT ok", line);
        } else if (!strcmp(tok[0], "SECH")) {
            int slot = atoi(tok[1]);
            unsigned int n = (unsigned int)strtoul(tok[2], NULL, 10);
            int val = atoi(tok[3]);
            int want = atoi(tok[4]);
            int ret = ff_ebur128_set_channel(slots[slot], n, val);
            if (ret != want)
                mismatch("SECH ret", line);
        } else if (!strcmp(tok[0], "ADD")) {
            int slot = atoi(tok[1]);
            size_t frames = (size_t)strtoull(tok[2], NULL, 10);
            int sig = atoi(tok[3]);
            uint64_t p1 = strtoull(tok[4], NULL, 10);
            uint64_t p2 = strtoull(tok[5], NULL, 10);
            uint64_t seed = strtoull(tok[6], NULL, 10);
            uint64_t want_hash = strtoull(tok[7], NULL, 16);
            size_t channels = slots[slot]->channels;
            size_t n = frames * channels;
            double *buf = malloc((n ? n : 1) * sizeof(double));
            uint64_t h = 0xcbf29ce484222325ULL;
            for (size_t k = 0; k < n; k++) {
                double v = gen_sample(sig, p1, p2, abs_idx[slot] + k, seed);
                buf[k] = v;
                h ^= double_to_bits(v);
                h *= 0x100000001b3ULL;
            }
            if (h != want_hash)
                mismatch("ADD hash", line);
            ff_ebur128_add_frames_double(slots[slot], buf, frames);
            abs_idx[slot] += n;
            free(buf);
        } else if (!strcmp(tok[0], "GLOBAL") || !strcmp(tok[0], "SHORT") ||
                   !strcmp(tok[0], "LRA") || !strcmp(tok[0], "REL")) {
            int slot = atoi(tok[1]);
            int want_ret = atoi(tok[2]);
            uint64_t want_bits = strtoull(tok[3], NULL, 16);
            double out = SENTINEL;
            int ret;
            if (!strcmp(tok[0], "GLOBAL"))
                ret = ff_ebur128_loudness_global(slots[slot], &out);
            else if (!strcmp(tok[0], "SHORT"))
                ret = ff_ebur128_loudness_shortterm(slots[slot], &out);
            else if (!strcmp(tok[0], "LRA"))
                ret = ff_ebur128_loudness_range(slots[slot], &out);
            else
                ret = ff_ebur128_relative_threshold(slots[slot], &out);
            if (ret != want_ret)
                mismatch("query ret", line);
            if (double_to_bits(out) != want_bits)
                mismatch("query bits", line);
        } else if (!strcmp(tok[0], "PEAK")) {
            int slot = atoi(tok[1]);
            unsigned int ch = (unsigned int)strtoul(tok[2], NULL, 10);
            int want_ret = atoi(tok[3]);
            uint64_t want_bits = strtoull(tok[4], NULL, 16);
            double out = SENTINEL;
            int ret = ff_ebur128_sample_peak(slots[slot], ch, &out);
            if (ret != want_ret)
                mismatch("PEAK ret", line);
            if (double_to_bits(out) != want_bits)
                mismatch("PEAK bits", line);
        } else if (!strcmp(tok[0], "PEAKX")) {
            int slot = atoi(tok[1]);
            int want_ret = atoi(tok[2]);
            uint64_t want_bits = strtoull(tok[3], NULL, 16);
            double out = SENTINEL;
            int ret = ff_ebur128_sample_peak(slots[slot],
                                             slots[slot]->channels, &out);
            if (ret != want_ret)
                mismatch("PEAKX ret", line);
            if (double_to_bits(out) != want_bits)
                mismatch("PEAKX bits", line);
        } else if (!strcmp(tok[0], "LRAM")) {
            int size = atoi(tok[1]);
            FFEBUR128State *sts[64];
            int want_ret;
            uint64_t want_bits;
            double out = SENTINEL;
            int ret;
            for (int i = 0; i < size; i++) {
                int s = atoi(tok[2 + i]);
                sts[i] = s < 0 ? NULL : slots[s];
            }
            want_ret = atoi(tok[2 + size]);
            want_bits = strtoull(tok[3 + size], NULL, 16);
            ret = ff_ebur128_loudness_range_multiple(sts, size, &out);
            if (ret != want_ret)
                mismatch("LRAM ret", line);
            if (double_to_bits(out) != want_bits)
                mismatch("LRAM bits", line);
        } else if (!strcmp(tok[0], "DST")) {
            int slot = atoi(tok[1]);
            ff_ebur128_destroy(&slots[slot]);
        } else {
            mismatch("unknown tag", line);
        }

        /* Echo the record so stdout is a byte-for-byte replay transcript. */
        printf("%s\n", line);
        free(copy);
    }

    fclose(f);
    fprintf(stderr, "verified %lu records, %d errors\n", nrec, errors);
    return errors ? 1 : 0;
}
