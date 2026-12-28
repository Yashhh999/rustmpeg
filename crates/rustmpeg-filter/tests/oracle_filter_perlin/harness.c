/*
 * C oracle harness for libavfilter/perlin.c (FFmpeg release/9.1).
 *
 * The verbatim upstream perlin.c / perlin.h (downloaded from
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/,
 * byte-identical to the copies committed next to this file) are #included so
 * the file-scope static ken_permutations[] table is visible, and the harness
 * is linked against the FFmpeg 9.1 static libavutil installed in
 * /home/vscode/ffmpeg9-inst (--disable-asm --enable-static), whose
 * libavutil/lfg.c provides av_lfg_init() and whose libavutil/random_seed.c
 * provides av_get_random_seed().  av_lfg_get() is a static inline in
 * libavutil/lfg.h and is compiled into this translation unit.
 *
 * Build (paths match the swarm image):
 *
 *   mkdir -p /tmp/opencode/perlin
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9/libavfilter \
 *       -o /tmp/opencode/perlin/harness harness.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lpthread
 *
 * Run and regenerate the fixture:
 *
 *   /tmp/opencode/perlin/harness > ../fixtures/perlin_oracle.txt
 *
 * Re-verify the fixture (byte-for-byte):
 *
 *   /tmp/opencode/perlin/harness | diff ../fixtures/perlin_oracle.txt -
 *
 * Only the deterministic FF_PERLIN_RANDOM_MODE_KEN (1) and
 * FF_PERLIN_RANDOM_MODE_SEED (2) modes are exercised: RANDOM (0) reseeds
 * from av_get_random_seed() (OS entropy) and is non-deterministic by design.
 *
 * Output format (line oriented; every double is printed as its 16 hex
 * digits of raw IEEE-754 little-endian bits, so the Rust replay never has
 * to parse decimal floats):
 *
 *   VER 9.1
 *   CASE <name> <period_hex> <octaves> <persistence_hex> <mode> <seed> <ret>
 *   PERM <1024 hex chars>            the 512 permutation bytes
 *   PT <x_hex> <y_hex> <z_hex> <res_hex>
 *   ENDCASE
 *   END
 *
 * Coverage: 24 (period, octaves, persistence, mode, seed) combinations x
 * 24 fixed points (origin, +/-0.0, unit/half corners, negative coordinates,
 * lattice boundaries 255/256/257, 1e6, 1e-300, fractional periods 0.5/2.5,
 * negative periods, octaves 0/-1 -> NaN, persistence 0/negative, 12 octaves).
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <inttypes.h>

#include "perlin.h"
#include "perlin.c"

static void pb(double d)
{
    uint64_t b;
    memcpy(&b, &d, 8);
    printf("%016" PRIX64, b);
}

static const double points[][3] = {
    { 0.0, 0.0, 0.0 },
    { -0.0, -0.0, -0.0 },
    { 1.0, 1.0, 1.0 },
    { -1.0, -1.0, -1.0 },
    { 0.5, 0.5, 0.5 },
    { -0.5, -0.5, -0.5 },
    { 1.5, 2.5, 3.5 },
    { -1.5, -2.5, -3.5 },
    { 0.25, 0.75, 0.125 },
    { -0.25, -0.75, -0.125 },
    { 255.999, 256.0, 257.0 },
    { -255.999, -256.0, -257.0 },
    { 1000.25, -2000.75, 3000.5 },
    { 1e6, -1e6, 1e6 },
    { -1e6, 1e6, -1e6 },
    { 3.141592653589793, 2.718281828459045, 1.4142135623730951 },
    { 12345.6789, -9876.54321, 555.555555 },
    { 0.0001, -0.0001, 0.0001 },
    { -0.0001, 0.0001, -0.0001 },
    { 1e-300, -1e-300, 1e-300 },
    { 123456789.0, 987654321.0, -555555555.0 },
    { 0.9999999999, 0.0000000001, -0.9999999999 },
    { 2.0, -2.0, 2.0 },
    { -2.0, 2.0, -2.0 },
};

struct case_def {
    const char *name;
    double period;
    int octaves;
    double persistence;
    int mode;
    unsigned int seed;
};

static const struct case_def cases[] = {
    { "ken_plain",        -1.0, 1,  1.0,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_oct4",         -1.0, 4,  0.5,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_period0",       0.0, 8,  0.9,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_period1",       1.0, 3,  0.5,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_period2",       2.0, 2,  1.0,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_period2p5",     2.5, 3,  0.5,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_period0p5",     0.5, 2,  0.5,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_period256",   256.0, 4,  0.75, FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_period1000", 1000.0, 6,  0.5,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_negperiod",    -3.7, 2,  0.5,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_oct0",          1.0, 0,  1.0,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_octneg",        1.0,-1,  1.0,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_persist0",      1.0, 3,  0.0,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "ken_persistneg",    1.0, 3, -0.5,  FF_PERLIN_RANDOM_MODE_KEN, 0 },
    { "seed_s0",          -1.0, 1,  1.0,  FF_PERLIN_RANDOM_MODE_SEED, 0 },
    { "seed_s1",          -1.0, 4,  0.5,  FF_PERLIN_RANDOM_MODE_SEED, 1 },
    { "seed_s42",         -1.0, 8,  0.9,  FF_PERLIN_RANDOM_MODE_SEED, 42 },
    { "seed_max",          0.0, 3,  0.5,  FF_PERLIN_RANDOM_MODE_SEED, 0xffffffffu },
    { "seed_period2p5",    2.5, 2,  0.5,  FF_PERLIN_RANDOM_MODE_SEED, 123456789u },
    { "seed_period100",  100.0, 5,  0.75, FF_PERLIN_RANDOM_MODE_SEED, 0xdeadbeefu },
    { "seed_oct0",         1.0, 0,  1.0,  FF_PERLIN_RANDOM_MODE_SEED, 7 },
    { "seed_oct12",        1.0,12,  0.5,  FF_PERLIN_RANDOM_MODE_SEED, 99 },
    { "seed_period0p5",    0.5, 3,  0.5,  FF_PERLIN_RANDOM_MODE_SEED, 3 },
    { "seed_sign",        -1.0, 1,  1.0,  FF_PERLIN_RANDOM_MODE_SEED, 0x80000000u },
};

int main(void)
{
    size_t c, p;

    printf("VER 9.1\n");
    for (c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const struct case_def *cs = &cases[c];
        FFPerlin perlin;
        int ret;
        int i;

        memset(&perlin, 0, sizeof(perlin));
        ret = ff_perlin_init(&perlin, cs->period, cs->octaves, cs->persistence,
                             cs->mode, cs->seed);

        printf("CASE %s ", cs->name);
        pb(cs->period);
        printf(" %d ", cs->octaves);
        pb(cs->persistence);
        printf(" %d %u %d\n", cs->mode, cs->seed, ret);

        printf("PERM ");
        for (i = 0; i < 512; i++)
            printf("%02x", perlin.permutations[i]);
        printf("\n");

        for (p = 0; p < sizeof(points) / sizeof(points[0]); p++) {
            double r = ff_perlin_get(&perlin, points[p][0], points[p][1], points[p][2]);
            printf("PT ");
            pb(points[p][0]);
            printf(" ");
            pb(points[p][1]);
            printf(" ");
            pb(points[p][2]);
            printf(" ");
            pb(r);
            printf("\n");
        }
        printf("ENDCASE\n");
    }
    printf("END\n");
    return 0;
}
