/*
 * Oracle harness for libavfilter/generate_wave_table.c (FFmpeg release/9.1).
 *
 * The verbatim upstream generate_wave_table.c (byte-identical to
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/generate_wave_table.c)
 * is compiled together with this harness against the configured FFmpeg 9.1
 * source tree and static libavutil:
 *
 *   gcc -O2 -fwrapv -ffp-contract=off \
 *       -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavfilter \
 *       -o harness harness.c generate_wave_table.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lpthread
 *   ./harness > oracle_filter_generate_wave_table.txt
 *
 * Output format (one case per block):
 *   CASE <n>
 *   wave <0=WAVE_SIN 1=WAVE_TRI>
 *   fmt <AVSampleFormat: 1=S16 2=S32 3=FLT 4=DBL>
 *   size <int table_size>
 *   min <16 hex IEEE-754 bits>
 *   max <16 hex IEEE-754 bits>
 *   phase <16 hex IEEE-754 bits>
 *   buf <hex of the whole buffer: size*esize output bytes followed by 16
 *        trailing 0xA5 sentinel bytes; the buffer is pre-filled with 0xA5>
 *   END
 *
 * The sentinel bytes prove the C function writes exactly size elements and
 * never touches the rest of the buffer.  The case list is fully
 * deterministic (fixed splitmix64 seed); no time/random/entropy.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "generate_wave_table.h"

#define MAX_SIZE 4096
#define SENTINEL 16
#define MAXBUF ((size_t)MAX_SIZE * 8 + SENTINEL)

static uint64_t rng_state = 0x243f6a8885a308d3ULL;

static uint64_t splitmix64(void)
{
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double u01(void)
{
    return (double)(splitmix64() >> 11) * (1.0 / 9007199254740992.0);
}

static double uniform(double lo, double hi)
{
    return lo + (hi - lo) * u01();
}

static size_t esize_of(int fmt)
{
    switch (fmt) {
    case AV_SAMPLE_FMT_DBL: return 8;
    case AV_SAMPLE_FMT_FLT: return 4;
    case AV_SAMPLE_FMT_S32: return 4;
    default:              return 2; /* AV_SAMPLE_FMT_S16 */
    }
}

static int case_no;

static void emit(int wave, int fmt, int size, double min, double max, double phase)
{
    static _Alignas(16) unsigned char buf[MAXBUF];
    size_t esize = esize_of(fmt);
    size_t n = (size > 0 ? (size_t)size : 0) * esize + SENTINEL;
    uint64_t mb, xb, pb;
    size_t i;

    memcpy(&mb, &min, 8);
    memcpy(&xb, &max, 8);
    memcpy(&pb, &phase, 8);
    memset(buf, 0xA5, n);
    ff_generate_wave_table(wave, fmt, buf, size, min, max, phase);
    printf("CASE %d\n", case_no++);
    printf("wave %d\nfmt %d\nsize %d\n", wave, fmt, size);
    printf("min %016llx\nmax %016llx\nphase %016llx\n",
           (unsigned long long)mb, (unsigned long long)xb, (unsigned long long)pb);
    printf("buf ");
    for (i = 0; i < n; i++)
        printf("%02x", buf[i]);
    printf("\nEND\n");
}

int main(void)
{
    static const int sizes[] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 15, 16, 17, 31, 32, 33,
        63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 511, 512, 513,
        1000, 1023, 1024, 4096
    };
    static const int fmts[] = { AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32,
                                AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_DBL };
    static const double phases[] = {
        0.0, -0.0, 0.5, -0.5, 1.0, -1.0,
        1.5707963267948966, -1.5707963267948966,   /* +-pi/2 */
        3.141592653589793, -3.141592653589793,     /* +-pi */
        4.71238898038469, -4.71238898038469,       /* +-3pi/2 */
        6.283185307179586, -6.283185307179586,     /* +-2pi */
        12.566370614359172, -12.566370614359172,   /* +-4pi */
        0.1, -0.1, 1e-9, -1e-9, 100.0, -100.0,
        12345.6789, -12345.6789,
        1e6, -1e6, 1e9, -1e9, 1e10, -1e10,
        1e15, -1e15, 1e18, -1e18, 1e19, -1e19,
        9223372036854775808.0, -9223372036854775808.0,
        4294967295.0, 4294967296.0, 4294967297.0,
        NAN, INFINITY, -INFINITY,
    };
    static const double ranges[][2] = {
        { -1.0, 1.0 }, { 1.0, -1.0 }, { 0.0, 1.0 }, { -1.0, 0.0 },
        { 0.0, 0.0 }, { 0.5, 0.5 }, { -0.0, 0.0 }, { 0.0, -0.0 },
        { -0.0, -0.0 }, { 1.0, 1.0 },
        { -32768.0, 32767.0 }, { -2147483648.0, 2147483647.0 },
        { 1e6, -1e6 }, { -1e6, 1e6 }, { -40000.0, 40000.0 },
        { -1e10, 1e10 }, { 1e10, -1e10 }, { -1e300, 1e300 },
        { 1e300, -1e300 }, { -1e308, 1e308 }, { 1e308, -1e308 },
        { 1e-300, 2e-300 }, { 5e-324, 1e-323 }, { -5e-324, -1e-323 },
        { NAN, 1.0 }, { 1.0, NAN }, { NAN, NAN },
        { INFINITY, 1.0 }, { -INFINITY, 1.0 }, { 1.0, INFINITY },
        { 1.0, -INFINITY }, { INFINITY, -INFINITY },
    };
    static const int wsizes[] = { 3, 64, 255, 1000 };
    static const double offs[] = { 4294967295.0, 4294967296.0, 4294967297.0, 1.0 };
    int w, f, s, k;

    printf("VER 9.1\n");

    /* 1. smoke: the exact case used for the build check */
    emit(WAVE_SIN, AV_SAMPLE_FMT_DBL, 8, -1.0, 1.0, 0.0);

    /* 2. full wave x fmt x size sweep, unit range, phase 0 */
    for (w = 0; w < 2; w++)
        for (f = 0; f < 4; f++)
            for (s = 0; s < (int)(sizeof(sizes) / sizeof(sizes[0])); s++) {
                /* keep the fixture small: only SIN/DBL gets the huge sizes */
                if (sizes[s] > 513 && !(w == 0 && f == 3))
                    continue;
                emit(w, fmts[f], sizes[s], -1.0, 1.0, 0.0);
            }

    /* 2b. large sizes for the other formats */
    emit(WAVE_TRI, AV_SAMPLE_FMT_S32, 4096, -1.0, 1.0, 0.0);
    emit(WAVE_SIN, AV_SAMPLE_FMT_FLT, 4096, -1.0, 1.0, 0.0);
    emit(WAVE_TRI, AV_SAMPLE_FMT_S16, 4096, -32768.0, 32767.0, 0.0);
    emit(WAVE_SIN, AV_SAMPLE_FMT_S32, 1000, 0.0, 1000.0, 0.0);

    /* 3. phase sweep (both waves, DBL, size 64) + a few for every format */
    for (w = 0; w < 2; w++)
        for (s = 0; s < (int)(sizeof(phases) / sizeof(phases[0])); s++)
            emit(w, AV_SAMPLE_FMT_DBL, 64, -1.0, 1.0, phases[s]);
    for (f = 0; f < 4; f++)
        for (w = 0; w < 2; w++) {
            emit(w, fmts[f], 64, -1.0, 1.0, 3.0 * M_PI_2);
            emit(w, fmts[f], 64, -1.0, 1.0, M_PI / 2.0);
        }

    /* 4. min/max sweep (both waves, every format, size 32) */
    for (w = 0; w < 2; w++)
        for (f = 0; f < 4; f++)
            for (s = 0; s < (int)(sizeof(ranges) / sizeof(ranges[0])); s++)
                emit(w, fmts[f], 32, ranges[s][0], ranges[s][1], 0.0);

    /* 5. phase_offset uint32 wrap (phase ~= k * 2^32 * pi/2 / size) */
    for (w = 0; w < 2; w++)
        for (s = 0; s < 4; s++)
            for (k = 0; k < 4; k++)
                emit(w, AV_SAMPLE_FMT_DBL, wsizes[s], -1.0, 1.0,
                     offs[k] * M_PI / 2.0 / wsizes[s]);

    /* 6. realistic caller profiles (vibrato / flanger / aphaser / chorus) */
    emit(WAVE_SIN, AV_SAMPLE_FMT_DBL, 1600, 0.0, 39.0, 3.0 * M_PI_2);
    emit(WAVE_SIN, AV_SAMPLE_FMT_FLT, 1000, 0.0, 999.0, 3.0 * M_PI_2);
    emit(WAVE_TRI, AV_SAMPLE_FMT_FLT, 1000, 0.0, 999.0, 3.0 * M_PI_2);
    emit(WAVE_TRI, AV_SAMPLE_FMT_S32, 1000, 1.0, 1000.0, M_PI / 2.0);
    emit(WAVE_SIN, AV_SAMPLE_FMT_S32, 1000, 0.0, 500.0, 0.0);

    /* 7. deterministic pseudo-random sweep */
    for (k = 0; k < 300; k++) {
        int wave = (int)(splitmix64() & 1);
        int fmt = 1 + (int)(splitmix64() % 4);
        int size;
        double min, max, phase;

        if (splitmix64() % 8 == 0)
            size = 65 + (int)(splitmix64() % 960);
        else
            size = (int)(splitmix64() % 65);
        switch (splitmix64() % 6) {
        case 0: min = uniform(-1000.0, 1000.0); max = uniform(-1000.0, 1000.0); break;
        case 1: min = -1.0; max = 1.0; break;
        case 2: min = 0.0; max = uniform(0.0, 1e6); break;
        case 3: min = uniform(-1e6, 0.0); max = uniform(0.0, 1e6); break;
        case 4: min = uniform(-1e-300, 1e-300); max = uniform(-1e-300, 1e-300); break;
        default: min = uniform(-1e300, 1e300); max = uniform(-1e300, 1e300); break;
        }
        switch (splitmix64() % 16) {
        case 0: phase = uniform(-8.0 * M_PI, 8.0 * M_PI); break;
        case 1: phase = uniform(-1e6, 1e6); break;
        case 2: phase = 0.0; break;
        case 3: phase = 3.0 * M_PI_2; break;
        case 4: phase = M_PI / 2.0; break;
        case 5: phase = -M_PI; break;
        case 6: phase = NAN; break;
        case 7: phase = INFINITY; break;
        case 8: phase = -INFINITY; break;
        default: phase = uniform(-100.0, 100.0); break;
        }
        emit(wave, fmt, size, min, max, phase);
    }

    printf("DONE %d\n", case_no);
    return 0;
}
