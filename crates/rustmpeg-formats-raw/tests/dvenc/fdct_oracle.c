/* Generate the FDCT fixture hex files for the Rust dvenc oracle test. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>

void ff_jpeg_fdct_islow_8(int16_t *data);
void ff_fdct248_islow_8(int16_t *data);
void ff_fdct_ifast(int16_t *data);
void ff_faandct(int16_t *data);

static uint32_t hash32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static void sample_block(uint8_t v[64], uint32_t seed)
{
    uint32_t x = seed * 0x9e3779b1U | 1;
    for (int i = 0; i < 64; i++) {
        x ^= x >> 16;
        x *= 0x7feb352dU;
        x ^= x >> 15;
        x *= 0x846ca68bU;
        x ^= x >> 16;
        v[i] = x & 0xff;
    }
}

int main(void)
{
    int16_t blocks[11][64];
    for (int s = 0; s < 8; s++) {
        uint8_t v[64];
        sample_block(v, s);
        for (int i = 0; i < 64; i++) blocks[s][i] = v[i];
    }
    for (int i = 0; i < 64; i++) blocks[8][i] = 128;
    memset(blocks[9], 0, sizeof(blocks[9]));
    blocks[9][0] = 255;
    for (int i = 0; i < 64; i++)
        blocks[10][i] = ((i / 8 + i % 8) % 2 == 0) ? 255 : 0;

    const char *names[4] = { "fdct_islow.hex", "fdct248_islow.hex", "fdct_ifast.hex", "fdct_faan.hex" };
    void (*fns[4])(int16_t *) = { ff_jpeg_fdct_islow_8, ff_fdct248_islow_8, ff_fdct_ifast, ff_faandct };
    for (int f = 0; f < 4; f++) {
        FILE *out = fopen(names[f], "w");
        if (!out) { perror(names[f]); return 1; }
        for (int b = 0; b < 11; b++) {
            int16_t d[64];
            memcpy(d, blocks[b], sizeof(d));
            fns[f](d);
            for (int i = 0; i < 64; i++)
                fprintf(out, "%d%c", d[i], i == 63 ? '\n' : ' ');
        }
        fclose(out);
    }
    return 0;
}
