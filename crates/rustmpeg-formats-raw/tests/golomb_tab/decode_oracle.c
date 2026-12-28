/*
 * decode_oracle.c - semantic C-harness oracle for the Exp-Golomb decoders
 * in libavcodec/golomb.h (FFmpeg release/9.1, commit 08fe207) which consume
 * the tables defined by libavformat/golomb_tab.c / libavcodec/golomb.c.
 *
 * Build (against the release/9.1 static build, --disable-asm):
 *   gcc -O2 -fwrapv -DHAVE_AV_CONFIG_H -I/home/vscode/ffmpeg9 \
 *       decode_oracle.c -L/home/vscode/ffmpeg9-inst/lib \
 *       -lavformat -lavcodec -lavutil -lm -latomic -lbz2 -lz -lcurl -lpthread \
 *       -o decode_oracle
 *
 * Output: one line per decoder call, fully deterministic:
 *   CASE <name> <hexbytes>
 *   UE <value> POS <bits>
 *   SE <value> POS <bits>
 *   IUE <value> POS <bits>
 *   ISE <value> POS <bits>
 *   DSE <value> POS <bits>
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#include "libavcodec/get_bits.h"
#include "libavcodec/golomb.h"

static void run_case(const char *name, const uint8_t *data, int size)
{
    GetBitContext gb;
    int ue, se, ise, dse;
    unsigned iue;
    /* FFmpeg bitstream readers may read up to AV_INPUT_BUFFER_PADDING_SIZE
     * bytes past the end; every real buffer is zero-padded.  Copy the case
     * into a padded buffer so the oracle never observes out-of-bounds
     * stack/static bytes. */
    uint8_t padded[size + AV_INPUT_BUFFER_PADDING_SIZE];
    memset(padded, 0, sizeof(padded));
    memcpy(padded, data, size);

    printf("CASE %s ", name);
    for (int i = 0; i < size; i++)
        printf("%02x", data[i]);
    printf("\n");

    init_get_bits8(&gb, padded, size);
    ue = get_ue_golomb(&gb);
    printf("UE %d POS %d\n", ue, get_bits_count(&gb));

    init_get_bits8(&gb, padded, size);
    se = get_se_golomb(&gb);
    printf("SE %d POS %d\n", se, get_bits_count(&gb));

    init_get_bits8(&gb, padded, size);
    iue = get_interleaved_ue_golomb(&gb);
    printf("IUE %u POS %d\n", iue, get_bits_count(&gb));

    init_get_bits8(&gb, padded, size);
    ise = get_interleaved_se_golomb(&gb);
    printf("ISE %d POS %d\n", ise, get_bits_count(&gb));

    init_get_bits8(&gb, padded, size);
    dse = dirac_get_se_golomb(&gb);
    printf("DSE %d POS %d\n", dse, get_bits_count(&gb));
}

/* Deterministic case list: hand-built bitstreams exercising the table
 * path of every decoder, plus the multi-byte interleaved (Dirac) path. */
int main(void)
{
    /* ue/se: 0..=30 / -15..=15 take the 9-bit table path (len <= 9). */
    static const uint8_t c_ue[] = {
        0x80, 0x00, 0x00, 0x00, /* 1xxxxxxx : ue 0 */
        0x40, 0x00, 0x00, 0x00, /* 010xxxxx : ue 1 */
        0x60, 0x00, 0x00, 0x00, /* 011xxxxx : ue 2 */
        0x20, 0x00, 0x00, 0x00, /* 00100xxx : ue 3 */
        0x30, 0x00, 0x00, 0x00, /* 00110xxx : ue 5 */
        0x10, 0x00, 0x00, 0x00, /* 0001000x : ue 7 */
        0x08, 0x00, 0x00, 0x00, /* 00001000 : ue 15 */
        0x04, 0x00, 0x00, 0x00, /* 00000100 : ue 31 (escape path) */
        0x02, 0x00, 0x00, 0x00, /* 00000010 : ue 63 (escape path) */
        0x01, 0x00, 0x00, 0x00, /* 00000001 : ue 127 (escape path) */
        0xff, 0xff, 0xff, 0xff, /* all ones */
        0x00, 0x00, 0x00, 0x00, /* all zeros (invalid) */
    };
    static const char *c_ue_name[] = {
        "ue0", "ue1", "ue2", "ue3", "ue5", "ue7", "ue15",
        "ue31", "ue63", "ue127", "ones", "zeros",
    };
    for (int i = 0; i < 12; i++)
        run_case(c_ue_name[i], &c_ue[i * 4], 4);

    /* se: same prefixes map to signed values */
    static const uint8_t c_se[] = {
        0x80, 0x00, 0x00, 0x00, /* se 0 */
        0x40, 0x00, 0x00, 0x00, /* se +1 */
        0x60, 0x00, 0x00, 0x00, /* se -1 */
        0x20, 0x00, 0x00, 0x00, /* se +2 */
        0x30, 0x00, 0x00, 0x00, /* se -2 */
        0x10, 0x00, 0x00, 0x00, /* se +4 */
        0x08, 0x00, 0x00, 0x00, /* se +8 */
        0x04, 0x00, 0x00, 0x00, /* se +16 (escape) */
        0x02, 0x00, 0x00, 0x00, /* se +32 (escape) */
        0x01, 0x00, 0x00, 0x00, /* se +64 (escape) */
    };
    static const char *c_se_name[] = {
        "se0", "se_p1", "se_m1", "se_p2", "se_m2", "se_p4", "se_p8",
        "se_p16", "se_p32", "se_p64",
    };
    for (int i = 0; i < 10; i++)
        run_case(c_se_name[i], &c_se[i * 4], 4);

    /* interleaved: simple path (first 1 at odd bit position) */
    static const uint8_t c_i[] = {
        0x80, 0x00, 0x00, 0x00, /* 1... : iue 0 */
        0x20, 0x00, 0x00, 0x00, /* 001.. : simple path? bit3=1 */
        0x40, 0x00, 0x00, 0x00, /* 010.. : complex path */
        0x10, 0x00, 0x00, 0x00, /* 0001.. : complex */
        0x08, 0x00, 0x00, 0x00, /* 00001.. */
        0x04, 0x00, 0x00, 0x00, /* 000001.. */
        0x02, 0x00, 0x00, 0x00, /* 0000001.. */
        0x01, 0x00, 0x00, 0x00, /* 00000001.. */
        0xaa, 0xaa, 0xaa, 0xaa, /* 10101010... */
        0x55, 0x55, 0x55, 0x55, /* 01010101... */
        0xff, 0xff, 0xff, 0xff,
        0x00, 0x00, 0x00, 0x00,
    };
    static const char *c_i_name[] = {
        "i1", "i001", "i010", "i0001", "i00001", "i000001", "i0000001",
        "i00000001", "iaa", "i55", "iff", "i00",
    };
    for (int i = 0; i < 12; i++)
        run_case(c_i_name[i], &c_i[i * 4], 4);

    /* longer buffers for the multi-byte Dirac interleaved path */
    {
        static const uint8_t d1[] = { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };
        static const uint8_t d2[] = { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01 };
        static const uint8_t d3[] = { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80 };
        static const uint8_t d4[] = { 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0 };
        static const uint8_t d5[] = { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff };
        run_case("dirac1", d1, 8);
        run_case("dirac2", d2, 8);
        run_case("dirac3", d3, 8);
        run_case("dirac4", d4, 8);
        run_case("dirac5", d5, 8);
    }
    return 0;
}
