/*
 * golomb_tab_oracle.c - deterministic C-harness oracle for
 * libavformat/golomb_tab.c (FFmpeg release/9.1, commit 08fe207).
 *
 * golomb_tab.c is an amalgamation file whose entire content is
 *   #include "libavcodec/golomb.c"
 * so this harness includes the verbatim upstream file and dumps every
 * table it defines.  No FFmpeg library is needed: golomb.c only includes
 * <stdint.h> and defines const data.
 *
 * Build:
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 golomb_tab_oracle.c -o golomb_tab_oracle
 *
 * Output format (fully deterministic, no time/randomness/network):
 *   TABLE <name> <len>
 *   <v0> <v1> ... <vN-1>
 *   ...
 *   END
 * Values are printed as signed decimal for int8_t tables and unsigned
 * decimal for uint8_t tables, matching the C types exactly.
 */
#include <stdio.h>
#include <stdint.h>

#include "libavformat/golomb_tab.c"

static void dump_u8(const char *name, const uint8_t *t, int n)
{
    printf("TABLE %s %d\n", name, n);
    for (int i = 0; i < n; i++)
        printf("%u%c", (unsigned)t[i], (i % 16 == 15 || i == n - 1) ? '\n' : ' ');
}

static void dump_s8(const char *name, const int8_t *t, int n)
{
    printf("TABLE %s %d\n", name, n);
    for (int i = 0; i < n; i++)
        printf("%d%c", (int)t[i], (i % 16 == 15 || i == n - 1) ? '\n' : ' ');
}

int main(void)
{
    dump_u8("ff_golomb_vlc_len", ff_golomb_vlc_len, 512);
    dump_u8("ff_ue_golomb_vlc_code", ff_ue_golomb_vlc_code, 512);
    dump_s8("ff_se_golomb_vlc_code", ff_se_golomb_vlc_code, 512);
    dump_u8("ff_ue_golomb_len", ff_ue_golomb_len, 256);
    dump_u8("ff_interleaved_golomb_vlc_len", ff_interleaved_golomb_vlc_len, 256);
    dump_u8("ff_interleaved_ue_golomb_vlc_code", ff_interleaved_ue_golomb_vlc_code, 256);
    dump_s8("ff_interleaved_se_golomb_vlc_code", ff_interleaved_se_golomb_vlc_code, 256);
    dump_u8("ff_interleaved_dirac_golomb_vlc_code", ff_interleaved_dirac_golomb_vlc_code, 256);
    printf("END\n");
    return 0;
}
