/*
 * Dev-time oracle for the libavformat/img2dec.c image probes
 * (FFmpeg release/9.1, commit 08fe207).
 *
 * Compiles the *verbatim* release/9.1 libavformat/img2dec.c against the
 * FFmpeg source tree and replays a corpus of (filename, buffer) cases
 * through every static xxx_probe() plus img_read_probe().  The corpus is
 * read from stdin as repeated records:
 *
 *     [u32 LE fn_len][fn bytes][u32 LE data_len][data bytes]
 *
 * and for every case one line is written:
 *
 *     <fn_hex> <data_hex> <bmp> <cri> ... <xwd> <img_read>
 *
 * (39 scores, fixed order — see probe_names[]).
 *
 * Build (from the FFmpeg source root):
 *   gcc -O2 -fwrapv -Wall -DHAVE_AV_CONFIG_H -I/home/vscode/ffmpeg9 \
 *       -o img2dec_probe_oracle img2dec_probe_oracle.c \
 *       -L/home/vscode/ffmpeg9-inst/lib \
 *       -lavformat -lavcodec -lavutil -lswresample -lswscale \
 *       -lm -pthread -lz -llzma -lcurl -lbz2 -latomic
 *   ./img2dec_probe_oracle < corpus.bin > probe_corpus.txt
 *
 * -DHAVE_AV_CONFIG_H is required so libavutil/common.h pulls config.h
 * and defines NULL_IF_CONFIG_SMALL (used by the FFInputFormat
 * initializers at the bottom of img2dec.c).  The static libavformat.a
 * references libcurl/libbz2, hence the extra -l flags.
 */
#include "config.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavformat/avformat.h"

/* The probes are static in img2dec.c; include it verbatim.  The
 * FFInputFormat instantiations it defines are also compiled, but the
 * linker resolves their external references from the static libs and
 * never pulls the archive's own img2dec.o (our object defines the same
 * symbols first). */
#include "libavformat/img2dec.c"

static const char *probe_names[] = {
    "bmp", "cri", "dds", "dpx", "exr", "gem", "gif", "hdr", "j2k", "jpeg",
    "jpegls", "jpegxl", "jpegxs", "pam", "pbm", "pcx", "pfm", "pgmyuv",
    "pgm", "pgx", "phm", "photocd", "pictor", "png", "ppm", "psd", "qdraw",
    "qoi", "rw2", "sgi", "svg", "sunrast", "tiff", "vbn", "webp", "xbm",
    "xpm", "xwd", "img_read",
};

static void hexdump(const unsigned char *s, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++)
        printf("%02x", s[i]);
}

int main(void)
{
    uint8_t *fn = NULL;
    uint8_t *data = NULL;
    size_t fncap = 0, datacap = 0;

    /* Documentation only: probe_names[] fixes the score column order. */
    (void)probe_names;

    for (;;) {
        uint32_t fnlen, datalen;
        uint8_t *padded;
        AVProbeData pd;
        int scores[39];
        size_t i;

        if (fread(&fnlen, sizeof(fnlen), 1, stdin) != 1)
            break;
        if (fnlen > fncap) {
            uint8_t *n = realloc(fn, (size_t)fnlen + 1);
            if (!n)
                return 2;
            fn = n;
            fncap = fnlen;
        }
        if (fnlen && fread(fn, 1, fnlen, stdin) != fnlen)
            return 2;
        fn[fnlen] = 0;

        if (fread(&datalen, sizeof(datalen), 1, stdin) != 1)
            return 2;
        if (datalen > datacap) {
            uint8_t *n = realloc(data, datalen);
            if (!n)
                return 2;
            data = n;
            datacap = datalen;
        }
        if (datalen && fread(data, 1, datalen, stdin) != datalen)
            return 2;

        /* AVProbeData.buf is guaranteed AVPROBE_PADDING_SIZE zero bytes. */
        padded = calloc((size_t)datalen + AVPROBE_PADDING_SIZE, 1);
        if (!padded)
            return 2;
        memcpy(padded, data, datalen);

        pd.buf      = padded;
        pd.buf_size = (int)datalen;
        pd.filename = (char *)fn;
        pd.mime_type = NULL;

        scores[0]  = bmp_probe(&pd);
        scores[1]  = cri_probe(&pd);
        scores[2]  = dds_probe(&pd);
        scores[3]  = dpx_probe(&pd);
        scores[4]  = exr_probe(&pd);
        scores[5]  = gem_probe(&pd);
        scores[6]  = gif_probe(&pd);
        scores[7]  = hdr_probe(&pd);
        scores[8]  = j2k_probe(&pd);
        scores[9]  = jpeg_probe(&pd);
        scores[10] = jpegls_probe(&pd);
        scores[11] = jpegxl_probe(&pd);
        scores[12] = jpegxs_probe(&pd);
        scores[13] = pam_probe(&pd);
        scores[14] = pbm_probe(&pd);
        scores[15] = pcx_probe(&pd);
        scores[16] = pfm_probe(&pd);
        scores[17] = pgmyuv_probe(&pd);
        scores[18] = pgm_probe(&pd);
        scores[19] = pgx_probe(&pd);
        scores[20] = phm_probe(&pd);
        scores[21] = photocd_probe(&pd);
        scores[22] = pictor_probe(&pd);
        scores[23] = png_probe(&pd);
        scores[24] = ppm_probe(&pd);
        scores[25] = psd_probe(&pd);
        scores[26] = qdraw_probe(&pd);
        scores[27] = qoi_probe(&pd);
        scores[28] = rw2_probe(&pd);
        scores[29] = sgi_probe(&pd);
        scores[30] = svg_probe(&pd);
        scores[31] = sunrast_probe(&pd);
        scores[32] = tiff_probe(&pd);
        scores[33] = vbn_probe(&pd);
        scores[34] = webp_probe(&pd);
        scores[35] = xbm_probe(&pd);
        scores[36] = xpm_probe(&pd);
        scores[37] = xwd_probe(&pd);
        scores[38] = img_read_probe(&pd);

        hexdump(fn, fnlen);
        putchar(' ');
        hexdump(data, datalen);
        for (i = 0; i < sizeof(scores) / sizeof(scores[0]); i++)
            printf(" %d", scores[i]);
        putchar('\n');

        free(padded);
    }
    free(fn);
    free(data);
    return 0;
}
