/*
 * Dev-time oracle for the raw H.261 demuxer probe.
 *
 * Compiles the *verbatim* FFmpeg release/9.1 libavformat/h261dec.c
 * (commit 08fe207) against the FFmpeg source tree and replays a corpus of
 * probe buffers through h261_probe().  The corpus is read from stdin as
 * repeated [u32 LE length][bytes]; for every case the probe score and the
 * hex-encoded input are written to stdout:
 *
 *     <score> <hex>
 *
 * Build (from the FFmpeg source root):
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -o h261_probe_oracle h261_probe_oracle.c
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavformat/avformat.h"
#include "libavformat/rawdec.h"

/* h261dec.c instantiates ff_h261_demuxer through this macro; we only want
 * the probe function, so stub the demuxer definition away. */
#undef FF_DEF_RAWVIDEO_DEMUXER
#undef FF_DEF_RAWVIDEO_DEMUXER2
#define FF_DEF_RAWVIDEO_DEMUXER(shortname, longname, probe, ext, id) \
    const int oracle_##shortname##_demuxer_unused = 0;
#define FF_DEF_RAWVIDEO_DEMUXER2(shortname, longname, probe, ext, id, flag) \
    const int oracle_##shortname##_demuxer2_unused = 0;

#include "libavformat/h261dec.c"

int main(void)
{
    uint8_t *buf = NULL;
    size_t cap = 0;
    for (;;) {
        uint32_t len;
        if (fread(&len, sizeof(len), 1, stdin) != 1)
            break;
        if (len > cap) {
            uint8_t *nb = realloc(buf, len);
            if (!nb)
                return 2;
            buf = nb;
            cap = len;
        }
        if (len && fread(buf, 1, len, stdin) != len)
            return 2;
        /* AVProbeData.buf is guaranteed AVPROBE_PADDING_SIZE zero bytes;
         * h261_probe reads up to buf_size + 5. */
        uint8_t *padded = calloc((size_t)len + AVPROBE_PADDING_SIZE, 1);
        if (!padded)
            return 2;
        memcpy(padded, buf, len);
        int score = h261_probe(&(const AVProbeData){ .buf = padded, .buf_size = (int)len });
        printf("%d ", score);
        for (uint32_t i = 0; i < len; i++)
            printf("%02x", padded[i]);
        printf("\n");
        free(padded);
    }
    free(buf);
    return 0;
}
