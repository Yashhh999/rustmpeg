/*
 * Deterministic C-harness oracle for the Rust port
 * crates/rustmpeg-formats-raw/src/h263dec.rs
 * (libavformat/h263dec.c, FFmpeg release/9.1, commit 08fe207).
 *
 * The harness #includes the *verbatim* h263dec.c (so the static
 * h263_probe is visible) and links the unmodified FFmpeg 9.1 static
 * libraries.  For every fixture in cases.txt it prints:
 *
 *   META   the ff_h263_demuxer struct fields
 *   CASE   fixture name + length
 *   PROBE  h263_probe() score
 *   HEADER ff_raw_video_read_header() return value
 *   STREAM the created AVStream fields
 *   READ   ff_raw_read_partial_packet() results (pos/size/data hex)
 *
 * Build (from this directory):
 *   gcc -O2 -fwrapv -ffp-contract=off -DHAVE_AV_CONFIG_H -Wall -Wextra \
 *       -Wno-unused-parameter -Wno-missing-field-initializers \
 *       -Wno-sign-compare -Wno-deprecated-declarations -Wno-unused-function \
 *       -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavformat \
 *       -I/home/vscode/ffmpeg9/libavcodec -I/home/vscode/ffmpeg9/libavutil \
 *       -o harness harness.c \
 *       /home/vscode/ffmpeg9/libavformat/libavformat.a \
 *       /home/vscode/ffmpeg9/libavcodec/libavcodec.a \
 *       /home/vscode/ffmpeg9/libswresample/libswresample.a \
 *       /home/vscode/ffmpeg9/libswscale/libswscale.a \
 *       /home/vscode/ffmpeg9/libavutil/libavutil.a \
 *       -lm -latomic -lbz2 -lz -lcurl -llzma -pthread \
 *       -Wl,--allow-multiple-definition
 *   ./harness > golden.txt
 *
 * The transcript is a pure function of the fixture bytes; two runs are
 * byte-identical.  The Rust test replays the same fixtures through
 * rustmpeg_formats_raw::h263dec and compares byte-for-byte.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "avformat.h"
#include "rawdec.h"
#include "libavutil/mem.h"

/* verbatim upstream source, copied from libavformat/h263dec.c */
#include "h263dec.c"

typedef struct {
    const uint8_t *data;
    size_t size;
    size_t pos;
} MemReader;

static int mem_read(void *opaque, uint8_t *buf, int buf_size)
{
    MemReader *r = opaque;
    size_t left = r->size - r->pos;
    size_t n = (size_t)buf_size < left ? (size_t)buf_size : left;
    if (n)
        memcpy(buf, r->data + r->pos, n);
    r->pos += n;
    /* A real file protocol read callback returns AVERROR_EOF at end of
     * input (libavformat/file.c file_read), not 0. */
    return n ? (int)n : AVERROR_EOF;
}

static void print_hex(const uint8_t *data, int size)
{
    for (int i = 0; i < size; i++)
        printf("%02x", data[i]);
}

static void run_case(const char *name, const uint8_t *data, size_t size)
{
    printf("CASE %s len=%zu\n", name, size);

    /* h263_probe: AVProbeData.buf is guaranteed AVPROBE_PADDING_SIZE
     * zero bytes past buf_size. */
    uint8_t *pbuf = av_mallocz(size + AVPROBE_PADDING_SIZE);
    if (size)
        memcpy(pbuf, data, size);
    AVProbeData pd = { .buf = pbuf, .buf_size = (int)size,
                       .filename = name, .mime_type = NULL };
    printf("PROBE score=%d\n", h263_probe(&pd));
    av_free(pbuf);

    /* Drive the real raw-video demuxer entry points.  The AVOption
     * defaults (framerate 25, raw_packet_size 1024) are what
     * avformat_open_input would install via av_opt_set_defaults. */
    AVFormatContext *s = avformat_alloc_context();
    if (!s) {
        printf("HEADER ret=-12\n");
        return;
    }
    s->priv_data = av_mallocz(ff_h263_demuxer.priv_data_size);
    FFRawVideoDemuxerContext *raw = s->priv_data;
    raw->raw_packet_size = 1024;
    raw->framerate = (AVRational){ 25, 1 };
    s->iformat = &ff_h263_demuxer.p;

    MemReader reader = { .data = data, .size = size, .pos = 0 };
    unsigned char *iobuf = av_malloc(4096);
    s->pb = avio_alloc_context(iobuf, 4096, 0, &reader, mem_read, NULL, NULL);

    int ret = ff_raw_video_read_header(s);
    printf("HEADER ret=%d\n", ret);
    if (ret >= 0) {
        for (unsigned i = 0; i < s->nb_streams; i++) {
            AVStream *st = s->streams[i];
            printf("STREAM index=%u codec_type=%d codec_id=%d "
                   "avg_frame_rate=%d/%d time_base=%d/%d pts_wrap_bits=%d\n",
                   i, st->codecpar->codec_type, st->codecpar->codec_id,
                   st->avg_frame_rate.num, st->avg_frame_rate.den,
                   st->time_base.num, st->time_base.den, st->pts_wrap_bits);
        }
        AVPacket *pkt = av_packet_alloc();
        int idx = 0;
        for (;;) {
            ret = ff_raw_read_partial_packet(s, pkt);
            if (ret < 0) {
                printf("READ idx=%d ret=%d\n", idx, ret);
                break;
            }
            printf("READ idx=%d ret=%d pos=%lld size=%d stream_index=%d data=",
                   idx, ret, (long long)pkt->pos, pkt->size,
                   pkt->stream_index);
            print_hex(pkt->data, pkt->size);
            printf("\n");
            av_packet_unref(pkt);
            idx++;
        }
        av_packet_free(&pkt);
    }
    avio_context_free(&s->pb);
    /* avformat_free_context() frees s->priv_data and the streams. */
    avformat_free_context(s);
}

int main(int argc, char **argv)
{
    const char *here = argc > 1 ? argv[1] : ".";
    printf("META name=%s long_name=%s extensions=%s flags=0x%x "
           "raw_codec_id=%d priv_data_size=%d\n",
           ff_h263_demuxer.p.name,
           ff_h263_demuxer.p.long_name,
           ff_h263_demuxer.p.extensions ? ff_h263_demuxer.p.extensions : "(null)",
           ff_h263_demuxer.p.flags,
           ff_h263_demuxer.raw_codec_id,
           ff_h263_demuxer.priv_data_size);

    char path[4096];
    snprintf(path, sizeof(path), "%s/cases.txt", here);
    FILE *f = fopen(path, "r");
    if (!f) {
        perror("cases.txt");
        return 1;
    }
    char name[256];
    while (fscanf(f, "%255s", name) == 1) {
        char fpath[4096];
        snprintf(fpath, sizeof(fpath), "%s/fixtures/%s.bin", here, name);
        FILE *in = fopen(fpath, "rb");
        if (!in) {
            perror(fpath);
            return 1;
        }
        fseek(in, 0, SEEK_END);
        long sz = ftell(in);
        fseek(in, 0, SEEK_SET);
        uint8_t *buf = av_malloc(sz ? sz : 1);
        if (sz > 0 && fread(buf, 1, sz, in) != (size_t)sz) {
            perror(fpath);
            return 1;
        }
        fclose(in);
        run_case(name, buf, (size_t)sz);
        av_free(buf);
    }
    fclose(f);
    return 0;
}
