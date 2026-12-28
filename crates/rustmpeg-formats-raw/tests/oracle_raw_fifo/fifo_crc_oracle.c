/*
 * Byte-exact oracle for the FIFO pseudo-muxer (libavformat/fifo.c) driving
 * the crc testing muxer (libavformat/crcenc.c) through the public API.
 *
 * For each scenario: build a fifo output context (fifo_format=crc) over a
 * real file URL, write deterministic packets, optionally flush / timeshift,
 * then dump the return codes and the resulting file bytes as hex.
 *
 * Build:
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 -o fifo_crc_oracle fifo_crc_oracle.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavformat -lavcodec -lswresample \
 *       -lswscale -lavutil -lm -latomic -lbz2 -lz -lcurl -llzma -pthread
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavformat/avformat.h"
#include "libavutil/avutil.h"
#include "libavutil/dict.h"
#include "libavutil/opt.h"
#include "libavutil/rational.h"

#define MAX_PKTS 64

typedef struct Scenario {
    const char *name;
    const char *filename;
    const char *opts;        /* extra fifo options, NULL for none */
    int nb_streams;
    int flush_mid;           /* av_write_frame(oc, NULL) after packet 2 */
    int timeshift;           /* timeshift option value (usec), 0 = off */
    int queue_size;          /* 0 = default */
    int drop;                /* drop_pkts_on_overflow */
    int nb_packets;
    int pkt_size;
    int pts_step;            /* pts = i * pts_step */
} Scenario;

static void dump_hex(const unsigned char *data, size_t len)
{
    size_t i;
    for (i = 0; i < len; i++)
        printf("%02x", data[i]);
    printf("\n");
}

static int run_scenario(const Scenario *sc)
{
    AVFormatContext *oc = NULL;
    AVDictionary *opts = NULL;
    AVPacket *pkt = NULL;
    int ret, i, s;
    FILE *f;
    unsigned char *file_data = NULL;
    long file_len;

    printf("== scenario %s ==\n", sc->name);

    ret = avformat_alloc_output_context2(&oc, NULL, "fifo", sc->filename);
    if (ret < 0) {
        printf("alloc_output_context2: %d\n", ret);
        return ret;
    }

    ret = av_dict_set(&opts, "fifo_format", "crc", 0);
    if (ret < 0) {
        printf("dict fifo_format: %d\n", ret);
        goto end;
    }
    if (sc->opts) {
        ret = av_dict_parse_string(&opts, sc->opts, "=", ":", 0);
        if (ret < 0) {
            printf("dict parse: %d\n", ret);
            goto end;
        }
    }
    if (sc->timeshift) {
        char buf[64];
        /* AV_OPT_TYPE_DURATION parses a bare number as SECONDS; use an
         * explicit unit so the value is microseconds. */
        snprintf(buf, sizeof(buf), "%dus", sc->timeshift);
        av_dict_set(&opts, "timeshift", buf, 0);
    }
    if (sc->queue_size) {
        char buf[64];
        snprintf(buf, sizeof(buf), "%d", sc->queue_size);
        av_dict_set(&opts, "queue_size", buf, 0);
    }
    if (sc->drop)
        av_dict_set(&opts, "drop_pkts_on_overflow", "1", 0);

    for (s = 0; s < sc->nb_streams; s++) {
        AVStream *st = avformat_new_stream(oc, NULL);
        if (!st) {
            printf("new_stream: ENOMEM\n");
            ret = AVERROR(ENOMEM);
            goto end;
        }
        if (s == 0) {
            st->time_base = (AVRational){1, 25};
            st->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
            st->codecpar->codec_id   = AV_CODEC_ID_RAWVIDEO;
            st->codecpar->width      = 16;
            st->codecpar->height     = 8;
            st->codecpar->format     = AV_PIX_FMT_YUV420P;
        } else {
            st->time_base = (AVRational){1, 48000};
            st->codecpar->codec_type = AVMEDIA_TYPE_AUDIO;
            st->codecpar->codec_id   = AV_CODEC_ID_PCM_S16LE;
            st->codecpar->sample_rate = 48000;
            st->codecpar->ch_layout.nb_channels = 2;
        }
    }

    ret = avformat_write_header(oc, &opts);
    printf("write_header: %d\n", ret);
    if (ret < 0)
        goto end;

    pkt = av_packet_alloc();
    if (!pkt) {
        ret = AVERROR(ENOMEM);
        goto end;
    }

    for (i = 0; i < sc->nb_packets; i++) {
        int size = sc->pkt_size + i; /* varying payload sizes */
        int stream_index = sc->nb_streams > 1 ? (i % sc->nb_streams) : 0;
        ret = av_new_packet(pkt, size);
        if (ret < 0) {
            printf("new_packet: %d\n", ret);
            goto end;
        }
        /* deterministic payload */
        for (int k = 0; k < size; k++)
            pkt->data[k] = (unsigned char)(i * 31 + k * 7 + stream_index);
        pkt->pts = pkt->dts = (int64_t)i * sc->pts_step;
        pkt->duration = sc->pts_step;
        pkt->stream_index = stream_index;
        pkt->flags = AV_PKT_FLAG_KEY;
        ret = av_write_frame(oc, pkt);
        av_packet_unref(pkt);
        printf("write_packet[%d]: %d\n", i, ret);
        if (ret < 0)
            goto end;
        if (sc->flush_mid && i == 2) {
            ret = av_write_frame(oc, NULL);
            printf("flush: %d\n", ret);
            if (ret < 0)
                goto end;
        }
    }

    ret = av_write_trailer(oc);
    printf("write_trailer: %d\n", ret);

end:
    av_packet_free(&pkt);
    avformat_free_context(oc);
    av_dict_free(&opts);

    /* dump the resulting file */
    f = fopen(sc->filename, "rb");
    if (!f) {
        printf("file: <missing>\n");
        return ret;
    }
    fseek(f, 0, SEEK_END);
    file_len = ftell(f);
    fseek(f, 0, SEEK_SET);
    file_data = malloc(file_len > 0 ? (size_t)file_len : 1);
    if (file_data && fread(file_data, 1, (size_t)file_len, f) != (size_t)file_len) {
        printf("file: <read error>\n");
    }
    fclose(f);
    printf("file_len: %ld\n", file_len);
    printf("file_hex: ");
    if (file_data)
        dump_hex(file_data, (size_t)file_len);
    else
        printf("\n");
    free(file_data);
    return ret;
}

int main(void)
{
    static const Scenario scenarios[] = {
        /* name, filename, opts, nb_streams, flush_mid, timeshift, queue_size, drop, nb_packets, pkt_size, pts_step */
        { "basic",        "/tmp/opencode/fifo_oracle/out_basic.crc",  NULL,    1, 0, 0,     0, 0, 5, 100, 1 },
        { "queue2",       "/tmp/opencode/fifo_oracle/out_queue2.crc", NULL,    1, 0, 0,     2, 0, 7,  64, 1 },
        { "timeshift",    "/tmp/opencode/fifo_oracle/out_ts.crc",     NULL,    1, 0, 5000,  0, 0, 5, 128, 1 },
        { "flush",        "/tmp/opencode/fifo_oracle/out_flush.crc",  NULL,    1, 1, 0,     0, 0, 5,  96, 1 },
        { "twostream",    "/tmp/opencode/fifo_oracle/out_two.crc",    NULL,    2, 0, 0,     0, 0, 6,  80, 1 },
        /* NOTE: a drop_pkts_on_overflow scenario is deliberately absent here:
         * which packets survive the queue flush is timing-dependent (the crc
         * muxer is too fast to force drops deterministically). The drop path
         * is covered by the fifo_test oracle (overflow with packet dropping). */
        { "bigpts",       "/tmp/opencode/fifo_oracle/out_big.crc",    NULL,    1, 0, 0,     0, 0, 4,  32, 1000 },
    };
    size_t i;
    int ret_all = 0;

    av_log_set_level(AV_LOG_QUIET);
    for (i = 0; i < sizeof(scenarios) / sizeof(scenarios[0]); i++) {
        int ret = run_scenario(&scenarios[i]);
        if (ret < 0 && !ret_all)
            ret_all = ret;
        /* remove the file so the next run starts clean */
        remove(scenarios[i].filename);
    }
    printf("== done ==\n");
    return ret_all;
}
