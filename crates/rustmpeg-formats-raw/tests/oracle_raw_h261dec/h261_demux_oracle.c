/*
 * Dev-time oracle for the raw H.261 demuxer wiring.
 *
 * Opens a file with the *real* FFmpeg release/9.1 (commit 08fe207) h261
 * demuxer (static build at /home/vscode/ffmpeg9-inst), disables the H.261
 * parser so av_read_frame() returns the raw ff_raw_read_partial_packet()
 * chunks, and dumps the demuxer-owned stream fields and every packet.
 *
 * Build:
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -o h261_demux_oracle h261_demux_oracle.c \
 *       -L/home/vscode/ffmpeg9-inst/lib \
 *       -lavformat -lavcodec -lavutil -lswresample -lswscale -lm -pthread -lz -llzma
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavformat/avformat.h"
#include "libavformat/internal.h"
#include "libavutil/opt.h"

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s file.h261\n", argv[0]);
        return 2;
    }
    AVFormatContext *fmt = NULL;
    AVInputFormat *ifmt = av_find_input_format("h261");
    if (!ifmt) {
        fprintf(stderr, "no h261 demuxer\n");
        return 2;
    }
    if (avformat_open_input(&fmt, argv[1], ifmt, NULL) < 0) {
        printf("open_error\n");
        return 0;
    }
    /* The raw demuxer sets need_parsing = AVSTREAM_PARSE_FULL_RAW; disable
     * it so we observe the demuxer's own packets (the parser is a
     * libavcodec consumer layer, not part of the demuxer). */
    for (unsigned i = 0; i < fmt->nb_streams; i++)
        ffstream(fmt->streams[i])->need_parsing = AVSTREAM_PARSE_NONE;

    AVStream *st = fmt->streams[0];
    printf("nb_streams %d\n", (int)fmt->nb_streams);
    printf("codec_type %d\n", st->codecpar->codec_type);
    printf("codec_id %d\n", st->codecpar->codec_id);
    printf("time_base %d/%d\n", st->time_base.num, st->time_base.den);
    printf("avg_frame_rate %d/%d\n", st->avg_frame_rate.num, st->avg_frame_rate.den);
    printf("pts_wrap_bits %d\n", st->pts_wrap_bits);
    printf("format_name %s\n", fmt->iformat->name);
    printf("format_long_name %s\n", fmt->iformat->long_name);

    AVPacket *pkt = av_packet_alloc();
    int n = 0;
    while (av_read_frame(fmt, pkt) >= 0) {
        printf("pkt %d stream %d pos %lld size %d flags %d\n",
               n, pkt->stream_index, (long long)pkt->pos, pkt->size, pkt->flags);
        printf("data ");
        for (int i = 0; i < pkt->size; i++)
            printf("%02x", pkt->data[i]);
        printf("\n");
        av_packet_unref(pkt);
        n++;
    }
    printf("end packets %d\n", n);
    av_packet_free(&pkt);
    avformat_close_input(&fmt);
    return 0;
}
