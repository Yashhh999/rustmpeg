/*
 * Full-frame WMV2 encoder oracle: drives the release/9.1 libavcodec wmv2
 * encoder through the public avcodec API and dumps extradata + packets.
 * Compiled against /home/vscode/ffmpeg9 (gcc -O2 -fwrapv, --disable-asm).
 *
 * Output: one line per packet, "pkt=<index>:<hex>"; the extradata is
 * "extra=<hex>".  Deterministic for a fixed input frame sequence.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "libavcodec/avcodec.h"
#include "libavutil/frame.h"
#include "libavutil/imgutils.h"

#define FF_QP2LAMBDA 118

static void dump_hex(const uint8_t *p, int n)
{
    for (int i = 0; i < n; i++)
        printf("%02x", p[i]);
}

int main(int argc, char **argv)
{
    /* args: width height qscale gop nframes [bit_rate] */
    int w = argc > 1 ? atoi(argv[1]) : 64;
    int h = argc > 2 ? atoi(argv[2]) : 48;
    int qscale = argc > 3 ? atoi(argv[3]) : 2;
    int gop = argc > 4 ? atoi(argv[4]) : 12;
    int nframes = argc > 5 ? atoi(argv[5]) : 3;
    int bit_rate = argc > 6 ? atoi(argv[6]) : 200000;

    const AVCodec *codec = avcodec_find_encoder_by_name("wmv2");
    if (!codec) { fprintf(stderr, "no wmv2 encoder\n"); return 1; }
    AVCodecContext *c = avcodec_alloc_context3(codec);
    if (!c) return 1;
    c->width = w;
    c->height = h;
    c->pix_fmt = AV_PIX_FMT_YUV420P;
    c->time_base = (AVRational){ 1, 25 };
    c->framerate = (AVRational){ 25, 1 };
    c->bit_rate = bit_rate;
    c->gop_size = gop;
    c->max_b_frames = 0;
    c->flags |= AV_CODEC_FLAG_QSCALE;
    c->global_quality = qscale * FF_QP2LAMBDA;
    c->thread_count = 1;
    if (avcodec_open2(c, codec, NULL) < 0) { fprintf(stderr, "open failed\n"); return 1; }

    printf("extra=");
    dump_hex(c->extradata, c->extradata_size);
    printf("\n");

    int ysz = w * h, csz = (w / 2) * (h / 2);
    for (int f = 0; f < nframes; f++) {
        AVFrame *frame = av_frame_alloc();
        frame->format = AV_PIX_FMT_YUV420P;
        frame->width = w;
        frame->height = h;
        if (av_frame_get_buffer(frame, 0) < 0) return 1;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                frame->data[0][y * frame->linesize[0] + x] =
                    (uint8_t)((x * 4 + y * 3 + f * 11) & 0xff);
        for (int p = 1; p <= 2; p++)
            for (int y = 0; y < h / 2; y++)
                for (int x = 0; x < w / 2; x++)
                    frame->data[p][y * frame->linesize[p] + x] =
                        (uint8_t)((x * 2 + y * 5 + f * 7 + p * 50) & 0xff);
        frame->pts = f;
        frame->quality = c->global_quality;

        int ret = avcodec_send_frame(c, frame);
        if (ret < 0) { fprintf(stderr, "send failed\n"); return 1; }
        AVPacket *pkt = av_packet_alloc();
        while ((ret = avcodec_receive_packet(c, pkt)) >= 0) {
            printf("pkt=%d:", f);
            dump_hex(pkt->data, pkt->size);
            printf("\n");
            av_packet_unref(pkt);
        }
        av_packet_free(&pkt);
        av_frame_free(&frame);
    }
    /* flush */
    avcodec_send_frame(c, NULL);
    AVPacket *pkt = av_packet_alloc();
    int ret;
    while ((ret = avcodec_receive_packet(c, pkt)) >= 0) {
        printf("pkt=flush:");
        dump_hex(pkt->data, pkt->size);
        printf("\n");
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
    avcodec_free_context(&c);
    return 0;
}
