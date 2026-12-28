/*
 * Full-frame Snow encoder oracle: drives the release/9.1 libavcodec snow
 * encoder through the public avcodec API and dumps every packet.
 * Compiled against /home/vscode/ffmpeg9 (gcc -O2 -fwrapv, --disable-asm).
 *
 * Output: one line per packet, "pkt=<frame>:<hex>".  Deterministic for a
 * fixed input frame sequence.
 *
 * args: width height qscale gop nframes pix_fmt pred motion_est flags
 *       [bit_rate] [refs] [dia_size] [me_cmp]
 *   pix_fmt: 0=yuv420p 5=yuv444p 6=yuv410p 8=gray
 *   pred: 0=dwt97 1=dwt53
 *   motion_est: 0=zero 1=epzs 2=xone 3=iter
 *   flags: AV_CODEC_FLAG bits (QSCALE always set) | 0x100 memc_only
 *          | 0x200 no_bitstream | 0x400 intra_penalty
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavcodec/avcodec.h"
#include "libavutil/frame.h"
#include "libavutil/imgutils.h"
#include "libavutil/opt.h"

#define FF_QP2LAMBDA 118

static void dump_hex(const uint8_t *p, int n)
{
    for (int i = 0; i < n; i++)
        printf("%02x", p[i]);
}

int main(int argc, char **argv)
{
    int w = argc > 1 ? atoi(argv[1]) : 32;
    int h = argc > 2 ? atoi(argv[2]) : 32;
    int qscale = argc > 3 ? atoi(argv[3]) : 2;
    int gop = argc > 4 ? atoi(argv[4]) : 2;
    int nframes = argc > 5 ? atoi(argv[5]) : 3;
    int pix_fmt = argc > 6 ? atoi(argv[6]) : 0;
    int pred = argc > 7 ? atoi(argv[7]) : 0;
    int motion_est = argc > 8 ? atoi(argv[8]) : 1;
    int flags = argc > 9 ? atoi(argv[9]) : 1;
    int bit_rate = argc > 10 ? atoi(argv[10]) : 200000;
    int refs = argc > 11 ? atoi(argv[11]) : 1;
    int dia_size = argc > 12 ? atoi(argv[12]) : 0;
    int me_cmp = argc > 13 ? atoi(argv[13]) : 0;

    const AVCodec *codec = avcodec_find_encoder_by_name("snow");
    if (!codec) { fprintf(stderr, "no snow encoder\n"); return 1; }
    AVCodecContext *c = avcodec_alloc_context3(codec);
    if (!c) return 1;
    c->width = w;
    c->height = h;
    c->pix_fmt = pix_fmt;
    c->time_base = (AVRational){ 1, 25 };
    c->framerate = (AVRational){ 25, 1 };
    c->bit_rate = bit_rate;
    c->gop_size = gop;
    c->max_b_frames = 0;
    c->flags |= AV_CODEC_FLAG_QSCALE;
    c->flags |= flags & (AV_CODEC_FLAG_PASS1 | AV_CODEC_FLAG_PASS2
                         | AV_CODEC_FLAG_4MV | AV_CODEC_FLAG_QPEL);
    c->global_quality = qscale * FF_QP2LAMBDA;
    c->thread_count = 1;
    c->refs = refs;
    c->dia_size = dia_size;
    c->me_cmp = c->me_sub_cmp = c->mb_cmp = me_cmp;

    AVDictionary *opts = NULL;
    av_dict_set(&opts, "pred", pred == 1 ? "dwt53" : "dwt97", 0);
    const char *me_str = motion_est == 0 ? "zero" : motion_est == 1 ? "epzs"
                       : motion_est == 2 ? "xone" : "iter";
    av_dict_set(&opts, "motion_est", me_str, 0);
    if (flags & 0x100) av_dict_set(&opts, "memc_only", "1", 0);
    if (flags & 0x200) av_dict_set(&opts, "no_bitstream", "1", 0);
    if (flags & 0x400) av_dict_set(&opts, "intra_penalty", "1", 0);
    if (avcodec_open2(c, codec, &opts) < 0) { fprintf(stderr, "open failed\n"); return 1; }
    av_dict_free(&opts);

    /* plane dimensions */
    int cw = w, ch = h;
    if (pix_fmt == AV_PIX_FMT_YUV420P) { cw = (w + 1) / 2; ch = (h + 1) / 2; }
    else if (pix_fmt == AV_PIX_FMT_YUV410P) { cw = (w + 3) / 4; ch = (h + 3) / 4; }
    int nb_planes = (pix_fmt == AV_PIX_FMT_GRAY8) ? 1 : 3;

    for (int f = 0; f < nframes; f++) {
        AVFrame *frame = av_frame_alloc();
        frame->format = pix_fmt;
        frame->width = w;
        frame->height = h;
        if (av_frame_get_buffer(frame, 0) < 0) return 1;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                frame->data[0][y * frame->linesize[0] + x] =
                    (uint8_t)((x * 4 + y * 3 + f * 11) & 0xff);
        for (int p = 1; p < nb_planes; p++)
            for (int y = 0; y < ch; y++)
                for (int x = 0; x < cw; x++)
                    frame->data[p][y * frame->linesize[p] + x] =
                        (uint8_t)((x * 2 + y * 5 + f * 7 + p * 50) & 0xff);
        frame->pts = f;
        frame->quality = c->global_quality;

        int ret = avcodec_send_frame(c, frame);
        if (ret < 0) { fprintf(stderr, "send failed %d\n", ret); return 1; }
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
