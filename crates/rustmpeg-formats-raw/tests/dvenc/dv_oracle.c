/*
 * DV encoder oracle harness for the Rust port of libavcodec/dvenc.c
 * (FFmpeg release/9.1, commit 08fe207).
 *
 * Links against the unmodified release/9.1 static libraries built with
 *   --disable-asm --disable-doc --enable-static --disable-shared --disable-debug
 * (ARCH=c, so BUF_BITS=32 in put_bits.h and all DSP is plain C).
 *
 * For every case it opens the real "dvvideo" encoder through the public
 * libavcodec API, feeds deterministic YUV frames and writes:
 *   <outdir>/cases.txt          one CASE line per case (config + frame sizes)
 *   <outdir>/<case>_f<N>.dv     raw encoded packet bytes
 *   <outdir>/<case>.open        return code for cases that fail to open
 *
 * The Rust test replays the same cases and compares byte for byte.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>
#include <libavutil/opt.h>

static uint32_t hash32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

/* Deterministic pixel pattern, replicated verbatim in the Rust test. */
static uint8_t dv_pix(int plane, int x, int y, int frame, int pattern)
{
    uint32_t h = hash32((uint32_t)x * 0x9E3779B1U +
                        (uint32_t)y * 0x85EBCA77U +
                        (uint32_t)plane * 0xC2B2AE3DU +
                        (uint32_t)frame * 0x27D4EB2FU);
    switch (pattern) {
    case 1: /* black */
        return 0;
    case 2: /* white */
        return 255;
    case 3: /* gradient */
        return (uint8_t)((x * 3 + y * 5 + frame * 7) & 0xff);
    default: /* mixed: 32x32 tiles of gradient / checker / noise / flat */
        switch ((x / 32 + y / 32) % 4) {
        case 0:
            return (uint8_t)((x * 3 + y * 5 + frame * 7) & 0xff);
        case 1:
            return (uint8_t)(((x / 8 + y / 8) & 1) ? 0xff : 0x00);
        case 2:
            return (uint8_t)h;
        default:
            return 128;
        }
    }
}

struct Case {
    const char *name;
    int width, height, pix_fmt;
    int tb_num, tb_den;
    int flags;
    int strict;
    int sar_num, sar_den;
    int quant_deadzone;
    int ildct_cmp;
    int dct_algo;
    int chroma_loc;
    int bits_per_raw_sample;
    int nframes;
    int frame_flags; /* AV_FRAME_FLAG_* applied to every frame */
    int pattern;     /* 0 mixed, 1 black, 2 white, 3 gradient */
};

static const struct Case cases[] = {
    /* name                 w    h   fmt  tb_num tb_den flags strict sar_n sar_d qdz ildct dct_algo chroma bps nfr fflags pat */
    { "ntsc411",            720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 0, 0, 0, 1, 7, 8, 0, 0, 0, 2, 0, 0 },
    { "pal420",             720, 576, AV_PIX_FMT_YUV420P, 1,    25,   0, 0, 0, 1, 7, 8, 0, 0, 0, 2, 0, 0 },
    { "pal411",             720, 576, AV_PIX_FMT_YUV411P, 1,    25,   0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 0 },
    { "dvpro50_ntsc",       720, 480, AV_PIX_FMT_YUV422P, 1001, 30000, 0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 0 },
    { "dvpro50_pal",        720, 576, AV_PIX_FMT_YUV422P, 1,    25,   0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 0 },
    { "1080i60",           1280, 1080, AV_PIX_FMT_YUV422P, 1001, 30000, 0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 0 },
    { "1080i50",           1440, 1080, AV_PIX_FMT_YUV422P, 1,    25,   0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 0 },
    { "720p60",             960, 720, AV_PIX_FMT_YUV422P, 1001, 60000, 0, 0, 0, 1, 7, 8, 0, 0, 0, 3, 0, 0 },
    { "720p50",             960, 720, AV_PIX_FMT_YUV422P, 1,    50,   0, 0, 0, 1, 7, 8, 0, 0, 0, 3, 0, 0 },
    { "iec61883_pal420",    720, 576, AV_PIX_FMT_YUV420P, 1,    25,   0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 0 },
    /* option / flag variations */
    { "ntsc411_qdz0",       720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 0, 0, 0, 1, 7, 0, 0, 0, 0, 1, 0, 0 },
    { "ntsc411_qdz1024",    720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 0, 0, 0, 1, 7, 1024, 0, 0, 0, 1, 0, 0 },
    { "pal420_sar16x9",     720, 576, AV_PIX_FMT_YUV420P, 1,    25,   0, 0, 16, 9, 7, 8, 0, 0, 0, 1, 0, 0 },
    { "pal420_topfield",    720, 576, AV_PIX_FMT_YUV420P, 1,    25,   0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 1 << 4, 0 },
    { "ntsc411_ildct_vsad", 720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 1 << 18, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 0 },
    { "ntsc411_ildct_vsse", 720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 1 << 18, 0, 0, 1, 7, 9, 0, 0, 0, 1, 0, 0 },
    { "ntsc411_ildct_satd", 720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 1 << 18, 0, 0, 1, 7, 2, 0, 0, 0, 1, 0, 0 },
    { "ntsc411_ildct_zero", 720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 1 << 18, 0, 0, 1, 7, 7, 0, 0, 0, 1, 0, 0 },
    { "ntsc411_ildct_bad",  720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 1 << 18, 0, 0, 1, 7, 0, 0, 0, 0, 1, 0, 0 },
    { "ntsc411_fastint",    720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 0, 0, 0, 1, 7, 8, 1, 0, 0, 1, 0, 0 },
    { "ntsc411_faan",       720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 0, 0, 0, 1, 7, 8, 6, 0, 0, 1, 0, 0 },
    { "1080i60_qdz0",      1280, 1080, AV_PIX_FMT_YUV422P, 1001, 30000, 0, 0, 0, 1, 7, 0, 0, 0, 0, 1, 0, 0 },
    { "720p60_qdz1024",     960, 720, AV_PIX_FMT_YUV422P, 1001, 60000, 0, 0, 0, 1, 7, 1024, 0, 0, 0, 1, 0, 0 },
    { "720p60_topfield",    960, 720, AV_PIX_FMT_YUV422P, 1001, 60000, 0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 1 << 4, 0 },
    { "1080i60_topfield",  1280, 1080, AV_PIX_FMT_YUV422P, 1001, 30000, 0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 1 << 4, 0 },
    /* frame content variations */
    { "ntsc411_black",      720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 1 },
    { "ntsc411_white",      720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 2 },
    { "ntsc411_gradient",   720, 480, AV_PIX_FMT_YUV411P, 1001, 30000, 0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 3 },
    /* error paths */
    { "badprofile",         720, 481, AV_PIX_FMT_YUV411P, 1001, 30000, 0, 0, 0, 1, 7, 8, 0, 0, 0, 1, 0, 0 },
    { "pal420_strict",      720, 576, AV_PIX_FMT_YUV420P, 1,    25,   0, 1, 0, 1, 7, 8, 0, 0, 0, 1, 0, 0 },
};

static int plane_height(int pix_fmt, int height)
{
    int padded = (height + 31) & ~31;
    if (pix_fmt == AV_PIX_FMT_YUV420P)
        return padded / 2;
    return padded;
}

static void fill_plane(uint8_t *data, int linesize, int ph, int plane, int frame, int pattern)
{
    for (int y = 0; y < ph; y++)
        for (int x = 0; x < linesize; x++)
            data[(size_t)y * linesize + x] = dv_pix(plane, x, y, frame, pattern);
}

/* Returns the number of frames actually encoded; *open_ret gets the
 * avcodec_open2 return code (0 on success). */
static int run_case(const struct Case *c, const char *outdir, int *open_ret, int *sizes)
{
    const AVCodec *codec = avcodec_find_encoder_by_name("dvvideo");
    AVCodecContext *ctx;
    AVFrame *frame;
    AVPacket *pkt;
    char path[1024];
    int ret;
    int n = 0;

    *open_ret = 0;
    if (!codec) {
        *open_ret = -9999;
        return 0;
    }
    ctx = avcodec_alloc_context3(codec);
    if (!ctx) {
        *open_ret = -9998;
        return 0;
    }
    ctx->width  = c->width;
    ctx->height = c->height;
    ctx->pix_fmt = c->pix_fmt;
    ctx->time_base = (AVRational){ c->tb_num, c->tb_den };
    ctx->flags = c->flags;
    ctx->strict_std_compliance = c->strict;
    ctx->sample_aspect_ratio = (AVRational){ c->sar_num, c->sar_den };
    ctx->chroma_sample_location = c->chroma_loc;
    ctx->bits_per_raw_sample = c->bits_per_raw_sample;
    ctx->thread_count = 1;
    av_opt_set_int(ctx, "quant_deadzone", c->quant_deadzone, 0);
    av_opt_set_int(ctx, "ildctcmp", c->ildct_cmp, 0);
    av_opt_set_int(ctx, "dct", c->dct_algo, 0);

    ret = avcodec_open2(ctx, codec, NULL);
    *open_ret = ret;
    if (ret < 0) {
        snprintf(path, sizeof(path), "%s/%s.open", outdir, c->name);
        FILE *f = fopen(path, "w");
        if (f) { fprintf(f, "%d\n", ret); fclose(f); }
        avcodec_free_context(&ctx);
        return 0;
    }

    frame = av_frame_alloc();
    pkt = av_packet_alloc();
    if (!frame || !pkt) {
        avcodec_free_context(&ctx);
        return 0;
    }

    for (int f = 0; f < c->nframes; f++) {
        frame->format = c->pix_fmt;
        frame->width  = c->width;
        frame->height = c->height;
        frame->flags  = c->frame_flags;
        frame->pts    = f;
        ret = av_frame_get_buffer(frame, 32);
        if (ret < 0)
            break;
        /* Zero the whole allocation (including FFmpeg's padding) so the
         * hadamard over-read in the SATD path is deterministic. */
        if (frame->buf[0])
            memset(frame->buf[0]->data, 0, frame->buf[0]->size);
        int padded = (c->height + 31) & ~31;
        fill_plane(frame->data[0], frame->linesize[0], padded, 0, f, c->pattern);
        fill_plane(frame->data[1], frame->linesize[1], plane_height(c->pix_fmt, c->height), 1, f, c->pattern);
        fill_plane(frame->data[2], frame->linesize[2], plane_height(c->pix_fmt, c->height), 2, f, c->pattern);

        ret = avcodec_send_frame(ctx, frame);
        if (ret < 0)
            break;
        ret = avcodec_receive_packet(ctx, pkt);
        if (ret < 0)
            break;
        sizes[n] = pkt->size;
        snprintf(path, sizeof(path), "%s/%s_f%d.dv", outdir, c->name, f);
        FILE *out = fopen(path, "wb");
        if (!out)
            break;
        fwrite(pkt->data, 1, pkt->size, out);
        fclose(out);
        av_packet_unref(pkt);
        n++;
        av_frame_unref(frame);
    }

    av_packet_free(&pkt);
    av_frame_free(&frame);
    avcodec_free_context(&ctx);
    return n;
}

int main(int argc, char **argv)
{
    const char *outdir = argc > 1 ? argv[1] : ".";
    char path[1024];
    FILE *idx;

    snprintf(path, sizeof(path), "%s/cases.txt", outdir);
    idx = fopen(path, "w");
    if (!idx) { perror(path); return 1; }

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const struct Case *c = &cases[i];
        int sizes[8] = {0};
        int open_ret = 0;
        int n = run_case(c, outdir, &open_ret, sizes);
        fprintf(idx, "CASE %s %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d",
                c->name, c->width, c->height, c->pix_fmt, c->tb_num, c->tb_den,
                c->flags, c->strict, c->sar_num, c->sar_den, c->quant_deadzone,
                c->ildct_cmp, c->dct_algo, c->chroma_loc, c->bits_per_raw_sample,
                c->nframes, c->frame_flags, c->pattern, open_ret, n);
        for (int f = 0; f < n; f++)
            fprintf(idx, " %d", sizes[f]);
        fprintf(idx, "\n");
    }
    fclose(idx);
    return 0;
}
