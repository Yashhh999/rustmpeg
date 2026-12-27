/*
 * C oracle harness for libavcodec/frame_thread_encoder.c (FFmpeg release/9.1).
 *
 * Compiles the REAL frame_thread_encoder.c against faithful stub headers and
 * a mock ff_encode_encode_cb that echoes the input frame's pts into an 8-byte
 * packet. The driver exercises:
 *
 *   ring  - the FIFO ring buffer: submit N frames one at a time (each call
 *           also collects), then drain with NULL frames. The collected packet
 *           sequence, return codes and got_packet flags are deterministic
 *           (the ring guarantees FIFO regardless of worker scheduling).
 *   init  - the ff_frame_thread_encoder_init gating: thread_type / codec
 *           capability / thread_count limits, the MJPEG auto & CBR special
 *           cases, the huffyuv first-pass special case and the auto
 *           thread-count (av_cpu_count == 4) path.
 *
 * stdout is the deterministic fixture; stderr carries the av_log messages.
 */
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "frame_thread_encoder.h"
#include "avcodec_internal.h"
#include "codec_par.h"
#include "pthread_internal.h"

/* ------------------------------------------------------------------ */
/* mock encoder                                                       */
/* ------------------------------------------------------------------ */

static atomic_int g_encode_count = 0;

int ff_encode_encode_cb(AVCodecContext *avctx, AVPacket *avpkt, AVFrame *frame,
                        int *got_packet)
{
    (void)avctx;
    *got_packet = 0;
    if (!frame)
        return 0;
    int64_t pts = frame->pts;
    atomic_fetch_add(&g_encode_count, 1);
    avpkt->data = (uint8_t *)malloc(8);
    memcpy(avpkt->data, &pts, 8);
    avpkt->size = 8;
    avpkt->pts = pts;
    *got_packet = 1;
    return 0;
}

/* ------------------------------------------------------------------ */
/* stub codec framework                                               */
/* ------------------------------------------------------------------ */

AVCodecContext *avcodec_alloc_context3(const AVCodec *codec)
{
    AVCodecContext *avctx = (AVCodecContext *)calloc(1, sizeof(*avctx));
    AVCodecInternal *internal = (AVCodecInternal *)calloc(1, sizeof(*internal));
    avctx->codec = codec;
    avctx->internal = internal;
    avctx->codec_id = codec ? codec->id : 0;
    avctx->thread_count = 1;
    avctx->thread_type = FF_THREAD_SLICE | FF_THREAD_FRAME;
    return avctx;
}

void avcodec_free_context(AVCodecContext **pavctx)
{
    if (!pavctx || !*pavctx)
        return;
    free((*pavctx)->internal);
    free(*pavctx);
    *pavctx = NULL;
}

int avcodec_open2(AVCodecContext *avctx, const AVCodec *codec, void *options)
{
    (void)options;
    if (codec)
        avctx->codec = codec;
    return 0;
}

AVCodecParameters *avcodec_parameters_alloc(void)
{
    return (AVCodecParameters *)calloc(1, sizeof(AVCodecParameters));
}

void avcodec_parameters_free(AVCodecParameters **par)
{
    if (par) {
        free(*par);
        *par = NULL;
    }
}

int avcodec_parameters_from_context(AVCodecParameters *par,
                                    const AVCodecContext *codec)
{
    par->codec_type = codec->codec_type;
    par->codec_id = codec->codec_id;
    return 0;
}

int avcodec_parameters_to_context(AVCodecContext *codec,
                                  const AVCodecParameters *par)
{
    codec->codec_type = par->codec_type;
    codec->codec_id = par->codec_id;
    return 0;
}

/* ------------------------------------------------------------------ */
/* stub pthread.c                                                     */
/* ------------------------------------------------------------------ */

int ff_pthread_init(void *obj, const unsigned offsets[])
{
    const unsigned *cur_offset = offsets;
    unsigned cnt = 0;
    int err = 0;

#define PTHREAD_INIT_LOOP(type)                                               \
    for (; *(++cur_offset) != THREAD_SENTINEL; cnt++) {                       \
        pthread_##type##_t *dst = (void *)((char *)obj + *cur_offset);        \
        err = pthread_##type##_init(dst, NULL);                               \
        if (err) {                                                            \
            err = AVERROR(err);                                               \
            goto fail;                                                        \
        }                                                                     \
    }
    PTHREAD_INIT_LOOP(mutex)
    PTHREAD_INIT_LOOP(cond)

fail:
    *(unsigned *)((char *)obj + offsets[0]) = cnt;
    return err;
}

void ff_pthread_free(void *obj, const unsigned offsets[])
{
    unsigned cnt = *(unsigned *)((char *)obj + offsets[0]);
    const unsigned *cur_offset = offsets;

    *(unsigned *)((char *)obj + offsets[0]) = 0;

    for (; *(++cur_offset) != THREAD_SENTINEL && cnt; cnt--)
        pthread_mutex_destroy((pthread_mutex_t *)((char *)obj + *cur_offset));
    for (; *(++cur_offset) != THREAD_SENTINEL && cnt; cnt--)
        pthread_cond_destroy((pthread_cond_t *)((char *)obj + *cur_offset));
}

/* ------------------------------------------------------------------ */
/* driver                                                             */
/* ------------------------------------------------------------------ */

static AVCodec g_codec = {
    "mock", "mock encoder", 0 /* AVMEDIA_TYPE_VIDEO */, AV_CODEC_ID_RAWVIDEO,
    AV_CODEC_CAP_FRAME_THREADS,
};

static AVCodecContext *make_ctx(int thread_count, int thread_type, int caps,
                                int codec_id)
{
    g_codec.capabilities = caps;
    g_codec.id = codec_id;
    AVCodecContext *avctx = avcodec_alloc_context3(&g_codec);
    avctx->thread_count = thread_count;
    avctx->thread_type = thread_type;
    avctx->codec_type = 0;
    return avctx;
}

static void free_ctx(AVCodecContext *avctx)
{
    if (avctx->internal->frame_thread_encoder)
        ff_frame_thread_encoder_free(avctx);
    avcodec_free_context(&avctx);
}

static void scenario_ring(int thread_count, int nframes, const char *label)
{
    AVCodecContext *avctx =
        make_ctx(thread_count, FF_THREAD_FRAME, AV_CODEC_CAP_FRAME_THREADS,
                 AV_CODEC_ID_RAWVIDEO);
    atomic_store(&g_encode_count, 0);
    int ret = ff_frame_thread_encoder_init(avctx);
    printf("RING %s init=%d tc=%d ctx=%d\n", label, ret, avctx->thread_count,
           avctx->internal->frame_thread_encoder ? 1 : 0);
    if (ret < 0 || !avctx->internal->frame_thread_encoder) {
        free_ctx(avctx);
        return;
    }
    /*
     * The ring buffer collects packets strictly in FIFO order regardless of
     * worker scheduling, so the collected pts sequence, the total count and
     * the per-call return codes (always 0: the mock returns 0 and early
     * returns are 0) are deterministic. Which *call* collects a given packet
     * is a worker-timing race and is deliberately not part of the fixture.
     */
    int64_t seq[512];
    int nseq = 0;
    printf("RING %s sub_rets=", label);
    for (int i = 0; i < nframes; i++) {
        AVFrame *frame = av_frame_alloc();
        frame->pts = i;
        AVPacket *pkt = av_packet_alloc();
        int got = 0;
        ret = ff_thread_video_encode_frame(avctx, pkt, frame, &got);
        printf("%s%d", i ? "," : "", ret);
        if (got)
            seq[nseq++] = pkt->pts;
        av_packet_free(&pkt);
        av_frame_free(&frame);
    }
    printf("\n");
    for (;;) {
        AVPacket *pkt = av_packet_alloc();
        int got = 0;
        ret = ff_thread_video_encode_frame(avctx, pkt, NULL, &got);
        if (!got) {
            av_packet_free(&pkt);
            break;
        }
        seq[nseq++] = pkt->pts;
        av_packet_free(&pkt);
    }
    printf("RING %s seq=", label);
    for (int i = 0; i < nseq; i++)
        printf("%s%" PRId64, i ? "," : "", seq[i]);
    printf("\nRING %s count=%d encoded=%d\n", label, nseq,
           atomic_load(&g_encode_count));
    free_ctx(avctx);
}

static void scenario_init(void)
{
    int ret;
    /* g1: thread_type without FF_THREAD_FRAME -> disabled */
    AVCodecContext *a = make_ctx(4, 0, AV_CODEC_CAP_FRAME_THREADS, AV_CODEC_ID_MJPEG);
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g1 ret=%d\n", ret);
    free_ctx(a);

    /* g2: codec without AV_CODEC_CAP_FRAME_THREADS -> disabled */
    a = make_ctx(4, FF_THREAD_FRAME, 0, AV_CODEC_ID_MJPEG);
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g2 ret=%d\n", ret);
    free_ctx(a);

    /* g3: thread_count == 1 -> disabled */
    a = make_ctx(1, FF_THREAD_FRAME, AV_CODEC_CAP_FRAME_THREADS, AV_CODEC_ID_MJPEG);
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g3 ret=%d\n", ret);
    free_ctx(a);

    /* g4: thread_count > MAX_THREADS -> AVERROR(EINVAL) */
    a = make_ctx(65, FF_THREAD_FRAME, AV_CODEC_CAP_FRAME_THREADS, AV_CODEC_ID_MJPEG);
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g4 ret=%d\n", ret);
    free_ctx(a);

    /* g5: MJPEG auto thread count, no QSCALE -> forced to 1 -> disabled */
    a = make_ctx(0, FF_THREAD_FRAME, AV_CODEC_CAP_FRAME_THREADS, AV_CODEC_ID_MJPEG);
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g5 ret=%d tc=%d\n", ret, a->thread_count);
    free_ctx(a);

    /* g6: MJPEG 2 threads, no QSCALE -> warning, still enabled */
    a = make_ctx(2, FF_THREAD_FRAME, AV_CODEC_CAP_FRAME_THREADS, AV_CODEC_ID_MJPEG);
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g6 ret=%d tc=%d\n", ret, a->thread_count);
    free_ctx(a);

    /* g7: MJPEG 2 threads, QSCALE -> no warning, enabled */
    a = make_ctx(2, FF_THREAD_FRAME, AV_CODEC_CAP_FRAME_THREADS, AV_CODEC_ID_MJPEG);
    a->flags = AV_CODEC_FLAG_QSCALE;
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g7 ret=%d tc=%d\n", ret, a->thread_count);
    free_ctx(a);

    /* g8: huffyuv first pass -> forced to 1 -> disabled */
    a = make_ctx(4, FF_THREAD_FRAME, AV_CODEC_CAP_FRAME_THREADS, AV_CODEC_ID_HUFFYUV);
    a->flags = AV_CODEC_FLAG_PASS1;
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g8 ret=%d tc=%d\n", ret, a->thread_count);
    free_ctx(a);

    /* g9: ffvhuff auto thread count, no special case -> av_cpu_count (4) */
    a = make_ctx(0, FF_THREAD_FRAME, AV_CODEC_CAP_FRAME_THREADS, AV_CODEC_ID_FFVHUFF);
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g9 ret=%d tc=%d\n", ret, a->thread_count);
    free_ctx(a);

    /* g10: auto thread count (non-MJPEG) -> av_cpu_count (4) */
    a = make_ctx(0, FF_THREAD_FRAME, AV_CODEC_CAP_FRAME_THREADS, AV_CODEC_ID_RAWVIDEO);
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g10 ret=%d tc=%d\n", ret, a->thread_count);
    free_ctx(a);

    /* g11: thread_type slice only -> disabled */
    a = make_ctx(4, FF_THREAD_SLICE, AV_CODEC_CAP_FRAME_THREADS, AV_CODEC_ID_RAWVIDEO);
    ret = ff_frame_thread_encoder_init(a);
    printf("INIT g11 ret=%d\n", ret);
    free_ctx(a);
}

int main(void)
{
    printf("=== frame_thread_encoder.c oracle (release/9.1) ===\n");
    scenario_init();
    scenario_ring(2, 10, "tc2");
    scenario_ring(3, 10, "tc3");
    scenario_ring(4, 7, "tc4");
    scenario_ring(1, 5, "tc1");
    printf("=== end ===\n");
    return 0;
}
