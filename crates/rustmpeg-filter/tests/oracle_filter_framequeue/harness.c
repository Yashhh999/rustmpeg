/*
 * Deterministic transcript harness for libavfilter/framequeue.c (FFmpeg
 * release/9.1), compiled verbatim against the static libavutil.a of the
 * /home/vscode/ffmpeg9 build tree (release/9.1, git 08fe207,
 * --disable-asm --enable-static, ASSERT_LEVEL undefined so av_assert1 and
 * check_consistency are compiled out, CONFIG_MEMORY_POISONING 0).
 *
 * Every printed value is address-independent:
 *  - queue struct fields (allocated, tail, queued, the total_* counters,
 *    samples_skipped), the shared FFFrameQueueGlobal fields, return codes;
 *  - frame fields (nb_samples, format, pts, sample_rate, ch_layout
 *    nb_channels, linesize[0]) and per-plane data offsets.  Each plane gets
 *    its own av_malloc'd buffer and the offset is printed relative to that
 *    plane's own base, so no heap address ever leaks into the transcript
 *    (the huge-channel wrapping case relies on uintptr_t subtraction, which
 *    is well-defined modular arithmetic).
 *
 * Build (see build.sh):
 *   gcc -O2 -fwrapv -I$FF9 -I$FF9/libavutil -DHAVE_AV_CONFIG_H ... \
 *       harness.c $FF9/libavfilter/framequeue.c $FF9/libavutil/libavutil.a \
 *       -lm -lpthread -latomic -lz
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <inttypes.h>

#include "libavutil/frame.h"
#include "libavutil/channel_layout.h"
#include "libavutil/samplefmt.h"
#include "libavutil/rational.h"
#include "libavutil/mem.h"
#include "libavfilter/framequeue.h"

/* ------------------------------------------------------------------ */
/* Frame factory: every plane is its own av_malloc'd buffer; the base    */
/* pointers are stashed in a FrameInfo hung off AVFrame.opaque (framequeue */
/* never touches opaque, and av_frame_unref only memsets it).            */
/* ------------------------------------------------------------------ */

#define MAX_PLANES 64

typedef struct {
    uint8_t *plane[MAX_PLANES];
    int nplanes;
} FrameInfo;

static AVFrame *make_frame(int format, int channels, int nb_samples,
                           int64_t pts, int sample_rate, int stride)
{
    AVFrame *f = av_frame_alloc();
    int planar = av_sample_fmt_is_planar(format);
    int planes = planar ? channels : 1;
    FrameInfo *info;

    if (planes < 0)
        planes = 0;
    if (planes > MAX_PLANES) {
        fprintf(stderr, "make_frame: too many planes (%d)\n", planes);
        abort();
    }
    info = av_mallocz(sizeof(*info));
    info->nplanes = planes;

    f->format = format;
    f->ch_layout.nb_channels = channels;
    f->ch_layout.order = AV_CHANNEL_ORDER_UNSPEC;
    f->nb_samples = nb_samples;
    f->pts = pts;
    f->sample_rate = sample_rate;
    f->linesize[0] = stride;
    if (planes <= AV_NUM_DATA_POINTERS) {
        f->extended_data = f->data;
        for (int i = 0; i < planes; i++) {
            info->plane[i] = av_malloc((size_t)stride + 64);
            f->data[i] = info->plane[i];
        }
    } else {
        f->extended_data = av_calloc((size_t)planes, sizeof(*f->extended_data));
        for (int i = 0; i < planes; i++) {
            info->plane[i] = av_malloc((size_t)stride + 64);
            f->extended_data[i] = info->plane[i];
        }
        for (int i = 0; i < AV_NUM_DATA_POINTERS; i++)
            f->data[i] = f->extended_data[i];
    }
    f->opaque = info;
    return f;
}

static void free_frame(AVFrame **f)
{
    FrameInfo *info;
    if (!*f)
        return;
    info = (*f)->opaque;
    if (info) {
        for (int i = 0; i < info->nplanes; i++)
            av_free(info->plane[i]);
        av_free(info);
    }
    av_frame_free(f);
}

/* ------------------------------------------------------------------ */
/* Dump helpers                                                        */
/* ------------------------------------------------------------------ */

static void dump_gq(const char *tag, const FFFrameQueueGlobal *g)
{
    printf("%s max=%" PRIu64 " q=%" PRIu64 "\n",
           tag, (uint64_t)g->max_queued, (uint64_t)g->queued);
}

static void dump_q(const char *tag, const FFFrameQueue *fq)
{
    printf("%s alloc=%" PRIu64 " tail=%" PRIu64 " q=%" PRIu64 " gq=%" PRId64
           " tfh=%" PRIu64 " tft=%" PRIu64 " tsh=%" PRIu64 " tst=%" PRIu64 " sk=%d\n",
           tag,
           (uint64_t)fq->allocated, (uint64_t)fq->tail, (uint64_t)fq->queued,
           fq->global ? (int64_t)fq->global->queued : -1,
           fq->total_frames_head, fq->total_frames_tail,
           fq->total_samples_head, fq->total_samples_tail, fq->samples_skipped);
}

static void dump_f(const char *tag, const AVFrame *f)
{
    const FrameInfo *info = f->opaque;
    printf("%s ns=%d fmt=%d pts=%" PRId64 " sr=%d ch=%d ls0=%d",
           tag, f->nb_samples, f->format, f->pts, f->sample_rate,
           f->ch_layout.nb_channels, f->linesize[0]);
    for (int i = 0; i < AV_NUM_DATA_POINTERS; i++) {
        if (info && i < info->nplanes && f->data[i])
            printf(" d%d=%" PRId64, i,
                   (int64_t)((uintptr_t)f->data[i] - (uintptr_t)info->plane[i]));
        else
            printf(" d%d=-", i);
    }
    if (info) {
        for (int i = AV_NUM_DATA_POINTERS; i < info->nplanes; i++)
            printf(" e%d=%" PRId64, i,
                   (int64_t)((uintptr_t)f->extended_data[i] - (uintptr_t)info->plane[i]));
    }
    printf("\n");
}

/* ------------------------------------------------------------------ */
/* Scenarios                                                           */
/* ------------------------------------------------------------------ */

static FFFrameQueueGlobal g_global;

static void sc_global_init(void)
{
    FFFrameQueueGlobal g;
    memset(&g, 0, sizeof(g));
    printf("== global_init ==\n");
    dump_gq("gzero", &g);
    ff_framequeue_global_init(&g);
    dump_gq("ginit", &g);
    /* re-init is idempotent */
    ff_framequeue_global_init(&g);
    dump_gq("ginit2", &g);
}

static void sc_basic(void)
{
    FFFrameQueue fq;
    AVFrame *f;
    int ret;

    memset(&fq, 0, sizeof(fq));
    printf("== basic ==\n");
    dump_q("bzero", &fq);
    ff_framequeue_init(&fq, &g_global);
    dump_q("binit", &fq);

    for (int i = 0; i < 3; i++) {
        char tag[32];
        f = make_frame(AV_SAMPLE_FMT_S16P, 2, 100 * (i + 1), 1000 + i, 48000,
                       200 * (i + 1));
        ret = ff_framequeue_add(&fq, f);
        printf("badd%d ret=%d\n", i, ret);
        dump_q("bq", &fq);
        dump_f("bpeek0", ff_framequeue_peek(&fq, 0));
        snprintf(tag, sizeof(tag), "bpeek%d", i);
        dump_f(tag, ff_framequeue_peek(&fq, (size_t)i));
        printf("bqf=%" PRIu64 " bqs=%" PRIu64 "\n",
               (uint64_t)ff_framequeue_queued_frames(&fq),
               ff_framequeue_queued_samples(&fq));
    }

    /* update_peeked is an empty marker: state must not move */
    ff_framequeue_update_peeked(&fq, 0);
    ff_framequeue_update_peeked(&fq, 2);
    dump_q("bupd", &fq);

    for (int i = 0; i < 3; i++) {
        AVFrame *t = ff_framequeue_take(&fq);
        dump_f("btake", t);
        dump_q("bq", &fq);
        free_frame(&t);
    }
    printf("bempty qf=%" PRIu64 " qs=%" PRIu64 "\n",
           (uint64_t)ff_framequeue_queued_frames(&fq),
           ff_framequeue_queued_samples(&fq));
    ff_framequeue_free(&fq);
    dump_q("bfree", &fq);
}

static void sc_ring(void)
{
    FFFrameQueue fq;
    AVFrame *f;
    int ret;

    memset(&fq, 0, sizeof(fq));
    ff_framequeue_init(&fq, &g_global);
    printf("== ring ==\n");

    /* 20 adds: growth 1 -> 8 (2nd add), 8 -> 16 (9th), 16 -> 32 (17th) */
    for (int i = 0; i < 20; i++) {
        f = make_frame(AV_SAMPLE_FMT_S16P, 2, i + 1, 1000 + i, 48000, 64);
        ret = ff_framequeue_add(&fq, f);
        printf("radd%d ret=%d\n", i, ret);
        dump_q("rq", &fq);
    }

    /* 5 takes: tail = 5, q = 15, allocated = 32 */
    for (int i = 0; i < 5; i++) {
        AVFrame *t = ff_framequeue_take(&fq);
        dump_f("rtake", t);
        free_frame(&t);
        dump_q("rq", &fq);
    }

    /* 20 more adds: growth 32 -> 64 with tail != 0 (memmove path) */
    for (int i = 0; i < 20; i++) {
        f = make_frame(AV_SAMPLE_FMT_S16P, 2, 100 + i, 2000 + i, 48000, 64);
        ret = ff_framequeue_add(&fq, f);
        printf("radd2_%d ret=%d\n", i, ret);
        dump_q("rq", &fq);
    }

    /* peek everything: verifies ring order across the wrap */
    {
        size_t n = ff_framequeue_queued_frames(&fq);
        for (size_t i = 0; i < n; i++) {
            char tag[32];
            snprintf(tag, sizeof(tag), "rpk%zu", i);
            dump_f(tag, ff_framequeue_peek(&fq, i));
        }
        printf("rqf=%" PRIu64 " rqs=%" PRIu64 "\n",
               (uint64_t)n, ff_framequeue_queued_samples(&fq));
    }
    ff_framequeue_free(&fq);
    dump_q("rfree", &fq);
}

static void sc_cap(void)
{
    FFFrameQueueGlobal g2, g3;
    FFFrameQueue q1, q2, q3;
    AVFrame *f;
    AVFrame *t;
    int ret;

    printf("== cap ==\n");
    memset(&g2, 0, sizeof(g2));
    ff_framequeue_global_init(&g2);
    g2.max_queued = 3;
    dump_gq("capg", &g2);

    memset(&q1, 0, sizeof(q1));
    memset(&q2, 0, sizeof(q2));
    ff_framequeue_init(&q1, &g2);
    ff_framequeue_init(&q2, &g2);

    for (int i = 0; i < 2; i++) {
        f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 100 + i, 48000, 20);
        ret = ff_framequeue_add(&q1, f);
        printf("capq1add%d ret=%d\n", i, ret);
        dump_q("capq1", &q1);
        dump_gq("capg", &g2);
    }
    f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 200, 48000, 20);
    ret = ff_framequeue_add(&q2, f);
    printf("capq2add0 ret=%d\n", ret);
    dump_q("capq2", &q2);
    dump_gq("capg", &g2);

    /* global limit reached: add fails, queue unchanged */
    f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 300, 48000, 20);
    ret = ff_framequeue_add(&q1, f);
    printf("capq1full ret=%d\n", ret);
    free_frame(&f);
    dump_q("capq1", &q1);
    dump_gq("capg", &g2);

    /* taking from q2 frees global budget for q1 */
    t = ff_framequeue_take(&q2);
    dump_f("captake", t);
    free_frame(&t);
    dump_q("capq2", &q2);
    dump_gq("capg", &g2);

    f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 300, 48000, 20);
    ret = ff_framequeue_add(&q1, f);
    printf("capq1retry ret=%d\n", ret);
    dump_q("capq1", &q1);
    dump_gq("capg", &g2);

    ff_framequeue_free(&q1);
    ff_framequeue_free(&q2);
    dump_gq("capg_end", &g2);

    /* max_queued = 0: every add fails */
    memset(&g3, 0, sizeof(g3));
    ff_framequeue_global_init(&g3);
    g3.max_queued = 0;
    memset(&q3, 0, sizeof(q3));
    ff_framequeue_init(&q3, &g3);
    f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 400, 48000, 20);
    ret = ff_framequeue_add(&q3, f);
    printf("capzero ret=%d\n", ret);
    free_frame(&f);
    dump_q("capq3", &q3);
    dump_gq("capg3", &g3);
    ff_framequeue_free(&q3);
}

/* One skip_samples matrix cell. */
static void skip_case(const char *tag, int format, int channels, int nb_samples,
                      int64_t pts, int sample_rate, int tb_num, int tb_den,
                      int nskip)
{
    FFFrameQueue fq;
    AVFrame *f;
    AVFrame *t;
    int bps = av_get_bytes_per_sample(format);
    int planar = av_sample_fmt_is_planar(format);
    int stride = planar ? nb_samples * bps : nb_samples * bps * channels;
    int ret;

    memset(&fq, 0, sizeof(fq));
    ff_framequeue_init(&fq, &g_global);
    f = make_frame(format, channels, nb_samples, pts, sample_rate, stride);
    ret = ff_framequeue_add(&fq, f);
    printf("%s add=%d\n", tag, ret);
    dump_q("skq", &fq);
    dump_f("skf", ff_framequeue_peek(&fq, 0));
    ff_framequeue_skip_samples(&fq, (size_t)nskip, av_make_q(tb_num, tb_den));
    dump_f("skf", ff_framequeue_peek(&fq, 0));
    dump_q("skq", &fq);
    printf("%s qs=%" PRIu64 "\n", tag, ff_framequeue_queued_samples(&fq));
    t = ff_framequeue_take(&fq);
    dump_f("skt", t);
    dump_q("skq", &fq);
    free_frame(&t);
    ff_framequeue_free(&fq);
}

static void sc_skip_matrix(void)
{
    printf("== skip_matrix ==\n");
    skip_case("s16p2", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 1, 48000, 100);
    skip_case("s16p2tb1k", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 1, 1000, 100);
    skip_case("s16pk2", AV_SAMPLE_FMT_S16, 2, 1000, 1000, 48000, 1, 48000, 100);
    skip_case("s16pk1", AV_SAMPLE_FMT_S16, 1, 1000, 1000, 48000, 1, 48000, 100);
    skip_case("u8p1", AV_SAMPLE_FMT_U8P, 1, 1000, 1000, 8000, 1, 8000, 100);
    skip_case("u8pk1", AV_SAMPLE_FMT_U8, 1, 1000, 1000, 8000, 1, 8000, 100);
    skip_case("fltp6", AV_SAMPLE_FMT_FLTP, 6, 1000, 1000, 44100, 1, 1000, 333);
    skip_case("fltpk6", AV_SAMPLE_FMT_FLT, 6, 1000, 1000, 44100, 1, 1000, 333);
    skip_case("dblp2", AV_SAMPLE_FMT_DBLP, 2, 1000, 1000, 96000, 1, 96000, 1);
    skip_case("dblpk2", AV_SAMPLE_FMT_DBL, 2, 1000, 1000, 96000, 1, 96000, 1);
    skip_case("s64p2", AV_SAMPLE_FMT_S64P, 2, 1000, 1000, 192000, 1, 192000, 1);
    skip_case("s64pk2", AV_SAMPLE_FMT_S64, 2, 1000, 1000, 192000, 1, 192000, 1);
    skip_case("s16p8", AV_SAMPLE_FMT_S16P, 8, 1000, 1000, 48000, 1, 48000, 100);
    skip_case("s16p10", AV_SAMPLE_FMT_S16P, 10, 1000, 1000, 48000, 1, 48000, 100);
    skip_case("fltp10", AV_SAMPLE_FMT_FLTP, 10, 1000, 1000, 48000, 1, 48000, 100);
    skip_case("nopts", AV_SAMPLE_FMT_S16P, 2, 1000, AV_NOPTS_VALUE, 48000, 1, 48000, 100);
    skip_case("sr0", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 0, 1, 48000, 100);
    skip_case("tb01", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 0, 1, 100);
    skip_case("tb10", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 1, 0, 100);
    skip_case("tb00", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 0, 0, 100);
    skip_case("roundhalf", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 2, 1, 1, 1);
    skip_case("tbFilm", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 30000, 1001, 100);
    skip_case("negpts", AV_SAMPLE_FMT_S16P, 2, 1000, -1000, 48000, 1, 48000, 100);
    skip_case("skip0", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 1, 48000, 0);
    skip_case("skip999", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 1, 48000, 999);
    skip_case("skipall", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 1, 48000, 1000);
    skip_case("skipover", AV_SAMPLE_FMT_S16P, 2, 1000, 1000, 48000, 1, 48000, 1005);
    skip_case("ch0", AV_SAMPLE_FMT_S16P, 0, 1000, 1000, 48000, 1, 48000, 100);
    skip_case("fmtnone", AV_SAMPLE_FMT_NONE, 2, 1000, 1000, 48000, 1, 48000, 100);
    skip_case("ptsmax", AV_SAMPLE_FMT_S16P, 2, 1000, INT64_MAX, 48000, 1, 48000, 100);
}

static void sc_skip_life(void)
{
    FFFrameQueue fq;
    AVFrame *a, *b, *c, *t;

    printf("== skip_life ==\n");

    /* double skip on the same head frame */
    memset(&fq, 0, sizeof(fq));
    ff_framequeue_init(&fq, &g_global);
    a = make_frame(AV_SAMPLE_FMT_S16P, 2, 1000, 5000, 48000, 2000);
    ff_framequeue_add(&fq, a);
    ff_framequeue_skip_samples(&fq, 100, av_make_q(1, 48000));
    dump_f("sl1", ff_framequeue_peek(&fq, 0));
    dump_q("slq", &fq);
    ff_framequeue_skip_samples(&fq, 200, av_make_q(1, 48000));
    dump_f("sl1", ff_framequeue_peek(&fq, 0));
    dump_q("slq", &fq);
    t = ff_framequeue_take(&fq);
    dump_f("slt", t);
    free_frame(&t);
    ff_framequeue_free(&fq);

    /* skip the head after some takes: head is now B */
    memset(&fq, 0, sizeof(fq));
    ff_framequeue_init(&fq, &g_global);
    a = make_frame(AV_SAMPLE_FMT_S16P, 2, 100, 1000, 48000, 200);
    b = make_frame(AV_SAMPLE_FMT_S16P, 2, 200, 2000, 48000, 400);
    c = make_frame(AV_SAMPLE_FMT_S16P, 2, 300, 3000, 48000, 600);
    ff_framequeue_add(&fq, a);
    ff_framequeue_add(&fq, b);
    ff_framequeue_add(&fq, c);
    t = ff_framequeue_take(&fq);
    dump_f("sl2takeA", t);
    free_frame(&t);
    ff_framequeue_skip_samples(&fq, 50, av_make_q(1, 48000));
    dump_f("sl2", ff_framequeue_peek(&fq, 0));
    dump_q("slq", &fq);
    t = ff_framequeue_take(&fq);
    dump_f("sl2takeB", t);
    free_frame(&t);
    t = ff_framequeue_take(&fq);
    dump_f("sl2takeC", t);
    free_frame(&t);
    dump_q("slq", &fq);
    ff_framequeue_free(&fq);

    /* skip, then add, then take: both frames keep their own accounting */
    memset(&fq, 0, sizeof(fq));
    ff_framequeue_init(&fq, &g_global);
    a = make_frame(AV_SAMPLE_FMT_S16P, 2, 100, 1000, 48000, 200);
    b = make_frame(AV_SAMPLE_FMT_S16P, 2, 200, 2000, 48000, 400);
    ff_framequeue_add(&fq, a);
    ff_framequeue_skip_samples(&fq, 10, av_make_q(1, 48000));
    ff_framequeue_add(&fq, b);
    dump_f("sl3", ff_framequeue_peek(&fq, 0));
    dump_f("sl3", ff_framequeue_peek(&fq, 1));
    dump_q("slq", &fq);
    printf("sl3 qs=%" PRIu64 "\n", ff_framequeue_queued_samples(&fq));
    t = ff_framequeue_take(&fq);
    dump_f("sl3t", t);
    free_frame(&t);
    t = ff_framequeue_take(&fq);
    dump_f("sl3t", t);
    free_frame(&t);
    dump_q("slq", &fq);
    ff_framequeue_free(&fq);
}

static void sc_free(void)
{
    FFFrameQueue fq, fq2;
    AVFrame *f;

    printf("== free ==\n");
    memset(&fq, 0, sizeof(fq));
    ff_framequeue_init(&fq, &g_global);
    for (int i = 0; i < 3; i++) {
        f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10 * (i + 1), 1000 + i, 48000, 20);
        ff_framequeue_add(&fq, f);
    }
    dump_q("fr_before", &fq);
    ff_framequeue_free(&fq);
    dump_q("fr_after", &fq);
    ff_framequeue_free(&fq); /* double free is a no-op */
    dump_q("fr_twice", &fq);

    /* re-init after free works when tail == 0 (upstream keeps the counters) */
    ff_framequeue_init(&fq, &g_global);
    dump_q("fr_reinit", &fq);
    f = make_frame(AV_SAMPLE_FMT_S16P, 2, 7, 7000, 48000, 14);
    ff_framequeue_add(&fq, f);
    dump_q("fr_q", &fq);
    {
        AVFrame *t = ff_framequeue_take(&fq);
        dump_f("fr_t", t);
        free_frame(&t);
    }
    ff_framequeue_free(&fq);

    /* free on a zeroed (never init'd) queue */
    memset(&fq2, 0, sizeof(fq2));
    ff_framequeue_free(&fq2);
    dump_q("fr_zero", &fq2);
}

static void sc_video(void)
{
    FFFrameQueue fq;
    AVFrame *f;
    AVFrame *t;

    printf("== video ==\n");
    memset(&fq, 0, sizeof(fq));
    ff_framequeue_init(&fq, &g_global);
    for (int i = 0; i < 3; i++) {
        f = make_frame(0 /* YUV420P as a sample fmt: packed */, 0, 0, 5000 + i, 0, 64);
        ff_framequeue_add(&fq, f);
        dump_q("vq", &fq);
    }
    printf("vqs=%" PRIu64 "\n", ff_framequeue_queued_samples(&fq));
    for (int i = 0; i < 3; i++) {
        t = ff_framequeue_take(&fq);
        dump_f("vt", t);
        free_frame(&t);
        dump_q("vq", &fq);
    }
    ff_framequeue_free(&fq);
}

static void sc_neg(void)
{
    FFFrameQueue fq;
    AVFrame *f;
    AVFrame *t;

    printf("== neg ==\n");
    memset(&fq, 0, sizeof(fq));
    ff_framequeue_init(&fq, &g_global);
    f = make_frame(AV_SAMPLE_FMT_S16P, 2, -5, 1000, 48000, 64);
    ff_framequeue_add(&fq, f);
    dump_q("ng", &fq);
    printf("ng qs=%" PRIu64 "\n", ff_framequeue_queued_samples(&fq));
    t = ff_framequeue_take(&fq);
    dump_f("ngt", t);
    dump_q("ng", &fq);
    free_frame(&t);
    ff_framequeue_free(&fq);
}

static void sc_wrap(void)
{
    FFFrameQueue fq;
    AVFrame *f;
    AVFrame *t;

    printf("== wrap ==\n");
    memset(&fq, 0, sizeof(fq));
    ff_framequeue_init(&fq, &g_global);
    /* packed DBL, channels = INT32_MAX, nb_samples = INT32_MAX - 1:
     * bytes = (INT32_MAX - 2) * 8 * INT32_MAX wraps size_t; linesize[0] and
     * the plane offset wrap too.  Only plane 0 exists (packed). */
    f = make_frame(AV_SAMPLE_FMT_DBL, INT32_MAX, INT32_MAX - 1, 0, 48000, 8);
    ff_framequeue_add(&fq, f);
    dump_q("wp", &fq);
    dump_f("wpf", ff_framequeue_peek(&fq, 0));
    ff_framequeue_skip_samples(&fq, (size_t)INT32_MAX - 2, av_make_q(1, 48000));
    dump_f("wpf", ff_framequeue_peek(&fq, 0));
    dump_q("wp", &fq);
    printf("wp qs=%" PRIu64 "\n", ff_framequeue_queued_samples(&fq));
    t = ff_framequeue_take(&fq);
    dump_f("wpt", t);
    dump_q("wp", &fq);
    free_frame(&t);
    ff_framequeue_free(&fq);
}

static void sc_reinit(void)
{
    FFFrameQueue fq;
    FFFrameQueueGlobal g4;
    AVFrame *f;

    printf("== reinit ==\n");
    memset(&g4, 0, sizeof(g4));
    ff_framequeue_global_init(&g4);
    memset(&fq, 0, sizeof(fq));
    ff_framequeue_init(&fq, &g4);
    f = make_frame(AV_SAMPLE_FMT_S16P, 2, 10, 1000, 48000, 20);
    ff_framequeue_add(&fq, f);
    f = make_frame(AV_SAMPLE_FMT_S16P, 2, 20, 2000, 48000, 40);
    ff_framequeue_add(&fq, f);
    {
        AVFrame *t = ff_framequeue_take(&fq);
        free_frame(&t);
    }
    dump_q("ri_before", &fq);
    /* ff_framequeue_init only resets queue/allocated/global: tail, queued and
     * the total_* counters survive.  Using the queue after this is UB
     * upstream (stale tail), so only the struct state is dumped. */
    ff_framequeue_init(&fq, &g4);
    dump_q("ri_after", &fq);
    dump_gq("ri_g", &g4);
}

int main(void)
{
    memset(&g_global, 0, sizeof(g_global));
    ff_framequeue_global_init(&g_global);

    sc_global_init();
    sc_basic();
    sc_ring();
    sc_cap();
    sc_skip_matrix();
    sc_skip_life();
    sc_free();
    sc_video();
    sc_neg();
    sc_wrap();
    sc_reinit();

    dump_gq("endg", &g_global);
    printf("end\n");
    return 0;
}
