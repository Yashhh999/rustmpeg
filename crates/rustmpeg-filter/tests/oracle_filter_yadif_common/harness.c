/*
 * Oracle harness for libavfilter/yadif_common.c (FFmpeg release/9.1).
 *
 * Compiles the VERBATIM upstream yadif_common.c against the real
 * libavutil.a of the release/9.1 build tree.  The libavfilter-internal
 * framework functions that yadif_common.c calls (ff_get_video_buffer,
 * ff_default_get_video_buffer, ff_filter_frame, ff_request_frame,
 * ff_ccfifo_*) are provided here as deterministic stubs; everything else
 * (AVFrame, av_image_copy2, av_reduce, av_mul_q, av_log, av_frame_*) is
 * the real libavutil.
 *
 * The harness drives ff_yadif_config_output_common / ff_yadif_filter_frame
 * / ff_yadif_request_frame / ff_yadif_uninit and the ff_yadif_options
 * table over deterministic scenarios and dumps every observable: return
 * codes, emitted frames (pts/duration/flags/repeat_pict/format/dimensions/
 * linesizes/FNV-1a of the active pixels), the YADIFContext state after
 * every step, link state, and every av_log message.
 */
#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libavutil/avassert.h"
#include "libavutil/common.h"
#include "libavutil/error.h"
#include "libavutil/frame.h"
#include "libavutil/imgutils.h"
#include "libavutil/log.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/rational.h"
#include "libavfilter/avfilter.h"
#include "libavfilter/ccfifo.h"
#include "libavfilter/filters.h"
#include "libavfilter/video.h"
#include "libavfilter/yadif.h"

/* ------------------------------------------------------------------ */
/* global harness state                                               */
/* ------------------------------------------------------------------ */

typedef struct FrameSpec {
    int64_t pts;
    int flags;
    int repeat_pict;
    int align;   /* av_frame_get_buffer() alignment */
    int seed;    /* deterministic pixel pattern seed */
} FrameSpec;

typedef struct TestCtx {
    AVFilterContext ctx;
    FilterLink in;
    FilterLink out;
    YADIFContext yadif;
    AVFilterPad in_pad;
    AVFilterPad out_pad;
    AVFilterLink *inputs[1];
    AVFilterLink *outputs[1];
} TestCtx;

static int g_filter_ret;          /* value returned by stub_filter */
static FrameSpec g_queue[64];     /* input queue for ff_request_frame */
static int g_queue_len, g_queue_pos;

/* ------------------------------------------------------------------ */
/* log capture                                                        */
/* ------------------------------------------------------------------ */

static void log_callback(void *avcl, int level, const char *fmt, va_list vl)
{
    (void)avcl;
    printf("LOG[%d] ", level);
    vprintf(fmt, vl);
}

/* ------------------------------------------------------------------ */
/* deterministic pixel helpers                                        */
/* ------------------------------------------------------------------ */

static uint64_t fnv1a_update(uint64_t h, const uint8_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void plane_dims(const AVPixFmtDescriptor *desc, int w, int h, int p,
                       int *pw, int *ph)
{
    *pw = w;
    *ph = h;
    if (p == 1 || p == 2) {
        *pw = AV_CEIL_RSHIFT(w, desc->log2_chroma_w);
        *ph = AV_CEIL_RSHIFT(h, desc->log2_chroma_h);
    }
}

static void fill_plane(AVFrame *f, const AVPixFmtDescriptor *desc, int p,
                       int seed)
{
    int pw, ph;
    plane_dims(desc, f->width, f->height, p, &pw, &ph);
    for (int y = 0; y < ph; y++) {
        uint8_t *row = f->data[p] + y * f->linesize[p];
        for (int x = 0; x < pw; x++)
            row[x] = (uint8_t)(seed + x * 5 + y * 11 + p * 17);
    }
}

static AVFrame *make_frame(int fmt, int w, int h, int64_t pts, int flags,
                           int repeat_pict, int align, int seed)
{
    AVFrame *f = av_frame_alloc();
    const AVPixFmtDescriptor *desc;
    if (!f) {
        fprintf(stderr, "av_frame_alloc failed\n");
        exit(1);
    }
    f->format = fmt;
    f->width = w;
    f->height = h;
    f->pts = pts;
    f->flags = flags;
    f->repeat_pict = repeat_pict;
    if (av_frame_get_buffer(f, align) < 0) {
        fprintf(stderr, "av_frame_get_buffer failed\n");
        exit(1);
    }
    desc = av_pix_fmt_desc_get(fmt);
    av_assert0(desc);
    for (int p = 0; p < desc->nb_components; p++)
        fill_plane(f, desc, p, seed);
    return f;
}

/* ------------------------------------------------------------------ */
/* framework stubs                                                    */
/* ------------------------------------------------------------------ */

static void dump_frame(const AVFrame *f);

static int stub_filter(AVFilterContext *ctx, AVFrame *dstpic, int parity,
                       int tff)
{
    const AVPixFmtDescriptor *desc;
    (void)ctx;
    printf("FILTER parity=%d tff=%d\n", parity, tff);
    desc = av_pix_fmt_desc_get(dstpic->format);
    av_assert0(desc);
    for (int p = 0; p < desc->nb_components; p++) {
        int pw, ph;
        plane_dims(desc, dstpic->width, dstpic->height, p, &pw, &ph);
        for (int y = 0; y < ph; y++) {
            uint8_t *row = dstpic->data[p] + y * dstpic->linesize[p];
            for (int x = 0; x < pw; x++)
                row[x] = (uint8_t)(x * 3 + y * 7 + p * 13 + parity * 29 +
                                   tff * 41);
        }
    }
    return g_filter_ret;
}

AVFrame *ff_get_video_buffer(AVFilterLink *link, int w, int h)
{
    AVFrame *f = av_frame_alloc();
    if (!f)
        return NULL;
    f->format = link->format;
    f->width = w;
    f->height = h;
    /* align 64 matches the crate's FRAME_ALIGN (av_frame_get_buffer(...,0)) */
    if (av_frame_get_buffer(f, 64) < 0) {
        av_frame_free(&f);
        return NULL;
    }
    return f;
}

AVFrame *ff_default_get_video_buffer(AVFilterLink *link, int w, int h)
{
    return ff_get_video_buffer(link, w, h);
}

int ff_filter_frame(AVFilterLink *link, AVFrame *frame)
{
    (void)link;
    printf("OUT ");
    dump_frame(frame);
    av_frame_free(&frame);
    return 0;
}

int ff_request_frame(AVFilterLink *link)
{
    AVFrame *f;
    if (g_queue_pos >= g_queue_len)
        return AVERROR_EOF;
    f = make_frame(link->format, link->w, link->h, g_queue[g_queue_pos].pts,
                   g_queue[g_queue_pos].flags, g_queue[g_queue_pos].repeat_pict,
                   g_queue[g_queue_pos].align, g_queue[g_queue_pos].seed);
    g_queue_pos++;
    return ff_yadif_filter_frame(link, f);
}

int ff_ccfifo_init(CCFifo *ccf, AVRational framerate, void *log_ctx)
{
    memset(ccf, 0, sizeof(*ccf));
    ccf->framerate = framerate;
    ccf->log_ctx = log_ctx;
    return 0;
}

void ff_ccfifo_uninit(CCFifo *ccf)
{
    memset(ccf, 0, sizeof(*ccf));
}

int ff_ccfifo_extract(CCFifo *ccf, AVFrame *frame)
{
    (void)ccf;
    (void)frame;
    return 0;
}

int ff_ccfifo_inject(CCFifo *ccf, AVFrame *frame)
{
    (void)ccf;
    (void)frame;
    return 0;
}

/* ------------------------------------------------------------------ */
/* transcript dumps                                                   */
/* ------------------------------------------------------------------ */

static void dump_frame(const AVFrame *f)
{
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(f->format);
    printf("pts=%" PRId64 " dur=%" PRId64 " flags=%d rp=%d fmt=%d w=%d h=%d "
           "ls=[%d,%d,%d,%d]",
           f->pts, f->duration, f->flags, f->repeat_pict, f->format, f->width,
           f->height, f->linesize[0], f->linesize[1], f->linesize[2],
           f->linesize[3]);
    if (desc) {
        for (int p = 0; p < desc->nb_components; p++) {
            int pw, ph;
            uint64_t h = 1469598103934665603ULL;
            plane_dims(desc, f->width, f->height, p, &pw, &ph);
            for (int y = 0; y < ph; y++)
                h = fnv1a_update(h, f->data[p] + y * f->linesize[p], pw);
            printf(" p%d=%016" PRIx64, p, h);
        }
    }
    printf("\n");
}

static void dump_opt_frame(const char *tag, const AVFrame *f)
{
    if (!f) {
        printf("%s=null\n", tag);
        return;
    }
    printf("%s ", tag);
    dump_frame(f);
}

static void dump_state(const char *tag, const TestCtx *tc)
{
    const YADIFContext *y = &tc->yadif;
    printf("%s state mode=%d parity=%d deint=%d pending=%d eof=%d field=%d "
           "mult=%d cc_tb=%d/%d\n",
           tag, y->mode, y->parity, y->deint, y->frame_pending, y->eof,
           y->current_field, y->pts_multiplier, y->cc_fifo.framerate.num,
           y->cc_fifo.framerate.den);
    dump_opt_frame("  prev", y->prev);
    dump_opt_frame("  cur", y->cur);
    dump_opt_frame("  next", y->next);
    /* yadif->out is intentionally not dumped: upstream leaves it dangling
       after ff_filter_frame() takes ownership (it is only NULL after the
       filter-error path's av_frame_free). */
}

static void dump_links(const char *tag, const TestCtx *tc)
{
    printf("%s in_tb=%d/%d out_tb=%d/%d in_w=%d out_w=%d in_h=%d out_h=%d "
           "in_fr=%d/%d out_fr=%d/%d\n",
           tag, tc->in.pub.time_base.num, tc->in.pub.time_base.den,
           tc->out.pub.time_base.num, tc->out.pub.time_base.den,
           tc->in.pub.w, tc->out.pub.w, tc->in.pub.h, tc->out.pub.h,
           tc->in.frame_rate.num, tc->in.frame_rate.den,
           tc->out.frame_rate.num, tc->out.frame_rate.den);
}

/* ------------------------------------------------------------------ */
/* scenario runner                                                    */
/* ------------------------------------------------------------------ */

static void setup(TestCtx *tc, int fmt, int w, int h, AVRational tb,
                  AVRational fr, int mode, int parity, int deint,
                  int is_disabled, int pts_multiplier)
{
    memset(tc, 0, sizeof(*tc));
    tc->ctx.priv = &tc->yadif;
    tc->ctx.nb_inputs = 1;
    tc->ctx.nb_outputs = 1;
    tc->ctx.inputs = tc->inputs;
    tc->ctx.outputs = tc->outputs;
    tc->ctx.input_pads = &tc->in_pad;
    tc->ctx.output_pads = &tc->out_pad;
    tc->ctx.is_disabled = is_disabled;
    tc->in_pad.name = "default";
    tc->in_pad.type = AVMEDIA_TYPE_VIDEO;
    tc->out_pad.name = "default";
    tc->out_pad.type = AVMEDIA_TYPE_VIDEO;
    tc->inputs[0] = &tc->in.pub;
    tc->outputs[0] = &tc->out.pub;

    /* The input link's src is the upstream source filter; wire it to the
       same context so ff_yadif_request_frame()'s ff_request_frame(
       ctx->inputs[0]) reaches this harness's stub. */
    tc->in.pub.src = &tc->ctx;
    tc->in.pub.dst = &tc->ctx;
    tc->in.pub.dstpad = &tc->in_pad;
    tc->in.pub.type = AVMEDIA_TYPE_VIDEO;
    tc->in.pub.format = fmt;
    tc->in.pub.w = w;
    tc->in.pub.h = h;
    tc->in.pub.time_base = tb;
    tc->in.frame_rate = fr;

    tc->out.pub.src = &tc->ctx;
    tc->out.pub.srcpad = &tc->out_pad;
    tc->out.pub.type = AVMEDIA_TYPE_VIDEO;
    tc->out.pub.format = fmt;
    tc->out.pub.w = w;
    tc->out.pub.h = h;
    tc->out.pub.time_base = tb;
    tc->out.frame_rate = fr;

    tc->yadif.mode = mode;
    tc->yadif.parity = parity;
    tc->yadif.deint = deint;
    tc->yadif.pts_multiplier = pts_multiplier;
    tc->yadif.current_field = YADIF_FIELD_NORMAL;
    tc->yadif.csp = av_pix_fmt_desc_get(fmt);
    tc->yadif.filter = stub_filter;
}

typedef struct Scenario {
    const char *name;
    int fmt, w, h;
    AVRational tb, fr;
    int mode, parity, deint, is_disabled, pts_multiplier;
    int filter_ret;
    FrameSpec frames[16];
    int nframes;
    int drain;      /* call ff_yadif_request_frame until EOF */
} Scenario;

static void run_scenario(const Scenario *sc)
{
    TestCtx tc;
    int ret;
    printf("=== %s ===\n", sc->name);
    g_filter_ret = sc->filter_ret;
    g_queue_len = 0;
    g_queue_pos = 0;
    setup(&tc, sc->fmt, sc->w, sc->h, sc->tb, sc->fr, sc->mode, sc->parity,
          sc->deint, sc->is_disabled, sc->pts_multiplier);
    dump_state("init", &tc);

    ret = ff_yadif_config_output_common(&tc.out.pub);
    printf("config ret=%d\n", ret);
    dump_links("config", &tc);
    dump_state("config", &tc);

    for (int i = 0; i < sc->nframes; i++) {
        const FrameSpec *s = &sc->frames[i];
        AVFrame *f = make_frame(sc->fmt, sc->w, sc->h, s->pts, s->flags,
                                s->repeat_pict, s->align, s->seed);
        ret = ff_yadif_filter_frame(&tc.in.pub, f);
        printf("feed[%d] ret=%d\n", i, ret);
        dump_state("feed", &tc);
    }
    if (sc->drain) {
        for (int i = 0; i < 8; i++) {
            ret = ff_yadif_request_frame(&tc.in.pub);
            printf("req[%d] ret=%d\n", i, ret);
            dump_state("req", &tc);
            if (ret == AVERROR_EOF)
                break;
        }
    }

    ff_yadif_uninit(&tc.ctx);
    dump_state("uninit", &tc);
}

/* ------------------------------------------------------------------ */
/* scenarios                                                          */
/* ------------------------------------------------------------------ */

#define FS(pts_, flags_, rp_, align_, seed_) \
    { (pts_), (flags_), (rp_), (align_), (seed_) }

/* Map an AVOption.offset back to a stable field index so the transcript
   does not depend on the C struct layout (the Rust port's offsets differ). */
static int field_index(int offset)
{
    if (offset == (int)offsetof(YADIFContext, mode))
        return 0;
    if (offset == (int)offsetof(YADIFContext, parity))
        return 1;
    if (offset == (int)offsetof(YADIFContext, deint))
        return 2;
    return -1;
}

/* %g for the integral min/max values of this table (the only values the
   yadif options use); non-integral values would use C's %g. */
static void print_option_g(double v)
{
    if (v == (double)(int64_t)v)
        printf("%" PRId64, (int64_t)v);
    else
        printf("%g", v);
}

static void dump_options(void)
{
    const AVOption *o = ff_yadif_options;
    printf("=== options ===\n");
    for (int i = 0; o[i].name; i++) {
        printf("opt[%d] name=%s help=%s field=%d type=%d def=%" PRId64
               " min=", i, o[i].name, o[i].help, field_index(o[i].offset),
               o[i].type, o[i].default_val.i64);
        print_option_g(o[i].min);
        printf(" max=");
        print_option_g(o[i].max);
        printf(" flags=%d unit=%s\n", o[i].flags,
               o[i].unit ? o[i].unit : "(null)");
    }
}

static void run_config_matrix(void)
{
    static const AVRational tbs[] = {
        { 1, 25 }, { 1, 30 }, { 1001, 30000 }, { 1, 60 }, { 1, 2000000000 },
        { 0, 0 }, { -1, 30 },
    };
    printf("=== config_matrix ===\n");
    for (size_t t = 0; t < sizeof(tbs) / sizeof(tbs[0]); t++) {
        for (int mode = 0; mode < 4; mode++) {
            TestCtx tc;
            int ret;
            setup(&tc, AV_PIX_FMT_YUV420P, 8, 4, tbs[t], (AVRational){ 25, 1 },
                  mode, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1);
            ret = ff_yadif_config_output_common(&tc.out.pub);
            printf("cfg tb=%d/%d mode=%d ret=%d\n", tbs[t].num, tbs[t].den,
                   mode, ret);
            dump_links("cfg", &tc);
            dump_state("cfg", &tc);
            ff_yadif_uninit(&tc.ctx);
        }
    }
    /* invalid dimensions */
    for (int wh = 0; wh < 2; wh++) {
        TestCtx tc;
        int ret;
        setup(&tc, AV_PIX_FMT_YUV420P, wh ? 8 : 2, wh ? 2 : 4,
              (AVRational){ 1, 25 }, (AVRational){ 25, 1 }, 0,
              YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1);
        ret = ff_yadif_config_output_common(&tc.out.pub);
        printf("cfg_bad wh=%d ret=%d\n", wh, ret);
        dump_links("cfg_bad", &tc);
        ff_yadif_uninit(&tc.ctx);
    }
}

int main(void)
{
    static const Scenario scenarios[] = {
        /* mode 0: one output frame per input pair */
        { "mode0_basic", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
        /* mode 1: one output frame per field */
        { "mode1_fields", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          1, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
        /* mode 2/3: nospatial variants (same glue) */
        { "mode2_nospatial", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          2, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
        { "mode3_nospatial", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          3, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
        /* parity tff / bff with interlaced flags */
        { "parity_tff", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_TFF, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, AV_FRAME_FLAG_INTERLACED, 0, 32, 1),
            FS(1, AV_FRAME_FLAG_INTERLACED, 0, 32, 2),
            FS(2, AV_FRAME_FLAG_INTERLACED, 0, 32, 3) }, 3, 1 },
        { "parity_bff", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_BFF, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, AV_FRAME_FLAG_INTERLACED, 0, 32, 1),
            FS(1, AV_FRAME_FLAG_INTERLACED, 0, 32, 2),
            FS(2, AV_FRAME_FLAG_INTERLACED, 0, 32, 3) }, 3, 1 },
        /* parity auto: interlaced + top field first */
        { "parity_auto_tff", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST, 0, 32, 1),
            FS(1, AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST, 0, 32, 2),
            FS(2, AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST, 0, 32, 3) }, 3, 1 },
        /* parity auto: interlaced, no top field first */
        { "parity_auto_notop", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, AV_FRAME_FLAG_INTERLACED, 0, 32, 1),
            FS(1, AV_FRAME_FLAG_INTERLACED, 0, 32, 2),
            FS(2, AV_FRAME_FLAG_INTERLACED, 0, 32, 3) }, 3, 1 },
        /* deint=interlaced: non-interlaced frames pass through */
        { "deint_passthrough", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_INTERLACED, 0, 1, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
        /* deint=interlaced: prev non-interlaced with repeat_pict */
        { "deint_repeat_pict", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_INTERLACED, 0, 1, 0,
          { FS(0, AV_FRAME_FLAG_INTERLACED, 0, 32, 1),
            FS(1, 0, 1, 32, 2),
            FS(2, AV_FRAME_FLAG_INTERLACED, 0, 32, 3) }, 3, 1 },
        /* is_disabled passes everything through */
        { "disabled", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 1, 1, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
        /* pts_multiplier = 2 (exact output timebase) */
        { "mult2_mode0", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 2, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
        /* pts_multiplier = 1 with mode 1 (duration >>= 1) */
        { "mult1_mode1", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          1, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
        /* AV_NOPTS_VALUE timestamps */
        { "nopts", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(AV_NOPTS_VALUE, 0, 0, 32, 1), FS(AV_NOPTS_VALUE, 0, 0, 32, 2),
            FS(AV_NOPTS_VALUE, 0, 0, 32, 3) }, 3, 1 },
        /* differing input strides trigger fixstride */
        { "stride", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 64, 2), FS(2, 0, 0, 64, 3) }, 3, 1 },
        /* single frame: no output */
        { "single_frame", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, 0, 0, 32, 1) }, 1, 0 },
        /* gray + yuv444p plane layouts */
        { "gray", AV_PIX_FMT_GRAY8, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
        { "yuv444p", AV_PIX_FMT_YUV444P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, 0,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
        /* filter error path */
        { "filter_error", AV_PIX_FMT_YUV420P, 8, 4, { 1, 25 }, { 25, 1 },
          0, YADIF_PARITY_AUTO, YADIF_DEINT_ALL, 0, 1, -5,
          { FS(0, 0, 0, 32, 1), FS(1, 0, 0, 32, 2), FS(2, 0, 0, 32, 3) }, 3, 1 },
    };

    av_log_set_callback(log_callback);
    av_log_set_level(AV_LOG_DEBUG);

    dump_options();
    run_config_matrix();
    for (size_t i = 0; i < sizeof(scenarios) / sizeof(scenarios[0]); i++)
        run_scenario(&scenarios[i]);
    return 0;
}
