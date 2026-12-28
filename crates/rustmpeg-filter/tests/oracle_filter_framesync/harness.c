/*
 * Oracle harness for libavfilter/framesync.c (FFmpeg release/9.1).
 *
 * Compiles the verbatim framesync.c into this translation unit and drives
 * the public FFFrameSync API over hand-built filter contexts/links (the
 * same link machinery a real graph uses: ff_filter_frame pushes into the
 * input FIFOs, ff_avfilter_link_set_in_status injects EOF, ff_framesync_
 * activate consumes).  Every observable field is dumped as a deterministic
 * transcript that the Rust port replays byte-for-byte.
 *
 * Build (from the configured FFmpeg 9.1 build tree):
 *   gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
 *       -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
 *       -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
 *       -DHAVE_AV_CONFIG_H -std=c17 \
 *       harness.c $FF9/libavfilter/libavfilter.a \
 *       $FF9/libavformat/libavformat.a $FF9/libavcodec/libavcodec.a \
 *       $FF9/libswscale/libswscale.a $FF9/libswresample/libswresample.a \
 *       $FF9/libavutil/libavutil.a \
 *       -lm -lbz2 -lcurl -llzma -lz -latomic -pthread -o harness
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

#include "libavutil/avutil.h"
#include "libavutil/frame.h"
#include "libavutil/log.h"
#include "libavutil/opt.h"
#include "libavutil/pixfmt.h"
#include "libavutil/rational.h"
#include "libavfilter/avfilter.h"
#include "libavfilter/avfilter_internal.h"
#include "libavfilter/filters.h"
#include "libavfilter/framesync.h"
#include "libavfilter/framequeue.h"

/* verbatim upstream source: defines the static functions + FFFrameSync */
#include "libavfilter/framesync.c"

#define MAX_IN 4
#define MAX_FRAMES 64

typedef struct Scenario {
    const char *name;
    int nb_in;
    int dualinput;
    int eof_action, shortest, repeatlast, ts_sync_mode;
    int fs_tb_num, fs_tb_den;
    int in_tb[MAX_IN][2];
    int in_sync[MAX_IN], in_before[MAX_IN], in_after[MAX_IN];
    int is_disabled;
    int nframes[MAX_IN];
    int64_t pts[MAX_IN][MAX_FRAMES];
    int64_t eof_pts[MAX_IN];
    int n_activate;
    int want_output;
    int output_main;
    int get_writable;
    int out_tb_num, out_tb_den;
    int set_output_status;
    int status;
    int64_t status_pts;
    int keep_ref;
    int no_eof;
} Scenario;

typedef struct TestCtx {
    FFFrameSync fs;
} TestCtx;

static Scenario g_sc;
static AVFrame *g_kept[MAX_IN];

/* ------------------------------------------------------------------ */
/* helpers                                                            */
/* ------------------------------------------------------------------ */

static AVFrame *make_frame(int64_t pts, AVRational tb, int with_buf)
{
    AVFrame *f = av_frame_alloc();
    f->pts = pts;
    f->format = AV_PIX_FMT_YUV420P;
    f->width = 16;
    f->height = 16;
    f->time_base = tb;
    if (with_buf) {
        av_frame_get_buffer(f, 0);
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++)
                f->data[0][y * f->linesize[0] + x] =
                    (uint8_t)(pts + x + y);
    }
    return f;
}

static uint32_t frame_csum(AVFrame *f)
{
    uint32_t c = 0;
    if (!f->data[0])
        return 0;
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++)
            c = c * 31u + f->data[0][y * f->linesize[0] + x];
    return c;
}

static void dump_in(FFFrameSyncIn *in, unsigned i, const char *prefix)
{
    printf("%sin%u state=%u sync=%u ts_mode=%d before=%d after=%d pts=%" PRId64
           " pts_next=%" PRId64 " have_next=%u frame=%s\n",
           prefix, i, in->state, in->sync, in->ts_mode, in->before, in->after,
           in->pts, in->pts_next, in->have_next, in->frame ? "yes" : "no");
}

static void dump_fs(FFFrameSync *fs)
{
    printf("  final fs pts=%" PRId64 " eof=%d ready=%d sync_level=%u time_base=%d/%d\n",
           fs->pts, fs->eof, fs->frame_ready, fs->sync_level,
           fs->time_base.num, fs->time_base.den);
    for (unsigned i = 0; i < fs->nb_in; i++)
        dump_in(&fs->in[i], i, "  final ");
}

static void drain(AVFilterContext *sink, const char *tag)
{
    AVFilterLink *in = sink->inputs[0];
    AVFrame *f = NULL;
    int n = 0;
    printf("  %s out frames:", tag);
    while (ff_inlink_consume_frame(in, &f) > 0) {
        printf(" (%" PRId64 ",%d,%08" PRIx32 ")", f->pts, f->format, frame_csum(f));
        n++;
        av_frame_free(&f);
    }
    printf(" n=%d\n", n);
    printf("  %s out status=%d status_pts=%" PRId64 "\n", tag,
           ff_outlink_get_status(in), ff_link_internal(in)->status_in_pts);
}

/* ------------------------------------------------------------------ */
/* test filter                                                        */
/* ------------------------------------------------------------------ */

static int test_on_event(FFFrameSync *fs)
{
    TestCtx *s = fs->opaque;
    AVFilterContext *ctx = fs->parent;
    /* The graph scheduler (which derives is_disabled from the timeline
       enable expression on every consumed frame) is not run here; inject
       the scenario value at event time to exercise the disabled path. */
    ctx->is_disabled = g_sc.is_disabled;
    printf("  event pts=%" PRId64 " eof=%d ready=%d sync_level=%u\n",
           fs->pts, fs->eof, fs->frame_ready, fs->sync_level);
    for (unsigned i = 0; i < fs->nb_in; i++)
        dump_in(&fs->in[i], i, "    ");
    if (g_sc.dualinput) {
        AVFrame *f0 = NULL, *f1 = NULL;
        int ret;
        if (g_sc.get_writable)
            ret = ff_framesync_dualinput_get_writable(fs, &f0, &f1);
        else
            ret = ff_framesync_dualinput_get(fs, &f0, &f1);
        printf("  dualinput_get%s ret=%d f0=%s f1=%s\n",
               g_sc.get_writable ? "_writable" : "", ret,
               f0 ? "yes" : "no", f1 ? "yes" : "no");
        if (f0)
            printf("    f0 pts=%" PRId64 " format=%d csum=%08" PRIx32 "\n",
                   f0->pts, f0->format, frame_csum(f0));
        if (f1)
            printf("    f1 pts=%" PRId64 " format=%d csum=%08" PRIx32 "\n",
                   f1->pts, f1->format, frame_csum(f1));
        if (g_sc.output_main && f0) {
            ret = ff_filter_frame(ctx->outputs[0], f0);
            printf("    output_main ret=%d\n", ret);
        } else {
            av_frame_free(&f0);
        }
    } else {
        for (unsigned i = 0; i < fs->nb_in; i++) {
            AVFrame *f = NULL;
            int ret = ff_framesync_get_frame(fs, i, &f, 1);
            printf("  get_frame in%u ret=%d frame=%s\n", i, ret, f ? "yes" : "no");
            if (f) {
                printf("    pts=%" PRId64 " format=%d csum=%08" PRIx32 "\n",
                       f->pts, f->format, frame_csum(f));
                av_frame_free(&f);
            }
        }
    }
    return 0;
}

static int test_config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    TestCtx *s = ctx->priv;
    FFFrameSync *fs = &s->fs;
    int ret, i;
    if (g_sc.dualinput) {
        ret = ff_framesync_init_dualinput(fs, ctx);
    } else {
        ret = ff_framesync_init(fs, ctx, g_sc.nb_in);
        for (i = 0; i < g_sc.nb_in; i++) {
            fs->in[i].time_base = (AVRational){ g_sc.in_tb[i][0], g_sc.in_tb[i][1] };
            fs->in[i].sync      = g_sc.in_sync[i];
            fs->in[i].before    = g_sc.in_before[i];
            fs->in[i].after     = g_sc.in_after[i];
        }
    }
    if (ret < 0)
        return ret;
    fs->time_base     = (AVRational){ g_sc.fs_tb_num, g_sc.fs_tb_den };
    fs->opt_eof_action  = g_sc.eof_action;
    fs->opt_shortest    = g_sc.shortest;
    fs->opt_repeatlast  = g_sc.repeatlast;
    fs->opt_ts_sync_mode = g_sc.ts_sync_mode;
    fs->on_event = test_on_event;
    fs->opaque   = s;
    return ff_framesync_configure(fs);
}

static int test_init(AVFilterContext *ctx)
{
    (void)ctx;
    return 0;
}

static int test_activate(AVFilterContext *ctx)
{
    TestCtx *s = ctx->priv;
    return ff_framesync_activate(&s->fs);
}

static const AVFilterPad src_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO },
};
static const AVFilterPad sink_inputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO },
};
static const AVFilterPad test2_inputs[] = {
    { .name = "input0", .type = AVMEDIA_TYPE_VIDEO },
    { .name = "input1", .type = AVMEDIA_TYPE_VIDEO },
};
static const AVFilterPad test3_inputs[] = {
    { .name = "input0", .type = AVMEDIA_TYPE_VIDEO },
    { .name = "input1", .type = AVMEDIA_TYPE_VIDEO },
    { .name = "input2", .type = AVMEDIA_TYPE_VIDEO },
};
static const AVFilterPad test_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .config_props = test_config_output },
};

static const FFFilter test_filter2 = {
    .p.name = "testfs2",
    .p.inputs = test2_inputs, .nb_inputs = 2,
    .p.outputs = test_outputs, .nb_outputs = 1,
    .priv_size = sizeof(TestCtx),
    .init = test_init,
    .activate = test_activate,
};
static const FFFilter test_filter3 = {
    .p.name = "testfs3",
    .p.inputs = test3_inputs, .nb_inputs = 3,
    .p.outputs = test_outputs, .nb_outputs = 1,
    .priv_size = sizeof(TestCtx),
    .init = test_init,
    .activate = test_activate,
};
static const FFFilter src_filter = {
    .p.name = "testsrc",
    .p.inputs = NULL, .nb_inputs = 0,
    .p.outputs = src_outputs, .nb_outputs = 1,
};
static const FFFilter sink_filter = {
    .p.name = "testsink",
    .p.inputs = sink_inputs, .nb_inputs = 1,
    .p.outputs = NULL, .nb_outputs = 0,
};

/* ------------------------------------------------------------------ */
/* driver                                                             */
/* ------------------------------------------------------------------ */

static void run_scenario(const Scenario *sc)
{
    int ret, i, j, k;
    g_sc = *sc;
    printf("== %s\n", sc->name);
    AVFilterGraph *graph = avfilter_graph_alloc();
    graph->nb_threads = 1;
    graph->thread_type = 0;
    const FFFilter *ff = sc->nb_in == 3 ? &test_filter3 : &test_filter2;
    AVFilterContext *fs = NULL;
    ret = avfilter_graph_create_filter(&fs, &ff->p, "fs", NULL, NULL, graph);
    if (ret < 0) {
        printf("  create ret=%d\n", ret);
        avfilter_graph_free(&graph);
        return;
    }
    fs->is_disabled = sc->is_disabled;
    AVFilterContext *src[MAX_IN] = { 0 };
    for (i = 0; i < sc->nb_in; i++) {
        ret = avfilter_graph_create_filter(&src[i], &src_filter.p, "src", NULL, NULL, graph);
        if (ret < 0) {
            printf("  src create ret=%d\n", ret);
            avfilter_graph_free(&graph);
            return;
        }
    }
    AVFilterContext *sink = NULL;
    ret = avfilter_graph_create_filter(&sink, &sink_filter.p, "sink", NULL, NULL, graph);
    if (ret < 0) {
        printf("  sink create ret=%d\n", ret);
        avfilter_graph_free(&graph);
        return;
    }
    for (i = 0; i < sc->nb_in; i++) {
        ret = avfilter_link(src[i], 0, fs, i);
        if (ret < 0) {
            printf("  link in%d ret=%d\n", i, ret);
            avfilter_graph_free(&graph);
            return;
        }
    }
    ret = avfilter_link(fs, 0, sink, 0);
    if (ret < 0) {
        printf("  link out ret=%d\n", ret);
        avfilter_graph_free(&graph);
        return;
    }
    for (i = 0; i < sc->nb_in; i++) {
        AVFilterLink *l = src[i]->outputs[0];
        FilterLinkInternal *li = ff_link_internal(l);
        l->time_base = (AVRational){ sc->in_tb[i][0], sc->in_tb[i][1] };
        l->format = AV_PIX_FMT_YUV420P;
        l->w = 16;
        l->h = 16;
        li->cfg_format = AV_PIX_FMT_YUV420P;
        li->cfg_w = 16;
        li->cfg_h = 16;
        /* avfilter_graph_config() would set this; the age heap is not
           initialised because the graph scheduler is not run. */
        li->age_index = -1;
    }
    AVFilterLink *out = fs->outputs[0];
    FilterLinkInternal *oli = ff_link_internal(out);
    out->time_base = (AVRational){ sc->out_tb_num, sc->out_tb_den };
    out->format = AV_PIX_FMT_YUV420P;
    out->w = 16;
    out->h = 16;
    oli->cfg_format = AV_PIX_FMT_YUV420P;
    oli->cfg_w = 16;
    oli->cfg_h = 16;
    oli->age_index = -1;
    ret = test_config_output(out);
    printf("  config_output ret=%d\n", ret);
    if (ret < 0) {
        avfilter_graph_free(&graph);
        return;
    }
    for (i = 0; i < sc->nb_in; i++) {
        for (j = 0; j < sc->nframes[i]; j++) {
            AVFrame *f = make_frame(sc->pts[i][j],
                                    (AVRational){ sc->in_tb[i][0], sc->in_tb[i][1] }, 1);
            if (sc->keep_ref && i == 0 && j == 0) {
                AVFrame *clone = av_frame_clone(f);
                g_kept[0] = f;
                f = clone;
            }
            ret = ff_filter_frame(src[i]->outputs[0], f);
            printf("  push in%d pts=%" PRId64 " ret=%d\n", i, sc->pts[i][j], ret);
        }
    }
    if (!sc->no_eof) {
        for (i = 0; i < sc->nb_in; i++) {
            ff_avfilter_link_set_in_status(src[i]->outputs[0], AVERROR_EOF, sc->eof_pts[i]);
            printf("  eof in%d pts=%" PRId64 "\n", i, sc->eof_pts[i]);
        }
    }
    if (sc->set_output_status) {
        ff_avfilter_link_set_in_status(out, sc->status, sc->status_pts);
        printf("  out_status set=%d pts=%" PRId64 "\n", sc->status, sc->status_pts);
    }
    TestCtx *s = fs->priv;
    for (k = 0; k < sc->n_activate; k++) {
        if (sc->want_output && ff_outlink_get_status(out) == 0)
            ff_inlink_request_frame(out);
        ret = ff_framesync_activate(&s->fs);
        printf("  activate[%d] ret=%d eof=%d ready=%d pts=%" PRId64 "\n",
               k, ret, s->fs.eof, s->fs.frame_ready, s->fs.pts);
        if (ret < 0 && ret != FFERROR_NOT_READY)
            break;
        if (s->fs.eof && s->fs.frame_ready == 0)
            break;
    }
    drain(sink, "final");
    dump_fs(&s->fs);
    for (i = 0; i < MAX_IN; i++) {
        av_frame_free(&g_kept[i]);
    }
    avfilter_graph_free(&graph);
}

/* ------------------------------------------------------------------ */
/* scenarios                                                          */
/* ------------------------------------------------------------------ */

static const Scenario scenarios[] = {
    {
        .name = "dual_basic",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 4, 4 },
        .pts = { { 0, 1, 2, 3 }, { 0, 2, 4, 6 } },
        .eof_pts = { 4, 7 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_different_tb",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 0, .fs_tb_den = 0,
        .in_tb = { { 1, 25 }, { 1, 50 } },
        .nframes = { 3, 3 },
        .pts = { { 0, 25, 50 }, { 0, 50, 100 } },
        .eof_pts = { 75, 150 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_eof_pass",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_PASS, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 4, 2 },
        .pts = { { 0, 1, 2, 3 }, { 0, 1 } },
        .eof_pts = { 4, 2 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_eof_endall",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_ENDALL, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 4, 2 },
        .pts = { { 0, 1, 2, 3 }, { 0, 1 } },
        .eof_pts = { 4, 2 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_shortest",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 1, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 4, 2 },
        .pts = { { 0, 1, 2, 3 }, { 0, 1 } },
        .eof_pts = { 4, 2 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_repeatlast0",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 0, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 4, 2 },
        .pts = { { 0, 1, 2, 3 }, { 0, 1 } },
        .eof_pts = { 4, 2 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_ts_nearest",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_NEAREST,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 3, 3 },
        .pts = { { 0, 10, 20 }, { 3, 13, 23 } },
        .eof_pts = { 30, 33 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_auto_tb",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 0, .fs_tb_den = 0,
        .in_tb = { { 1, 25 }, { 1, 50 } },
        .nframes = { 2, 2 },
        .pts = { { 0, 25 }, { 0, 50 } },
        .eof_pts = { 50, 100 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_disabled",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .is_disabled = 1,
        .nframes = { 3, 3 },
        .pts = { { 0, 1, 2 }, { 0, 1, 2 } },
        .eof_pts = { 3, 3 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_get_writable",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 3, 3 },
        .pts = { { 0, 1, 2 }, { 0, 1, 2 } },
        .eof_pts = { 3, 3 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .get_writable = 1, .keep_ref = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_nopts",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 3, 3 },
        .pts = { { AV_NOPTS_VALUE, 0, 1 }, { AV_NOPTS_VALUE, 0, 2 } },
        .eof_pts = { 2, 3 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_int64max",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 2, 2 },
        .pts = { { INT64_MAX - 1, INT64_MAX }, { 0, 1 } },
        .eof_pts = { INT64_MAX, 2 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_empty",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 0, 0 },
        .eof_pts = { 0, 0 },
        .n_activate = 8, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_not_wanted",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 2, 2 },
        .pts = { { 0, 1 }, { 0, 1 } },
        .eof_pts = { 2, 2 },
        .n_activate = 8, .want_output = 0, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_not_ready",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 0, 0 },
        .eof_pts = { 0, 0 },
        .n_activate = 4, .want_output = 0, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
        .no_eof = 1,
    },
    {
        .name = "dual_forward_status",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 2, 2 },
        .pts = { { 0, 1 }, { 0, 1 } },
        .eof_pts = { 2, 2 },
        .n_activate = 8, .want_output = 1, .output_main = 1,
        .set_output_status = 1, .status = AVERROR_EOF, .status_pts = 5,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "generic_2",
        .nb_in = 2, .dualinput = 0,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .in_sync = { 2, 1 },
        .in_before = { EXT_STOP, EXT_NULL },
        .in_after = { EXT_INFINITY, EXT_INFINITY },
        .nframes = { 4, 4 },
        .pts = { { 0, 1, 2, 3 }, { 0, 2, 4, 6 } },
        .eof_pts = { 4, 7 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "generic_3",
        .nb_in = 3, .dualinput = 0,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 }, { 1, 25 } },
        .in_sync = { 3, 2, 1 },
        .in_before = { EXT_STOP, EXT_NULL, EXT_NULL },
        .in_after = { EXT_INFINITY, EXT_INFINITY, EXT_INFINITY },
        .nframes = { 3, 3, 3 },
        .pts = { { 0, 1, 2 }, { 0, 2, 4 }, { 0, 3, 6 } },
        .eof_pts = { 3, 6, 9 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "generic_nosync",
        .nb_in = 2, .dualinput = 0,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .in_sync = { 0, 0 },
        .in_before = { EXT_STOP, EXT_NULL },
        .in_after = { EXT_INFINITY, EXT_INFINITY },
        .nframes = { 2, 2 },
        .pts = { { 0, 1 }, { 0, 1 } },
        .eof_pts = { 2, 2 },
        .n_activate = 8, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_single",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 1, 1 },
        .pts = { { 0 }, { 0 } },
        .eof_pts = { 1, 1 },
        .n_activate = 16, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
    {
        .name = "dual_uneven",
        .nb_in = 2, .dualinput = 1,
        .eof_action = EOF_ACTION_REPEAT, .shortest = 0, .repeatlast = 1, .ts_sync_mode = TS_DEFAULT,
        .fs_tb_num = 1, .fs_tb_den = 25,
        .in_tb = { { 1, 25 }, { 1, 25 } },
        .nframes = { 5, 2 },
        .pts = { { 0, 1, 2, 3, 4 }, { 0, 1 } },
        .eof_pts = { 5, 2 },
        .n_activate = 32, .want_output = 1, .output_main = 1,
        .out_tb_num = 1, .out_tb_den = 25,
    },
};

int main(void)
{
    av_log_set_level(AV_LOG_QUIET);
    for (size_t i = 0; i < sizeof(scenarios) / sizeof(scenarios[0]); i++)
        run_scenario(&scenarios[i]);
    return 0;
}
