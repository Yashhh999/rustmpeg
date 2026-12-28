/*
 * Graph oracle harness for libavfilter/f_segment.c (FFmpeg release/9.1).
 *
 * Drives the real filter-graph scheduler:
 *   buffer/abuffer -> segment/asegment -> buffersink/abuffersink (x N)
 * over deterministic video/audio inputs, dumping per output the frame
 * (pts, nb_samples) list, the EOF status and its pts, and the filter's
 * private state.  The Rust port replays this transcript byte-for-byte.
 *
 * Build (from the configured FFmpeg 9.1 build tree):
 *   gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
 *       -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
 *       -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
 *       -DHAVE_AV_CONFIG_H -std=c17 \
 *       harness_graph.c $FF9/libavfilter/libavfilter.a \
 *       $FF9/libavformat/libavformat.a $FF9/libavcodec/libavcodec.a \
 *       $FF9/libswscale/libswscale.a $FF9/libswresample/libswresample.a \
 *       $FF9/libavutil/libavutil.a \
 *       -lm -lbz2 -lcurl -llzma -lz -latomic -pthread -o harness_graph
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

#include "libavutil/avutil.h"
#include "libavutil/channel_layout.h"
#include "libavutil/frame.h"
#include "libavutil/log.h"
#include "libavutil/opt.h"
#include "libavutil/pixfmt.h"
#include "libavutil/rational.h"
#include "libavutil/samplefmt.h"
#include "libavfilter/avfilter.h"
#include "libavfilter/avfilter_internal.h"
#include "libavfilter/buffersink.h"
#include "libavfilter/buffersrc.h"
#include "libavfilter/filters.h"

/* verbatim upstream source: defines the static functions + FFFilter structs */
#include "libavfilter/f_segment.c"

/* buffer source / sink FFFilter globals (defined in buffersrc.c / buffersink.c) */
extern const FFFilter ff_vsrc_buffer;
extern const FFFilter ff_asrc_abuffer;
extern const FFFilter ff_vsink_buffer;
extern const FFFilter ff_asink_abuffer;

/* ------------------------------------------------------------------ */
/* helpers                                                            */
/* ------------------------------------------------------------------ */

static void dump_priv_graph(AVFilterContext *seg)
{
    SegmentContext *s = seg->priv;
    printf("   priv cur=%d last=%" PRId64 " nb_points=%d points=[",
           s->current_point, s->last_pts, s->nb_points);
    for (int j = 0; j < s->nb_points; j++)
        printf("%s%" PRId64, j ? "," : "", s->points[j]);
    printf("]\n");
}

static void drain_sink(AVFilterContext *sink, int idx)
{
    AVFrame *f = av_frame_alloc();
    FilterLinkInternal *li = ff_link_internal(sink->inputs[0]);
    int n = 0;

    printf("  out%d frames:", idx);
    while (1) {
        int ret = av_buffersink_get_frame(sink, f);
        if (ret == AVERROR_EOF)
            break;
        if (ret < 0) {
            printf(" ERR(%d)", ret);
            break;
        }
        printf(" (%" PRId64 ",%d)", f->pts, f->nb_samples);
        n++;
        av_frame_unref(f);
    }
    printf(" n=%d\n", n);
    printf("  out%d status=%d status_pts=%" PRId64 "\n", idx, li->status_in, li->status_in_pts);
    av_frame_free(&f);
}

/* ------------------------------------------------------------------ */
/* video                                                              */
/* ------------------------------------------------------------------ */

static void run_video(const char *tag, const char *args,
                      const int64_t *pts_list, int nframes,
                      int tb_num, int tb_den)
{
    AVFilterGraph *graph = avfilter_graph_alloc();
    AVFilterContext *src = NULL, *seg = NULL, **sinks = NULL;
    char src_args[256];
    char sink_name[32];
    int nout, ret;

    printf("== %s args=%s nframes=%d tb=%d/%d\n",
           tag, args ? args : "NULL", nframes, tb_num, tb_den);

    graph->nb_threads = 1;
    graph->thread_type = 0;

    snprintf(src_args, sizeof(src_args),
             "video_size=16x16:pix_fmt=yuv420p:time_base=%d/%d",
             tb_num, tb_den);
    ret = avfilter_graph_create_filter(&src, &ff_vsrc_buffer.p, "src",
                                       src_args, NULL, graph);
    if (ret < 0) { printf("  src create ret=%d\n", ret); goto fail; }
    ret = avfilter_graph_create_filter(&seg, &ff_vf_segment.p, "seg",
                                       args, NULL, graph);
    if (ret < 0) { printf("  seg_create ret=%d\n", ret); goto fail; }

    nout = (int)seg->nb_outputs;
    sinks = av_calloc(nout ? nout : 1, sizeof(*sinks));
    for (int i = 0; i < nout; i++) {
        snprintf(sink_name, sizeof(sink_name), "sink%d", i);
        ret = avfilter_graph_create_filter(&sinks[i], &ff_vsink_buffer.p,
                                           sink_name, NULL, NULL, graph);
        if (ret < 0) { printf("  sink%d create ret=%d\n", i, ret); goto fail; }
    }

    ret = avfilter_link(src, 0, seg, 0);
    if (ret < 0) { printf("  link in ret=%d\n", ret); goto fail; }
    for (int i = 0; i < nout; i++) {
        ret = avfilter_link(seg, i, sinks[i], 0);
        if (ret < 0) { printf("  link out%d ret=%d\n", i, ret); goto fail; }
    }

    ret = avfilter_graph_config(graph, NULL);
    if (ret < 0) { printf("  graph_config ret=%d\n", ret); goto fail; }

    for (int i = 0; i < nframes; i++) {
        AVFrame *f = av_frame_alloc();
        f->pts = pts_list[i];
        f->width = 16;
        f->height = 16;
        f->format = AV_PIX_FMT_YUV420P;
        f->time_base = (AVRational){ tb_num, tb_den };
        av_frame_get_buffer(f, 0);
        ret = av_buffersrc_add_frame_flags(src, f, 0);
        av_frame_free(&f);
        if (ret < 0) { printf("  add_frame ret=%d\n", ret); goto fail; }
    }
    {
        int64_t eof_pts = nframes ? pts_list[nframes - 1] + 1 : 0;
        av_buffersrc_close(src, eof_pts, 0);
    }

    for (int i = 0; i < nout; i++)
        drain_sink(sinks[i], i);
    dump_priv_graph(seg);

fail:
    av_free(sinks);
    avfilter_graph_free(&graph);
}

/* ------------------------------------------------------------------ */
/* audio                                                              */
/* ------------------------------------------------------------------ */

static void run_audio(const char *tag, const char *args,
                      const int32_t *ns_list, const int64_t *pts_list,
                      int nframes, int sr, int tb_num, int tb_den)
{
    AVFilterGraph *graph = avfilter_graph_alloc();
    AVFilterContext *src = NULL, *seg = NULL, **sinks = NULL;
    char src_args[256];
    char sink_name[32];
    int nout, ret;

    printf("== %s args=%s nframes=%d sr=%d tb=%d/%d\n",
           tag, args ? args : "NULL", nframes, sr, tb_num, tb_den);

    graph->nb_threads = 1;
    graph->thread_type = 0;

    snprintf(src_args, sizeof(src_args),
             "sample_rate=%d:sample_fmt=s16:channel_layout=stereo:time_base=%d/%d",
             sr, tb_num, tb_den);
    ret = avfilter_graph_create_filter(&src, &ff_asrc_abuffer.p, "src",
                                       src_args, NULL, graph);
    if (ret < 0) { printf("  src create ret=%d\n", ret); goto fail; }
    ret = avfilter_graph_create_filter(&seg, &ff_af_asegment.p, "seg",
                                       args, NULL, graph);
    if (ret < 0) { printf("  seg_create ret=%d\n", ret); goto fail; }

    nout = (int)seg->nb_outputs;
    sinks = av_calloc(nout ? nout : 1, sizeof(*sinks));
    for (int i = 0; i < nout; i++) {
        snprintf(sink_name, sizeof(sink_name), "sink%d", i);
        ret = avfilter_graph_create_filter(&sinks[i], &ff_asink_abuffer.p,
                                           sink_name, NULL, NULL, graph);
        if (ret < 0) { printf("  sink%d create ret=%d\n", i, ret); goto fail; }
    }

    ret = avfilter_link(src, 0, seg, 0);
    if (ret < 0) { printf("  link in ret=%d\n", ret); goto fail; }
    for (int i = 0; i < nout; i++) {
        ret = avfilter_link(seg, i, sinks[i], 0);
        if (ret < 0) { printf("  link out%d ret=%d\n", i, ret); goto fail; }
    }

    ret = avfilter_graph_config(graph, NULL);
    if (ret < 0) { printf("  graph_config ret=%d\n", ret); goto fail; }

    for (int i = 0; i < nframes; i++) {
        AVFrame *f = av_frame_alloc();
        f->pts = pts_list[i];
        f->nb_samples = ns_list[i];
        f->format = AV_SAMPLE_FMT_S16;
        f->sample_rate = sr;
        f->time_base = (AVRational){ tb_num, tb_den };
        av_channel_layout_default(&f->ch_layout, 2);
        av_frame_get_buffer(f, 0);
        ret = av_buffersrc_add_frame_flags(src, f, 0);
        av_frame_free(&f);
        if (ret < 0) { printf("  add_frame ret=%d\n", ret); goto fail; }
    }
    {
        int64_t eof_pts = nframes
            ? pts_list[nframes - 1] + ns_list[nframes - 1] : 0;
        av_buffersrc_close(src, eof_pts, 0);
    }

    for (int i = 0; i < nout; i++)
        drain_sink(sinks[i], i);
    dump_priv_graph(seg);

fail:
    av_free(sinks);
    avfilter_graph_free(&graph);
}

/* ------------------------------------------------------------------ */
/* main                                                               */
/* ------------------------------------------------------------------ */

int main(void)
{
    av_log_set_level(AV_LOG_QUIET);

    /* ---------------- video: frames mode ---------------- */
    {
        int64_t pts[10];
        for (int i = 0; i < 10; i++) pts[i] = i;
        run_video("V1", "frames=2|4", pts, 10, 1, 25);
    }
    {
        int64_t pts[] = { 0, 1, 2, 3, 4 };
        run_video("V2", "frames=0", pts, 5, 1, 25);
    }
    {
        int64_t pts[] = { 0, 1, 2 };
        run_video("V3", "frames=1|2|3|4|5", pts, 3, 1, 25);
    }
    {
        int64_t pts[] = { 0, 2, 4, 6, 8 };
        run_video("V4", "frames=3", pts, 5, 1, 25);
    }
    {
        int64_t pts[] = { 0, 1, 2, 3, 4 };
        run_video("V5", "frames=100", pts, 5, 1, 25);
    }
    {
        int64_t pts[] = { 0 };
        run_video("V6", "frames=1", pts, 1, 1, 25);
    }
    /* ---------------- video: timestamps mode ---------------- */
    {
        int64_t pts[10];
        for (int i = 0; i < 10; i++) pts[i] = i;
        run_video("V7", "timestamps=0.04|0.08", pts, 10, 1, 25);
    }
    {
        int64_t pts[10];
        for (int i = 0; i < 10; i++) pts[i] = i;
        run_video("V8", "timestamps=+0.1|+0.1", pts, 10, 1, 25);
    }
    {
        int64_t pts[] = { 0, 1, 2, 3 };
        run_video("V9", "timestamps=0|0", pts, 4, 1, 25);
    }
    {
        int64_t pts[] = { 0, 1, 2, 3, 4, 5 };
        run_video("V10", "timestamps=0|0.001", pts, 6, 1, 1000);
    }
    {
        int64_t pts[10];
        for (int i = 0; i < 10; i++) pts[i] = i;
        run_video("V11", "timestamps=0.04|0.08", pts, 10, 1, 90000);
    }
    {
        int64_t pts[] = { 0, AV_NOPTS_VALUE, 2, 3, 4, 5 };
        run_video("V12", "timestamps=0.04|0.08", pts, 6, 1, 25);
    }
    {
        int64_t pts[] = { 0, 1, 2, 3 };
        run_video("V13", "frames=0|0", pts, 4, 1, 25);
    }
    {
        int64_t pts[] = { 0, 1, 2, 3, 4, 5 };
        run_video("V14", "timestamps=0.5|1.5", pts, 6, 1, 1);
    }
    /* ---------------- audio: samples mode ---------------- */
    {
        int32_t ns[10]; int64_t pts[10];
        for (int i = 0; i < 10; i++) { ns[i] = 50; pts[i] = 50 * i; }
        run_audio("A1", "samples=100|200", ns, pts, 10, 44100, 1, 44100);
    }
    {
        int32_t ns[] = { 100, 100, 100, 100, 100 };
        int64_t pts[] = { 0, 100, 200, 300, 400 };
        run_audio("A2", "samples=0", ns, pts, 5, 44100, 1, 44100);
    }
    {
        int32_t ns[] = { 30, 70, 100, 50, 120, 80 };
        int64_t pts[] = { 0, 30, 100, 200, 250, 370 };
        run_audio("A3", "samples=150|300", ns, pts, 6, 44100, 1, 44100);
    }
    {
        int32_t ns[] = { 100, 100, 100 };
        int64_t pts[] = { 0, 100, 200 };
        run_audio("A4", "samples=1000", ns, pts, 3, 44100, 1, 44100);
    }
    {
        int32_t ns[8]; int64_t pts[8];
        for (int i = 0; i < 8; i++) { ns[i] = 25; pts[i] = 25 * i; }
        run_audio("A5", "samples=50|50|50", ns, pts, 8, 44100, 1, 44100);
    }
    /* ---------------- audio: timestamps mode ---------------- */
    {
        int32_t ns[10]; int64_t pts[10];
        for (int i = 0; i < 10; i++) { ns[i] = 100; pts[i] = 100 * i; }
        run_audio("A6", "timestamps=0.02|0.04", ns, pts, 10, 44100, 1, 44100);
    }
    {
        int32_t ns[] = { 100, 100, 100, 100, 100, 100 };
        int64_t pts[] = { 0, 100, 200, 300, 400, 500 };
        run_audio("A7", "timestamps=+0.01|+0.01", ns, pts, 6, 44100, 1, 44100);
    }
    {
        int32_t ns[] = { 4410, 4410, 4410, 4410 };
        int64_t pts[] = { 0, 4410, 8820, 13230 };
        run_audio("A8", "timestamps=0.1|0.2", ns, pts, 4, 44100, 1, 44100);
    }
    {
        int32_t ns[] = { 500 };
        int64_t pts[] = { 0 };
        run_audio("A9", "samples=100", ns, pts, 1, 44100, 1, 44100);
    }
    {
        int32_t ns[] = { 100, 100, 100 };
        int64_t pts[] = { 0, 100, 200 };
        run_audio("A10", "samples=0|0", ns, pts, 3, 44100, 1, 44100);
    }
    {
        int32_t ns[] = { 1000, 1000, 1000, 1000 };
        int64_t pts[] = { 0, 1000, 2000, 3000 };
        run_audio("A11", "samples=2500|2500", ns, pts, 4, 48000, 1, 48000);
    }
    /* ---------------- error paths ---------------- */
    {
        AVFilterContext *ctx = ff_filter_alloc(&ff_vf_segment.p, NULL);
        int ret = video_init(ctx);
        printf("== E1 noargs ret=%d\n", ret);
        avfilter_free(ctx);
    }
    {
        AVFilterContext *ctx = ff_filter_alloc(&ff_af_asegment.p, NULL);
        int ret = audio_init(ctx);
        printf("== E2 asegment noargs ret=%d\n", ret);
        avfilter_free(ctx);
    }
    {
        AVFilterContext *ctx = ff_filter_alloc(&ff_vf_segment.p, NULL);
        int ret = avfilter_init_str(ctx, "timestamps=1:frames=2");
        printf("== E3 both ret=%d\n", ret);
        avfilter_free(ctx);
    }
    {
        AVFilterContext *ctx = ff_filter_alloc(&ff_vf_segment.p, NULL);
        int ret = avfilter_init_str(ctx, "frames=abc");
        printf("== E4 badnum ret=%d\n", ret);
        avfilter_free(ctx);
    }
    {
        AVFilterContext *ctx = ff_filter_alloc(&ff_vf_segment.p, NULL);
        int ret = avfilter_init_str(ctx, "frames=1||2");
        printf("== E5 emptytok ret=%d\n", ret);
        avfilter_free(ctx);
    }
    {
        AVFilterContext *ctx = ff_filter_alloc(&ff_vf_segment.p, NULL);
        int ret = avfilter_init_str(ctx, "bogus=1");
        printf("== E6 unknownopt ret=%d\n", ret);
        avfilter_free(ctx);
    }
    return 0;
}
