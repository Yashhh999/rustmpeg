/*
 * Unit oracle harness for libavfilter/f_segment.c (FFmpeg release/9.1).
 *
 * Compiles the verbatim f_segment.c into this translation unit and drives
 * the static functions directly, dumping a deterministic transcript that
 * the Rust port replays byte-for-byte.
 *
 * Build (from the configured FFmpeg 9.1 build tree):
 *   gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
 *       -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
 *       -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
 *       -DHAVE_AV_CONFIG_H -std=c17 \
 *       harness_unit.c $FF9/libavfilter/libavfilter.a \
 *       $FF9/libavformat/libavformat.a $FF9/libavcodec/libavcodec.a \
 *       $FF9/libswscale/libswscale.a $FF9/libswresample/libswresample.a \
 *       $FF9/libavutil/libavutil.a \
 *       -lm -lbz2 -lcurl -llzma -lz -latomic -pthread -o harness_unit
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
#include "libavutil/samplefmt.h"
#include "libavfilter/avfilter.h"
#include "libavfilter/avfilter_internal.h"
#include "libavfilter/filters.h"

/* verbatim upstream source: defines the static functions + FFFilter structs */
#include "libavfilter/f_segment.c"

/* ------------------------------------------------------------------ */
/* metadata                                                           */
/* ------------------------------------------------------------------ */

static void replay_metadata(void)
{
    printf("## metadata\n");
    printf("vf name=%s desc=%s flags=0x%x nb_inputs=%u nb_outputs=%u\n",
           ff_vf_segment.p.name, ff_vf_segment.p.description,
           ff_vf_segment.p.flags,
           avfilter_filter_pad_count(&ff_vf_segment.p, 0),
           avfilter_filter_pad_count(&ff_vf_segment.p, 1));
    printf("af name=%s desc=%s flags=0x%x nb_inputs=%u nb_outputs=%u\n",
           ff_af_asegment.p.name, ff_af_asegment.p.description,
           ff_af_asegment.p.flags,
           avfilter_filter_pad_count(&ff_af_asegment.p, 0),
           avfilter_filter_pad_count(&ff_af_asegment.p, 1));
    printf("vf input0 name=%s type=%d\n",
           ff_vf_segment.p.inputs[0].name, ff_vf_segment.p.inputs[0].type);
    printf("af input0 name=%s type=%d\n",
           ff_af_asegment.p.inputs[0].name, ff_af_asegment.p.inputs[0].type);
    printf("vf flags_internal=0x%x af flags_internal=0x%x\n",
           ff_vf_segment.flags_internal, ff_af_asegment.flags_internal);
}

/* ------------------------------------------------------------------ */
/* count_points                                                       */
/* ------------------------------------------------------------------ */

static void replay_count_points(void)
{
    const char *strs[] = {
        NULL, "", "a", "a|b", "||", "a|b|c", "|a", "a|", "a||b", "||||",
        "0|1|2|3|4|5|6|7|8|9",
    };
    printf("## count_points\n");
    for (size_t i = 0; i < sizeof(strs) / sizeof(strs[0]); i++) {
        int n = -1;
        count_points((char *)strs[i], &n);
        printf("count(%s)=%d\n", strs[i] ? strs[i] : "NULL", n);
    }
}

/* ------------------------------------------------------------------ */
/* parse_points                                                       */
/* ------------------------------------------------------------------ */

typedef struct ParseCase {
    const char *str;
    int nb;
    int ts;
} ParseCase;

static void replay_parse_points(void)
{
    static const ParseCase cases[] = {
        { "1|2|3", 3, 0 }, { "0|0", 2, 0 }, { "+1|+2", 2, 0 },
        { "1|+2|+3", 3, 0 }, { "abc", 1, 0 }, { "1|abc", 2, 0 },
        { "", 1, 0 }, { "1||2", 3, 0 }, { " 42 ", 1, 0 },
        { "0x10", 1, 0 }, { "-5|+3", 2, 0 }, { "1|2|3|4", 4, 0 },
        { "1", 1, 0 }, { "1|2", 3, 0 }, { "1|2|3", 2, 0 },
        { "1.5", 1, 0 }, { "1|2", 2, 1 }, { "00:00:01|00:00:02", 2, 1 },
        { "+1|+1", 2, 1 }, { "1.5|2.5", 2, 1 }, { "abc", 1, 1 },
        { "1|2", 1, 1 }, { "0:00:00.5|1:00:00", 2, 1 }, { "1e3", 1, 0 },
        { "+", 1, 0 }, { "+|+", 2, 0 }, { "-0|+0", 2, 0 },
        { "9223372036854775807|1", 2, 0 }, { "1|9223372036854775807", 2, 0 },
        { "+9223372036854775807|+1", 2, 0 }, { "9223372036854775807|+1", 2, 0 },
        { "-9223372036854775808|-1", 2, 0 }, { "9223372036854775808", 1, 0 },
        { "-9223372036854775809", 1, 0 }, { "  +12  ", 1, 0 },
        { "\t7\n", 1, 0 },
    };
    printf("## parse_points\n");
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        AVFilterContext ctx = { 0 };
        SegmentContext s = { 0 };
        int64_t pts[8];
        int ret;
        char *buf;

        s.use_timestamps = cases[i].ts;
        ctx.priv = &s;
        for (int j = 0; j < 8; j++)
            pts[j] = -12345;
        /* av_strtok() is in-place: parse a mutable copy */
        buf = strdup(cases[i].str);
        ret = parse_points(&ctx, buf, cases[i].nb, pts);
        free(buf);

        printf("parse(str=\"%s\" nb=%d ts=%d) ret=%d pts=[",
               cases[i].str, cases[i].nb, cases[i].ts, ret);
        for (int j = 0; j < cases[i].nb; j++)
            printf("%s%" PRId64, j ? "," : "", pts[j]);
        printf("]\n");
    }
}

/* ------------------------------------------------------------------ */
/* init                                                               */
/* ------------------------------------------------------------------ */

typedef struct InitCase {
    const char *args;
    int audio;
} InitCase;

static void dump_priv(AVFilterContext *ctx)
{
    SegmentContext *s = ctx->priv;
    printf("   priv: nb_points=%d use_ts=%d cur=%d last=%" PRId64 " points=[",
           s->nb_points, s->use_timestamps, s->current_point, s->last_pts);
    for (int j = 0; j < s->nb_points; j++)
        printf("%s%" PRId64, j ? "," : "", s->points[j]);
    printf("]\n");
    printf("   pads: nb_outputs=%u", ctx->nb_outputs);
    for (unsigned j = 0; j < ctx->nb_outputs; j++)
        printf(" %s(t=%d)", ctx->output_pads[j].name, ctx->output_pads[j].type);
    printf("\n");
}

static void replay_init(void)
{
    static const InitCase cases[] = {
        { "frames=2|4", 0 }, { "frames=0", 0 }, { "frames=1|2|3", 0 },
        { "timestamps=40000|80000", 0 }, { "timestamps=+100000|+100000", 0 },
        { "frames=", 0 }, { "", 0 }, { NULL, 0 },
        { "frames=1:timestamps=2", 0 }, { "frames=abc", 0 },
        { "frames=1||2", 0 },
        { "samples=100|200", 1 }, { "samples=0", 1 }, { "timestamps=1|2", 1 },
        { NULL, 1 }, { "bogus=1", 0 },
    };
    printf("## init\n");
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        AVFilterContext *ctx = ff_filter_alloc(
            cases[i].audio ? &ff_af_asegment.p : &ff_vf_segment.p, NULL);
        int ret;

        if (cases[i].args)
            ret = avfilter_init_str(ctx, cases[i].args);
        else
            ret = cases[i].audio ? audio_init(ctx) : video_init(ctx);

        printf("init(%s audio=%d) ret=%d\n",
               cases[i].args ? cases[i].args : "NULL", cases[i].audio, ret);
        if (ret >= 0)
            dump_priv(ctx);
        avfilter_free(ctx);
    }
}

/* ------------------------------------------------------------------ */
/* config_input                                                       */
/* ------------------------------------------------------------------ */

typedef struct ConfigCase {
    const char *args;
    int num, den;
} ConfigCase;

static void replay_config_input(void)
{
    static const ConfigCase cases[] = {
        { "timestamps=40000|80000", 1, 25 },
        { "timestamps=40000|80000", 1, 44100 },
        { "timestamps=40000|80000", 1, 90000 },
        { "timestamps=0|1000000", 1, 1000 },
        { "timestamps=+100000|+100000", 1, 25 },
        { "timestamps=0|0", 1, 25 },
        { "timestamps=1|2", 1, 1 },
        { "timestamps=1000000|2000000", 1, 30000 },
        { "frames=2|4", 1, 25 },
    };
    printf("## config_input\n");
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        AVFilterContext *ctx = ff_filter_alloc(&ff_vf_segment.p, NULL);
        AVFilterLink link = { 0 };
        int ret = avfilter_init_str(ctx, cases[i].args);

        if (ret < 0) {
            printf("config_input(%s tb=%d/%d) create ret=%d\n",
                   cases[i].args, cases[i].num, cases[i].den, ret);
            avfilter_free(ctx);
            continue;
        }
        link.dst = ctx;
        link.time_base = (AVRational){ cases[i].num, cases[i].den };
        link.type = AVMEDIA_TYPE_VIDEO;
        ret = config_input(&link);
        printf("config_input(%s tb=%d/%d) ret=%d\n",
               cases[i].args, cases[i].num, cases[i].den, ret);
        dump_priv(ctx);
        avfilter_free(ctx);
    }
}

/* ------------------------------------------------------------------ */
/* current_segment_finished                                           */
/* ------------------------------------------------------------------ */

static AVFilterContext *csf_setup(SegmentContext *s, FilterLink *fl,
                                  AVFilterLink *inputs[1], int64_t *points,
                                  int nb_points, int current_point,
                                  int use_timestamps, int type)
{
    AVFilterContext *ctx = av_mallocz(sizeof(*ctx));
    memset(s, 0, sizeof(*s));
    memset(fl, 0, sizeof(*fl));
    s->nb_points = nb_points;
    s->points = points;
    s->current_point = current_point;
    s->use_timestamps = use_timestamps;
    ctx->priv = s;
    fl->pub.type = type;
    inputs[0] = &fl->pub;
    ctx->inputs = inputs;
    ctx->nb_inputs = 1;
    return ctx;
}

static void replay_csf(void)
{
    printf("## current_segment_finished\n");

    /* video: frame_count_out - 1 >= points[current_point] */
    {
        int64_t points[] = { 5, 10, INT64_MAX };
        AVFrame *frame = av_frame_alloc();
        SegmentContext s;
        FilterLink fl;
        AVFilterLink *inputs[1];
        AVFilterContext *ctx;

        ctx = csf_setup(&s, &fl, inputs, points, 3, 0, 0, AVMEDIA_TYPE_VIDEO);
        for (int fc = 0; fc <= 12; fc++) {
            int ret;
            fl.frame_count_out = fc;
            ret = current_segment_finished(ctx, frame);
            printf("csf video fc_out=%d points=[5,10,MAX] cur=0 -> %d\n", fc, ret);
        }
        s.current_point = 1;
        for (int fc = 8; fc <= 12; fc++) {
            int ret;
            fl.frame_count_out = fc;
            ret = current_segment_finished(ctx, frame);
            printf("csf video fc_out=%d points=[5,10,MAX] cur=1 -> %d\n", fc, ret);
        }
        av_free(ctx);
        av_frame_free(&frame);
    }

    /* audio: sample_count_out - nb_samples >= points[current_point] */
    {
        int64_t points[] = { 100, INT64_MAX };
        AVFrame *frame = av_frame_alloc();
        SegmentContext s;
        FilterLink fl;
        AVFilterLink *inputs[1];
        AVFilterContext *ctx;

        frame->nb_samples = 50;
        ctx = csf_setup(&s, &fl, inputs, points, 2, 0, 0, AVMEDIA_TYPE_AUDIO);
        for (int sc = 0; sc <= 250; sc += 50) {
            int ret;
            fl.sample_count_out = sc;
            ret = current_segment_finished(ctx, frame);
            printf("csf audio sc_out=%d ns=50 points=[100,MAX] -> %d\n", sc, ret);
        }
        av_free(ctx);
        av_frame_free(&frame);
    }

    /* timestamps: frame->pts >= points[current_point] */
    {
        int64_t points[] = { 7, INT64_MAX };
        AVFrame *frame = av_frame_alloc();
        SegmentContext s;
        FilterLink fl;
        AVFilterLink *inputs[1];
        AVFilterContext *ctx;

        ctx = csf_setup(&s, &fl, inputs, points, 2, 0, 1, AVMEDIA_TYPE_VIDEO);
        for (int pts = 5; pts <= 9; pts++) {
            int ret;
            frame->pts = pts;
            ret = current_segment_finished(ctx, frame);
            printf("csf ts pts=%d points=[7,MAX] -> %d\n", pts, ret);
        }
        frame->pts = AV_NOPTS_VALUE;
        {
            int ret = current_segment_finished(ctx, frame);
            printf("csf ts pts=NOPTS points=[7,MAX] -> %d\n", ret);
        }
        av_free(ctx);
        av_frame_free(&frame);
    }
}

int main(void)
{
    av_log_set_level(AV_LOG_QUIET);
    replay_metadata();
    replay_count_points();
    replay_parse_points();
    replay_init();
    replay_config_input();
    replay_csf();
    return 0;
}
