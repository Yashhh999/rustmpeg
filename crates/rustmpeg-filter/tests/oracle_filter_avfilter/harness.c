/*
 * C oracle harness for libavfilter/avfilter.c (FFmpeg release/9.1).
 *
 * The verbatim upstream libavfilter/avfilter.c is compiled against the FFmpeg
 * 9.1 source tree and static build installed in /home/vscode/ffmpeg9-inst
 * (--disable-asm --enable-static).  Every function of avfilter.c is driven
 * with deterministic inputs and the results are dumped as a line-oriented
 * transcript.  Replaying the same scenario against the Rust port
 * (crates/rustmpeg-filter/src/avfilter.rs) and comparing the transcript
 * byte-for-byte is a bit-exact differential test.
 *
 * Build (paths match the swarm image):
 *
 *   mkdir -p /tmp/opencode/avfilter
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9-inst/include \
 *       -o /tmp/opencode/avfilter/harness \
 *       harness.c /home/vscode/ffmpeg9/libavfilter/avfilter.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -Wl,--start-group \
 *       -lavfilter -lavformat -lavcodec -lswresample -lswscale -lavutil \
 *       -Wl,--end-group -lm -lz -latomic -pthread -lbz2 -lcurl -llzma
 *
 * Run: ./harness > ../fixtures/oracle_filter_avfilter.txt
 *
 * Determinism rules:
 *   - no pointer values are ever printed (ASLR);
 *   - every frame payload is filled with a fixed byte pattern and only the
 *     logical pixels/samples (never linesize padding) are printed; frames
 *     are allocated with av_frame_get_buffer(f, 64) to match the Rust
 *     util's FRAME_ALIGN (the --disable-asm C build defaults to ALIGN 32);
 *   - av_log output is captured through a callback and printed inline as
 *     "LOG <level> <msg>" (the Rust port prints the same strings);
 *   - libavutil/opt.c + libavutil/eval.c internal diagnostics are filtered
 *     (the Rust util port returns error codes without logging);
 *   - the graph age heap is disabled (no_age_heap) and graph->thread_type
 *     is zeroed (graph_alloc) so the unmodeled scheduler/thread-pool code
 *     never runs.
 *
 * Wire format: one record per line.
 *   SEC <name>            section header
 *   <key> <value...>      key/value record (value may contain spaces)
 *   LOG <level> <msg>     av_log message (msg already contains its '\n')
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stddef.h>
#include <errno.h>
#include <math.h>

#include "libavutil/avassert.h"
#include "libavutil/avstring.h"
#include "libavutil/channel_layout.h"
#include "libavutil/common.h"
#include "libavutil/dict.h"
#include "libavutil/eval.h"
#include "libavutil/frame.h"
#include "libavutil/hwcontext.h"
#include "libavutil/log.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/rational.h"
#include "libavutil/samplefmt.h"

#include "libavfilter/avfilter.h"
#include "libavfilter/avfilter_internal.h"
#include "libavfilter/filters.h"
#include "libavfilter/framequeue.h"
#include "libavfilter/formats.h"
#include "libavfilter/video.h"
#include "libavfilter/audio.h"

#define P(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)
#define SEC(name) P("SEC %s", name)

/* ------------------------------------------------------------ log capture */

static void log_cb(void *avcl, int level, const char *fmt, va_list vl)
{
    char buf[4096];
    vsnprintf(buf, sizeof(buf), fmt, vl);
    /* libavutil/opt.c + libavutil/eval.c internal diagnostics: the Rust
     * util port returns the error code without logging (documented util
     * simplification — "av_log() side effects are not reproduced"), so
     * these are not part of the avfilter.c transcript. */
    if (strstr(buf, "Undefined constant or missing") != NULL
        || strstr(buf, "option value") != NULL
        || strstr(buf, "Error setting option") != NULL)
        return;
    printf("LOG %d %s", level, buf);
}

/* ------------------------------------------------------- frame utilities */

static void fill_video(AVFrame *f, int seed)
{
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(f->format);
    for (int p = 0; p < 4 && f->data[p]; p++) {
        int pw = (p == 1 || p == 2) ? AV_CEIL_RSHIFT(f->width,  desc->log2_chroma_w) : f->width;
        int ph = (p == 1 || p == 2) ? AV_CEIL_RSHIFT(f->height, desc->log2_chroma_h) : f->height;
        for (int y = 0; y < ph; y++)
            for (int x = 0; x < pw; x++)
                f->data[p][y * f->linesize[p] + x] =
                    (uint8_t)(seed + x + y * 7 + p * 13);
    }
}

static void print_video_pixels(const char *tag, const AVFrame *f)
{
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(f->format);
    for (int p = 0; p < 4 && f->data[p]; p++) {
        int pw = (p == 1 || p == 2) ? AV_CEIL_RSHIFT(f->width,  desc->log2_chroma_w) : f->width;
        printf("%s.p%d=", tag, p);
        for (int x = 0; x < pw; x++)
            printf("%02x", f->data[p][x]);
        P("");
    }
}

static AVFrame *make_video_frame(int64_t pts, int w, int h, enum AVPixelFormat fmt, int seed)
{
    AVFrame *f = av_frame_alloc();
    f->format = fmt;
    f->width  = w;
    f->height = h;
    f->pts    = pts;
    av_frame_get_buffer(f, 64);
    fill_video(f, seed);
    return f;
}

static void fill_audio(AVFrame *f, int seed)
{
    int planar = av_sample_fmt_is_planar(f->format);
    int planes = planar ? f->ch_layout.nb_channels : 1;
    int bps    = av_get_bytes_per_sample(f->format);
    int nch    = f->ch_layout.nb_channels;
    for (int p = 0; p < planes; p++) {
        /* non-planar: the single plane holds nb_samples*nch interleaved
         * samples; planar: nb_samples samples per plane. */
        int ns = planar ? f->nb_samples : f->nb_samples * nch;
        for (int s = 0; s < ns; s++) {
            int16_t v = (int16_t)(seed + s * 3 + p * 100);
            for (int b = 0; b < bps; b++)
                f->data[p][s * bps + b] = (uint8_t)((uint16_t)v >> (8 * b));
        }
    }
}

static void print_audio_samples(const char *tag, const AVFrame *f)
{
    int planar = av_sample_fmt_is_planar(f->format);
    int planes = planar ? f->ch_layout.nb_channels : 1;
    int bps    = av_get_bytes_per_sample(f->format);
    int nch    = f->ch_layout.nb_channels;
    for (int p = 0; p < planes; p++) {
        int ns = planar ? f->nb_samples : f->nb_samples * nch;
        printf("%s.p%d=", tag, p);
        for (int s = 0; s < ns; s++) {
            int16_t v = 0;
            for (int b = 0; b < bps; b++)
                v |= (int16_t)((uint16_t)f->data[p][s * bps + b] << (8 * b));
            printf("%s%d", s ? "," : "", v);
        }
        P("");
    }
}

static AVFrame *make_audio_frame(int64_t pts, int nb_samples, enum AVSampleFormat fmt,
                                 int ch, int seed)
{
    AVFrame *f = av_frame_alloc();
    f->format     = fmt;
    f->sample_rate = 48000;
    f->nb_samples  = nb_samples;
    f->pts         = pts;
    av_channel_layout_default(&f->ch_layout, ch);
    av_frame_get_buffer(f, 64);
    fill_audio(f, seed);
    return f;
}

static void dump_frame(const char *tag, const AVFrame *f)
{
    P("%s.pts=%" PRId64, tag, f->pts);
    P("%s.duration=%" PRId64, tag, f->duration);
    P("%s.width=%d", tag, f->width);
    P("%s.height=%d", tag, f->height);
    P("%s.format=%d", tag, f->format);
    P("%s.nb_samples=%d", tag, f->nb_samples);
    P("%s.sample_rate=%d", tag, f->sample_rate);
    P("%s.sar=%d/%d", tag, f->sample_aspect_ratio.num, f->sample_aspect_ratio.den);
    P("%s.colorspace=%d", tag, f->colorspace);
    P("%s.color_range=%d", tag, f->color_range);
    P("%s.alpha_mode=%d", tag, f->alpha_mode);
    P("%s.chroma_location=%d", tag, f->chroma_location);
    P("%s.ch_layout=%d/%d/%" PRIu64, tag, f->ch_layout.order, f->ch_layout.nb_channels,
      f->ch_layout.u.mask);
    P("%s.pict_type=%d", tag, f->pict_type);
}

static void dump_link(const char *tag, AVFilterLink *l)
{
    FilterLink *pl = ff_filter_link(l);
    P("%s.src=%s", tag, l->src ? l->src->filter->name : "NULL");
    P("%s.srcpad=%d", tag, (int)(l->srcpad - l->src->output_pads));
    P("%s.dst=%s", tag, l->dst ? l->dst->filter->name : "NULL");
    P("%s.dstpad=%d", tag, (int)(l->dstpad - l->dst->input_pads));
    P("%s.type=%d", tag, l->type);
    P("%s.format=%d", tag, l->format);
    P("%s.w=%d", tag, l->w);
    P("%s.h=%d", tag, l->h);
    P("%s.sar=%d/%d", tag, l->sample_aspect_ratio.num, l->sample_aspect_ratio.den);
    P("%s.colorspace=%d", tag, l->colorspace);
    P("%s.color_range=%d", tag, l->color_range);
    P("%s.sample_rate=%d", tag, l->sample_rate);
    P("%s.ch_layout=%d/%d/%" PRIu64, tag, l->ch_layout.order, l->ch_layout.nb_channels,
      l->ch_layout.u.mask);
    P("%s.time_base=%d/%d", tag, l->time_base.num, l->time_base.den);
    P("%s.alpha_mode=%d", tag, l->alpha_mode);
    P("%s.chroma_location=%d", tag, l->chroma_location);
    P("%s.graph=%s", tag, pl->graph ? "set" : "NULL");
    P("%s.current_pts=%" PRId64, tag, pl->current_pts);
    P("%s.current_pts_us=%" PRId64, tag, pl->current_pts_us);
    P("%s.min_samples=%d", tag, pl->min_samples);
    P("%s.max_samples=%d", tag, pl->max_samples);
    P("%s.frame_count_in=%" PRId64, tag, pl->frame_count_in);
    P("%s.frame_count_out=%" PRId64, tag, pl->frame_count_out);
    P("%s.sample_count_in=%" PRId64, tag, pl->sample_count_in);
    P("%s.sample_count_out=%" PRId64, tag, pl->sample_count_out);
    P("%s.frame_rate=%d/%d", tag, pl->frame_rate.num, pl->frame_rate.den);
    P("%s.hw_frames_ctx=%s", tag, pl->hw_frames_ctx ? "set" : "NULL");
    P("%s.cfg_format=%d", tag, ff_link_internal(l)->cfg_format);
    P("%s.cfg_w=%d", tag, ff_link_internal(l)->cfg_w);
    P("%s.cfg_h=%d", tag, ff_link_internal(l)->cfg_h);
    P("%s.frame_blocked_in=%d", tag, ff_link_internal(l)->frame_blocked_in);
    P("%s.status_in=%d", tag, ff_link_internal(l)->status_in);
    P("%s.status_in_pts=%" PRId64, tag, ff_link_internal(l)->status_in_pts);
    P("%s.status_out=%d", tag, ff_link_internal(l)->status_out);
    P("%s.frame_wanted_out=%d", tag, ff_link_internal(l)->frame_wanted_out);
    P("%s.age_index=%d", tag, ff_link_internal(l)->age_index);
    P("%s.init_state=%d", tag, ff_link_internal(l)->init_state);
    P("%s.fifo.queued=%zu", tag, ff_link_internal(l)->fifo.queued);
    P("%s.fifo.total_frames_head=%" PRIu64, tag, ff_link_internal(l)->fifo.total_frames_head);
    P("%s.fifo.total_frames_tail=%" PRIu64, tag, ff_link_internal(l)->fifo.total_frames_tail);
    P("%s.fifo.total_samples_head=%" PRIu64, tag, ff_link_internal(l)->fifo.total_samples_head);
    P("%s.fifo.total_samples_tail=%" PRIu64, tag, ff_link_internal(l)->fifo.total_samples_tail);
    P("%s.fifo.samples_skipped=%d", tag, ff_link_internal(l)->fifo.samples_skipped);
}

static void dump_ctx(const char *tag, AVFilterContext *ctx)
{
    FFFilterContext *ctxi = fffilterctx(ctx);
    P("%s.name=%s", tag, ctx->name ? ctx->name : "NULL");
    P("%s.filter=%s", tag, ctx->filter->name);
    P("%s.nb_inputs=%u", tag, ctx->nb_inputs);
    P("%s.nb_outputs=%u", tag, ctx->nb_outputs);
    P("%s.thread_type=%d", tag, ctx->thread_type);
    P("%s.nb_threads=%d", tag, ctx->nb_threads);
    P("%s.enable_str=%s", tag, ctx->enable_str ? ctx->enable_str : "NULL");
    P("%s.is_disabled=%d", tag, ctx->is_disabled);
    P("%s.extra_hw_frames=%d", tag, ctx->extra_hw_frames);
    P("%s.state_flags=%u", tag, ctxi->state_flags);
    P("%s.ready=%u", tag, ctxi->ready);
    P("%s.execute=%s", tag, ctxi->execute ? "set" : "NULL");
    P("%s.priv=%s", tag, ctx->priv ? "set" : "NULL");
    P("%s.graph=%s", tag, ctx->graph ? "set" : "NULL");
}


/* The age heap (avfiltergraph.c scheduler) is not modeled by the Rust port
 * (age_index stays -1, ff_avfilter_graph_update_heap is a no-op).  Upstream
 * avfilter_graph_config() sets age_index = -1 on every link before building
 * the sink-link heap; replicate that so update_link_current_pts() never
 * touches the uninitialized heap. */
static void no_age_heap(AVFilterGraph *graph)
{
    for (unsigned i = 0; i < graph->nb_filters; i++) {
        AVFilterContext *f = graph->filters[i];
        for (unsigned j = 0; j < f->nb_inputs; j++)
            if (f->inputs[j])
                ff_link_internal(f->inputs[j])->age_index = -1;
        for (unsigned j = 0; j < f->nb_outputs; j++)
            if (f->outputs[j])
                ff_link_internal(f->outputs[j])->age_index = -1;
    }
}

static int config_links(AVFilterContext *ctx)
{
    int ret = ff_filter_config_links(ctx);
    if (ctx->graph)
        no_age_heap(ctx->graph);
    return ret;
}


/* avfilter_graph_alloc() with thread_type zeroed: the Rust port does not
 * model the graph thread pool, so avfilter_graph_alloc_filter() must not
 * run ff_graph_thread_init() (which logs the machine-dependent
 * "detected N logical cores" line).  The ALLOC section prints the real
 * default (AVFILTER_THREAD_SLICE) before zeroing. */
static AVFilterGraph *graph_alloc(void)
{
    AVFilterGraph *g = avfilter_graph_alloc();
    g->thread_type = 0;
    return g;
}

/* --------------------------------------------------------- filter definitions */

/* video source: 0 in, 1 out; config_props sets the link properties */
static int vsrc_config_props(AVFilterLink *link)
{
    P("cb.vsrc_config_props");
    link->w = 64;
    link->h = 48;
    link->time_base = (AVRational){ 1, 25 };
    ff_filter_link(link)->frame_rate = (AVRational){ 25, 1 };
    link->format = AV_PIX_FMT_YUV420P;
    link->sample_aspect_ratio = (AVRational){ 4, 3 };
    return 0;
}

/* video source that refuses to set w/h (error path) */
static int vsrc_bad_config_props(AVFilterLink *link)
{
    P("cb.vsrc_bad_config_props");
    link->time_base = (AVRational){ 1, 25 };
    link->format = AV_PIX_FMT_YUV420P;
    return 0;
}

/* audio source: 0 in, 1 out */
static int asrc_config_props(AVFilterLink *link)
{
    P("cb.asrc_config_props");
    link->sample_rate = 48000;
    av_channel_layout_default(&link->ch_layout, 2);
    link->time_base = (AVRational){ 1, 48000 };
    link->format = AV_SAMPLE_FMT_S16;
    return 0;
}

/* planar audio source */
static int asrcp_config_props(AVFilterLink *link)
{
    P("cb.asrcp_config_props");
    link->sample_rate = 48000;
    av_channel_layout_default(&link->ch_layout, 2);
    link->time_base = (AVRational){ 1, 48000 };
    link->format = AV_SAMPLE_FMT_S16P;
    return 0;
}

/* pass-through config_props: copy the negotiated properties from the input
 * link to the output link (real filters do this; the harness filters have
 * no query_formats, so this seeds the output link). */
static int passthrough_config_props(AVFilterLink *link)
{
    P("cb.passthrough_config_props");
    AVFilterContext *ctx = link->src;
    if (ctx->nb_inputs > 0 && ctx->inputs[0]) {
        AVFilterLink *in = ctx->inputs[0];
        link->format = in->format;
        link->w = in->w;
        link->h = in->h;
        link->time_base = in->time_base;
        link->sample_aspect_ratio = in->sample_aspect_ratio;
        link->sample_rate = in->sample_rate;
        av_channel_layout_copy(&link->ch_layout, &in->ch_layout);
        ff_filter_link(link)->frame_rate = ff_filter_link(in)->frame_rate;
    }
    return 0;
}

/* plain video filter: 1 in, 1 out, no filter_frame (default_filter_frame) */
static const AVFilterPad vnull_inputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO },
};
static const AVFilterPad vnull_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .config_props = passthrough_config_props },
};

/* video sink: 1 in, 0 out */
static int vsink_filter_frame(AVFilterLink *link, AVFrame *frame)
{
    P("cb.vsink_filter_frame");
    dump_frame("sink", frame);
    print_video_pixels("sink", frame);
    av_frame_free(&frame);
    return 0;
}
static const AVFilterPad vsink_inputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .filter_frame = vsink_filter_frame },
};

/* audio sink */
static int asink_filter_frame(AVFilterLink *link, AVFrame *frame)
{
    P("cb.asink_filter_frame");
    dump_frame("asink", frame);
    print_audio_samples("asink", frame);
    av_frame_free(&frame);
    return 0;
}
static const AVFilterPad asink_inputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_AUDIO, .filter_frame = asink_filter_frame },
};

/* audio filter: 1 in, 1 out, no callbacks */
static const AVFilterPad anull_inputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_AUDIO },
};
static const AVFilterPad anull_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_AUDIO, .config_props = passthrough_config_props },
};

/* timeline filter: 1 in, 1 out, SUPPORT_TIMELINE_GENERIC */
static const AVFilterPad tl_inputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO },
};
static const AVFilterPad tl_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .config_props = passthrough_config_props },
};

/* filter with 2 inputs, no config_props on outputs (error path) */
static const AVFilterPad two_in_inputs[] = {
    { .name = "a", .type = AVMEDIA_TYPE_VIDEO },
    { .name = "b", .type = AVMEDIA_TYPE_VIDEO },
};
static const AVFilterPad two_in_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO },
};

/* filter with private options */
typedef struct PrivData {
    const AVClass *class;
    int priv_int;
    char *priv_str;
    int priv_rt;
} PrivData;
static const AVOption priv_options[] = {
    { "priv_int", "private int", offsetof(PrivData, priv_int), AV_OPT_TYPE_INT,
      { .i64 = 7 }, 0, 100, AV_OPT_FLAG_FILTERING_PARAM },
    { "priv_str", "private string", offsetof(PrivData, priv_str), AV_OPT_TYPE_STRING,
      { .str = "dflt" }, 0, 0, AV_OPT_FLAG_FILTERING_PARAM },
    { "priv_rt", "private runtime int", offsetof(PrivData, priv_rt), AV_OPT_TYPE_INT,
      { .i64 = 1 }, 0, 100, AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_RUNTIME_PARAM },
    { NULL },
};
static const AVClass priv_class = {
    .class_name = "privfilter",
    .item_name  = av_default_item_name,
    .option     = priv_options,
    .version    = LIBAVUTIL_VERSION_INT,
    .category   = AV_CLASS_CATEGORY_FILTER,
};
static int priv_init(AVFilterContext *ctx)
{
    PrivData *p = ctx->priv;
    P("cb.priv_init int=%d str=%s", p->priv_int, p->priv_str);
    return 0;
}
static void priv_uninit(AVFilterContext *ctx)
{
    PrivData *p = ctx->priv;
    P("cb.priv_uninit int=%d str=%s", p->priv_int, p->priv_str);
}
static int priv_process_command(AVFilterContext *ctx, const char *cmd, const char *arg,
                                char *res, int res_len, int flags)
{
    P("cb.priv_process_command cmd=%s arg=%s res_len=%d flags=%d", cmd, arg, res_len, flags);
    if (!strcmp(cmd, "echo")) {
        if (res && res_len > 0)
            av_strlcpy(res, arg, res_len);
        return 0;
    }
    return AVERROR(ENOSYS);
}
static const AVFilterPad priv_inputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO },
};
static const AVFilterPad priv_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO },
};

/* custom get_buffer pads */
static AVFrame *custom_get_video_buffer(AVFilterLink *link, int w, int h)
{
    P("cb.custom_get_video_buffer w=%d h=%d", w, h);
    AVFrame *f = av_frame_alloc();
    f->format = link->format;
    f->width  = w;
    f->height = h;
    av_frame_get_buffer(f, 0);
    fill_video(f, 99);
    return f;
}
static AVFrame *custom_get_audio_buffer(AVFilterLink *link, int nb_samples)
{
    P("cb.custom_get_audio_buffer nb_samples=%d", nb_samples);
    AVFrame *f = av_frame_alloc();
    f->format      = link->format;
    f->sample_rate = link->sample_rate;
    f->nb_samples  = nb_samples;
    av_channel_layout_copy(&f->ch_layout, &link->ch_layout);
    av_frame_get_buffer(f, 0);
    fill_audio(f, 77);
    return f;
}
static const AVFilterPad custom_in[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .get_buffer.video = custom_get_video_buffer },
};
static const AVFilterPad custom_out[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO },
};
static const AVFilterPad custom_a_in[] = {
    { .name = "default", .type = AVMEDIA_TYPE_AUDIO, .get_buffer.audio = custom_get_audio_buffer },
};
static const AVFilterPad custom_a_out[] = {
    { .name = "default", .type = AVMEDIA_TYPE_AUDIO },
};

/* request_frame callback (legacy pull) */
static int req_frame_cb(AVFilterLink *link)
{
    P("cb.req_frame_cb");
    return 0;
}
static const AVFilterPad req_out[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .request_frame = req_frame_cb },
};
static const AVFilterPad req_in[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO },
};

#define FILTER_DEFINE(fname, ins, n_ins, outs, n_outs, fflags) \
    static FFFilter fname = { \
        .p = { \
            .name = #fname, \
            .inputs = ins, \
            .outputs = outs, \
            .flags = fflags, \
        }, \
        .nb_inputs  = n_ins, \
        .nb_outputs = n_outs, \
        .formats_state = FF_FILTER_FORMATS_QUERY_FUNC, \
        .priv_size = 0, \
        .flags_internal = 0, \
    }

static const AVFilterPad vsrc_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .config_props = vsrc_config_props },
};
static const AVFilterPad vsrc_bad_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO, .config_props = vsrc_bad_config_props },
};
static const AVFilterPad asrc_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_AUDIO, .config_props = asrc_config_props },
};
static const AVFilterPad asrcp_outputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_AUDIO, .config_props = asrcp_config_props },
};

FILTER_DEFINE(vsrc_filter, NULL, 0, vsrc_outputs, 1, 0);
FILTER_DEFINE(vsrc_bad_filter, NULL, 0, vsrc_bad_outputs, 1, 0);
FILTER_DEFINE(vnull_filter, vnull_inputs, 1, vnull_outputs, 1, 0);
FILTER_DEFINE(vsink_filter, vsink_inputs, 1, NULL, 0, 0);
FILTER_DEFINE(anull_filter, anull_inputs, 1, anull_outputs, 1, 0);
FILTER_DEFINE(asink_filter, asink_inputs, 1, NULL, 0, 0);
FILTER_DEFINE(asrc_filter, NULL, 0, asrc_outputs, 1, 0);
FILTER_DEFINE(asrcp_filter, NULL, 0, asrcp_outputs, 1, 0);
FILTER_DEFINE(tl_filter, tl_inputs, 1, tl_outputs, 1, AVFILTER_FLAG_SUPPORT_TIMELINE_GENERIC);
FILTER_DEFINE(two_in_filter, two_in_inputs, 2, two_in_outputs, 1, 0);
FILTER_DEFINE(priv_filter, priv_inputs, 1, priv_outputs, 1, 0);
FILTER_DEFINE(custom_filter, custom_in, 1, custom_out, 1, 0);
FILTER_DEFINE(custom_a_filter, custom_a_in, 1, custom_a_out, 1, 0);
FILTER_DEFINE(req_filter, req_in, 1, req_out, 1, 0);

/* fix up the filters that need extra fields */
static void init_filters(void)
{
    /* priv filter: private class + init/uninit/process_command */
    priv_filter.p.priv_class = &priv_class;
    priv_filter.priv_size = sizeof(PrivData);
    priv_filter.init = priv_init;
    priv_filter.uninit = priv_uninit;
    priv_filter.process_command = priv_process_command;
}

/* ------------------------------------------------------------------ tests */

/* ---------------- section FQ: framequeue ---------------- */
static void test_framequeue(void)
{
    SEC("FQ");
    FFFrameQueueGlobal g;
    FFFrameQueue q = { 0 };
    ff_framequeue_global_init(&g);
    P("g.max_queued=%zu", g.max_queued);
    P("g.queued=%zu", g.queued);
    ff_framequeue_init(&q, &g);
    P("q.global_ok=%d", q.global == &g);

    AVFrame *f0 = make_video_frame(10, 16, 12, AV_PIX_FMT_YUV420P, 1);
    AVFrame *f1 = make_video_frame(20, 16, 12, AV_PIX_FMT_YUV420P, 2);
    AVFrame *f2 = make_video_frame(30, 16, 12, AV_PIX_FMT_YUV420P, 3);
    f1->nb_samples = 6; /* audio-ish sample counts for the statistics */
    f2->nb_samples = 10;

    P("add0=%d", ff_framequeue_add(&q, f0));
    P("add1=%d", ff_framequeue_add(&q, f1));
    P("add2=%d", ff_framequeue_add(&q, f2));
    P("queued=%zu", ff_framequeue_queued_frames(&q));
    P("g.queued=%zu", g.queued);
    P("total_frames_head=%" PRIu64, q.total_frames_head);
    P("total_frames_tail=%" PRIu64, q.total_frames_tail);
    P("total_samples_head=%" PRIu64, q.total_samples_head);
    P("total_samples_tail=%" PRIu64, q.total_samples_tail);
    P("queued_samples=%" PRIu64, ff_framequeue_queued_samples(&q));

    const AVFrame *p0 = ff_framequeue_peek(&q, 0);
    const AVFrame *p2 = ff_framequeue_peek(&q, 2);
    P("peek0.pts=%" PRId64, p0->pts);
    P("peek2.pts=%" PRId64, p2->pts);

    AVFrame *t = ff_framequeue_take(&q);
    P("take.pts=%" PRId64, t->pts);
    av_frame_free(&t);
    P("queued=%zu", ff_framequeue_queued_frames(&q));
    P("g.queued=%zu", g.queued);
    P("total_frames_tail=%" PRIu64, q.total_frames_tail);
    P("total_samples_tail=%" PRIu64, q.total_samples_tail);
    P("samples_skipped=%d", q.samples_skipped);

    /* skip samples on the front frame */
    AVFrame *front = ff_framequeue_peek(&q, 0);
    P("front.before.pts=%" PRId64, front->pts);
    P("front.before.nb_samples=%d", front->nb_samples);
    P("front.before.linesize0=%d", front->linesize[0]);
    ff_framequeue_skip_samples(&q, 2, (AVRational){ 1, 1000 });
    front = ff_framequeue_peek(&q, 0);
    P("front.after.pts=%" PRId64, front->pts);
    P("front.after.nb_samples=%d", front->nb_samples);
    P("front.after.linesize0=%d", front->linesize[0]);
    P("total_samples_tail=%" PRIu64, q.total_samples_tail);
    P("samples_skipped=%d", q.samples_skipped);

    /* take the rest (ff_framequeue_take must not be called when empty) */
    while (ff_framequeue_queued_frames(&q)) {
        t = ff_framequeue_take(&q);
        av_frame_free(&t);
    }
    P("queued=%zu", ff_framequeue_queued_frames(&q));
    P("g.queued=%zu", g.queued);
    P("total_frames_tail=%" PRIu64, q.total_frames_tail);
    P("total_samples_tail=%" PRIu64, q.total_samples_tail);

    ff_framequeue_free(&q);
    P("freed.queued=%zu", q.queued);
    P("freed.global=%s", q.global ? "set" : "NULL");
}

/* ---------------- section ALLOC ---------------- */
static void test_alloc(void)
{
    SEC("ALLOC");
    AVFilterGraph *graph = avfilter_graph_alloc();
    P("graph.thread_type=%d", graph->thread_type);
    graph->thread_type = 0; /* no thread pool (see graph_alloc) */
    P("graph.nb_threads=%d", graph->nb_threads);
    P("graph.nb_filters=%u", graph->nb_filters);
    P("graph.scale_sws_opts=%s", graph->scale_sws_opts ? graph->scale_sws_opts : "NULL");
    P("graph.aresample_swr_opts=%s", graph->aresample_swr_opts ? graph->aresample_swr_opts : "NULL");
    P("graph.max_buffered_frames=%u", graph->max_buffered_frames);
    P("graph.opaque=%s", graph->opaque ? "set" : "NULL");
    P("graph.execute=%s", graph->execute ? "set" : "NULL");
    P("graph.thread_execute=%s", fffiltergraph(graph)->thread_execute ? "set" : "NULL");
    P("graph.frame_queues.max_queued=%zu", fffiltergraph(graph)->frame_queues.max_queued);
    P("graph.frame_queues.queued=%zu", fffiltergraph(graph)->frame_queues.queued);
    P("graph.disable_auto_convert=%u", fffiltergraph(graph)->disable_auto_convert);

    AVFilterContext *src = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src");
    AVFilterContext *nul = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "nul");
    AVFilterContext *snk = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk");
    P("nb_filters=%u", graph->nb_filters);

    dump_ctx("src", src);
    dump_ctx("nul", nul);
    dump_ctx("snk", snk);

    P("pad_count.vsrc.in=%u", avfilter_filter_pad_count(&vsrc_filter.p, 0));
    P("pad_count.vsrc.out=%u", avfilter_filter_pad_count(&vsrc_filter.p, 1));
    P("pad_count.vsink.in=%u", avfilter_filter_pad_count(&vsink_filter.p, 0));
    P("pad_count.vsink.out=%u", avfilter_filter_pad_count(&vsink_filter.p, 1));
    P("pad_name.vsrc.out0=%s", avfilter_pad_get_name(vsrc_filter.p.outputs, 0));
    P("pad_type.vsrc.out0=%d", avfilter_pad_get_type(vsrc_filter.p.outputs, 0));
    P("pad_name.vsink.in0=%s", avfilter_pad_get_name(vsink_filter.p.inputs, 0));
    P("pad_type.vsink.in0=%d", avfilter_pad_get_type(vsink_filter.p.inputs, 0));
    P("pad_name.vnull.in0=%s", avfilter_pad_get_name(vnull_filter.p.inputs, 0));

    P("nb_threads.src=%d", ff_filter_get_nb_threads(src));
    graph->nb_threads = 4;
    P("nb_threads.src.g4=%d", ff_filter_get_nb_threads(src));
    src->nb_threads = 2;
    P("nb_threads.src.g4.c2=%d", ff_filter_get_nb_threads(src));
    src->nb_threads = 8;
    P("nb_threads.src.g4.c8=%d", ff_filter_get_nb_threads(src));
    graph->nb_threads = 0;
    P("nb_threads.src.g0.c8=%d", ff_filter_get_nb_threads(src));

    /* ff_filter_alloc with NULL filter */
    P("alloc.null=%s", ff_filter_alloc(NULL, "x") ? "nonnull" : "NULL");

    avfilter_free(src);
    avfilter_free(nul);
    avfilter_free(snk);
    P("nb_filters.after_free=%u", graph->nb_filters);
    avfilter_graph_free(&graph);
    P("graph.freed=%s", graph ? "nonnull" : "NULL");
}

/* ---------------- section LINK ---------------- */
static void test_link(void)
{
    SEC("LINK");
    AVFilterGraph *graph = graph_alloc();
    AVFilterContext *src = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src");
    AVFilterContext *nul = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "nul");
    AVFilterContext *snk = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk");

    /* not initialized yet */
    P("link.uninit=%d", avfilter_link(src, 0, nul, 0));

    int r;
    r = avfilter_init_str(src, NULL); P("init.src=%d", r);
    r = avfilter_init_str(nul, NULL); P("init.nul=%d", r);
    r = avfilter_init_str(snk, NULL); P("init.snk=%d", r);
    dump_ctx("src", src);

    /* bad pad indices */
    P("link.badsrcpad=%d", avfilter_link(src, 1, nul, 0));
    P("link.baddstpad=%d", avfilter_link(src, 0, nul, 1));
    /* type mismatch: video output -> audio input */
    AVFilterContext *anul = avfilter_graph_alloc_filter(graph, &anull_filter.p, "anul");
    r = avfilter_init_str(anul, NULL); P("init.anul=%d", r);
    P("link.typemismatch=%d", avfilter_link(src, 0, anul, 0));
    /* ok */
    P("link.ok=%d", avfilter_link(src, 0, nul, 0));
    /* double link */
    P("link.double=%d", avfilter_link(src, 0, nul, 0));
    P("link.ok2=%d", avfilter_link(nul, 0, snk, 0));

    dump_link("l0", src->outputs[0]);
    P("l0.same=%d", src->outputs[0] == nul->inputs[0]);
    P("l1.same=%d", nul->outputs[0] == snk->inputs[0]);
    P("l0.fifo.global_ok=%d",
      ff_link_internal(src->outputs[0])->fifo.global == &fffiltergraph(graph)->frame_queues);

    avfilter_free(src);
    avfilter_free(nul);
    avfilter_free(snk);
    avfilter_free(anul);
    avfilter_graph_free(&graph);
}

/* ---------------- section CONFIG ---------------- */
static void test_config(void)
{
    SEC("CONFIG");
    AVFilterGraph *graph = graph_alloc();
    AVFilterContext *src = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src");
    AVFilterContext *nul = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "nul");
    AVFilterContext *snk = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk");
    int r;
    r = avfilter_init_str(src, NULL); P("init.src=%d", r);
    r = avfilter_init_str(nul, NULL); P("init.nul=%d", r);
    r = avfilter_init_str(snk, NULL); P("init.snk=%d", r);
    P("link.0=%d", avfilter_link(src, 0, nul, 0));
    P("link.1=%d", avfilter_link(nul, 0, snk, 0));

    P("config_links.snk=%d", config_links(snk));
    dump_link("l0", src->outputs[0]);
    dump_link("l1", nul->outputs[0]);

    /* re-config is a no-op (AVLINK_INIT) */
    P("config_links.snk2=%d", config_links(snk));

    /* circular chain detection */
    AVFilterContext *c1 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "c1");
    AVFilterContext *c2 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "c2");
    r = avfilter_init_str(c1, NULL); P("init.c1=%d", r);
    r = avfilter_init_str(c2, NULL); P("init.c2=%d", r);
    P("link.c1=%d", avfilter_link(c1, 0, c2, 0));
    P("link.c2=%d", avfilter_link(c2, 0, c1, 0));
    P("config_links.circular=%d", config_links(c1));
    dump_link("lc0", c1->outputs[0]);
    dump_link("lc1", c2->outputs[0]);

    /* filter with 2 inputs and no config_props on outputs */
    AVFilterContext *two = avfilter_graph_alloc_filter(graph, &two_in_filter.p, "two");
    AVFilterContext *tsrc = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "tsrc");
    AVFilterContext *tsrc2 = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "tsrc2");
    r = avfilter_init_str(two, NULL); P("init.two=%d", r);
    r = avfilter_init_str(tsrc, NULL); P("init.tsrc=%d", r);
    r = avfilter_init_str(tsrc2, NULL); P("init.tsrc2=%d", r);
    P("link.two.0=%d", avfilter_link(tsrc, 0, two, 0));
    P("link.two.1=%d", avfilter_link(tsrc2, 0, two, 1));
    P("config_links.two=%d", config_links(two));

    /* video source that does not set w/h */
    AVFilterGraph *g2 = graph_alloc();
    AVFilterContext *bsrc = avfilter_graph_alloc_filter(g2, &vsrc_bad_filter.p, "bsrc");
    AVFilterContext *bsnk = avfilter_graph_alloc_filter(g2, &vsink_filter.p, "bsnk");
    r = avfilter_init_str(bsrc, NULL); P("init.bsrc=%d", r);
    r = avfilter_init_str(bsnk, NULL); P("init.bsnk=%d", r);
    P("link.b=%d", avfilter_link(bsrc, 0, bsnk, 0));
    P("config_links.bad=%d", config_links(bsnk));

    /* audio chain: time_base propagation */
    AVFilterGraph *g3 = graph_alloc();
    AVFilterContext *asrc = avfilter_graph_alloc_filter(g3, &asrc_filter.p, "asrc");
    AVFilterContext *anul = avfilter_graph_alloc_filter(g3, &anull_filter.p, "anul");
    AVFilterContext *asnk = avfilter_graph_alloc_filter(g3, &asink_filter.p, "asnk");
    r = avfilter_init_str(asrc, NULL); P("init.asrc=%d", r);
    r = avfilter_init_str(anul, NULL); P("init.anul=%d", r);
    r = avfilter_init_str(asnk, NULL); P("init.asnk=%d", r);
    P("link.a.0=%d", avfilter_link(asrc, 0, anul, 0));
    P("link.a.1=%d", avfilter_link(anul, 0, asnk, 0));
    P("config_links.a=%d", config_links(asnk));
    dump_link("la0", asrc->outputs[0]);
    dump_link("la1", anul->outputs[0]);

    /* hw_frames_ctx propagation through a non-hwframe-aware filter */
    AVFilterGraph *g4 = graph_alloc();
    AVFilterContext *h0 = avfilter_graph_alloc_filter(g4, &vnull_filter.p, "h0");
    AVFilterContext *h1 = avfilter_graph_alloc_filter(g4, &vnull_filter.p, "h1");
    AVFilterContext *h2 = avfilter_graph_alloc_filter(g4, &vnull_filter.p, "h2");
    r = avfilter_init_str(h0, NULL); P("init.h0=%d", r);
    r = avfilter_init_str(h1, NULL); P("init.h1=%d", r);
    r = avfilter_init_str(h2, NULL); P("init.h2=%d", r);
    P("link.h.0=%d", avfilter_link(h0, 0, h1, 0));
    P("link.h.1=%d", avfilter_link(h1, 0, h2, 0));
    /* h0 is a source-less filter: give its output link an hw_frames_ctx */
    AVBufferRef *hw = av_buffer_alloc(sizeof(AVHWFramesContext));
    memset(hw->data, 0, sizeof(AVHWFramesContext));
    ff_filter_link(h0->outputs[0])->hw_frames_ctx = av_buffer_ref(hw);
    P("config_links.h=%d", config_links(h2));
    P("h1.in.hw=%s", avfilter_link_get_hw_frames_ctx(h1->inputs[0]) ? "set" : "NULL");
    P("h2.in.hw=%s", avfilter_link_get_hw_frames_ctx(h2->inputs[0]) ? "set" : "NULL");
    P("h1.out.hw=%s", avfilter_link_get_hw_frames_ctx(h1->outputs[0]) ? "set" : "NULL");

    /* side data clone: s0 output link side data -> s1 output link */
    AVFilterContext *s0 = avfilter_graph_alloc_filter(g4, &vsrc_filter.p, "s0");
    AVFilterContext *s1 = avfilter_graph_alloc_filter(g4, &vnull_filter.p, "s1");
    AVFilterContext *s2 = avfilter_graph_alloc_filter(g4, &vnull_filter.p, "s2");
    r = avfilter_init_str(s0, NULL); P("init.s0=%d", r);
    r = avfilter_init_str(s1, NULL); P("init.s1=%d", r);
    r = avfilter_init_str(s2, NULL); P("init.s2=%d", r);
    P("link.s.0=%d", avfilter_link(s0, 0, s1, 0));
    P("link.s.1=%d", avfilter_link(s1, 0, s2, 0));
    AVFrame *sdf = av_frame_alloc();
    AVFrameSideData *sd = av_frame_new_side_data(sdf, AV_FRAME_DATA_DISPLAYMATRIX, 32);
    for (int i = 0; i < 32; i++)
        sd->data[i] = (uint8_t)(0xa0 + i);
    P("sd.clone=%d", av_frame_side_data_clone(&s0->outputs[0]->side_data,
                                             &s0->outputs[0]->nb_side_data, sd, 0));
    P("config_links.s=%d", config_links(s2));
    P("s1.in.nb_sd=%d", s1->inputs[0]->nb_side_data);
    if (s1->inputs[0]->nb_side_data > 0) {
        P("s1.in.sd.type=%d", s1->inputs[0]->side_data[0]->type);
        P("s1.in.sd.size=%zu", s1->inputs[0]->side_data[0]->size);
        printf("s1.in.sd.data=");
        for (int i = 0; i < 32; i++)
            printf("%02x", s1->inputs[0]->side_data[0]->data[i]);
        P("");
    }

    av_frame_free(&sdf);
    av_buffer_unref(&hw);
    avfilter_free(src); avfilter_free(nul); avfilter_free(snk);
    avfilter_free(c1); avfilter_free(c2);
    avfilter_free(two); avfilter_free(tsrc); avfilter_free(tsrc2);
    avfilter_graph_free(&g2);
    avfilter_graph_free(&g3);
    avfilter_graph_free(&g4);
    avfilter_graph_free(&graph);
}

/* ---------------- section BUF: buffer getters ---------------- */
static void test_buf(void)
{
    SEC("BUF");
    AVFilterGraph *graph = graph_alloc();
    /* custom video getter: vsrc -> custom -> snk */
    AVFilterContext *src = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src");
    AVFilterContext *cus = avfilter_graph_alloc_filter(graph, &custom_filter.p, "cus");
    AVFilterContext *snk = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk");
    int r;
    r = avfilter_init_str(src, NULL); P("init.src=%d", r);
    r = avfilter_init_str(cus, NULL); P("init.cus=%d", r);
    r = avfilter_init_str(snk, NULL); P("init.snk=%d", r);
    P("link.0=%d", avfilter_link(src, 0, cus, 0));
    P("link.1=%d", avfilter_link(cus, 0, snk, 0));
    P("config=%d", config_links(snk));

    AVFilterLink *l0 = src->outputs[0];   /* dst = cus (custom getter) */
    AVFilterLink *l1 = cus->outputs[0];   /* dst = snk (default getter) */
    /* no config_props on cus/snk: seed the negotiated properties manually */
    l1->format = AV_PIX_FMT_YUV420P;
    l1->w = 64;
    l1->h = 48;

    AVFrame *v = ff_get_video_buffer(l0, 64, 48);
    P("get_video.custom=%s", v ? "nonnull" : "NULL");
    dump_frame("gv", v);
    print_video_pixels("gv", v);
    av_frame_free(&v);

    v = ff_get_video_buffer(l1, 64, 48);
    P("get_video.default=%s", v ? "nonnull" : "NULL");
    dump_frame("gvd", v);
    av_frame_free(&v);

    v = ff_default_get_video_buffer(l0, 64, 48);
    P("get_video.default_direct=%s", v ? "nonnull" : "NULL");
    dump_frame("gvdd", v);
    av_frame_free(&v);

    v = ff_null_get_video_buffer(l0, 64, 48);
    P("get_video.null=%s", v ? "nonnull" : "NULL");
    dump_frame("gvn", v);
    av_frame_free(&v);

    /* custom audio getter */
    AVFilterGraph *g2 = graph_alloc();
    AVFilterContext *asrc = avfilter_graph_alloc_filter(g2, &asrc_filter.p, "asrc");
    AVFilterContext *acus = avfilter_graph_alloc_filter(g2, &custom_a_filter.p, "acus");
    AVFilterContext *asnk = avfilter_graph_alloc_filter(g2, &asink_filter.p, "asnk");
    r = avfilter_init_str(asrc, NULL); P("init.asrc=%d", r);
    r = avfilter_init_str(acus, NULL); P("init.acus=%d", r);
    r = avfilter_init_str(asnk, NULL); P("init.asnk=%d", r);
    P("link.a.0=%d", avfilter_link(asrc, 0, acus, 0));
    P("link.a.1=%d", avfilter_link(acus, 0, asnk, 0));
    P("config.a=%d", config_links(asnk));

    AVFilterLink *al0 = asrc->outputs[0];
    AVFilterLink *al1 = acus->outputs[0];
    al1->format = AV_SAMPLE_FMT_S16;
    al1->sample_rate = 48000;
    av_channel_layout_default(&al1->ch_layout, 2);
    AVFrame *a = ff_get_audio_buffer(al0, 8);
    P("get_audio.custom=%s", a ? "nonnull" : "NULL");
    dump_frame("ga", a);
    print_audio_samples("ga", a);
    av_frame_free(&a);

    a = ff_get_audio_buffer(al1, 8);
    P("get_audio.default=%s", a ? "nonnull" : "NULL");
    dump_frame("gad", a);
    print_audio_samples("gad", a);
    av_frame_free(&a);

    a = ff_default_get_audio_buffer(al0, 8);
    P("get_audio.default_direct=%s", a ? "nonnull" : "NULL");
    dump_frame("gadd", a);
    print_audio_samples("gadd", a);
    av_frame_free(&a);

    a = ff_null_get_audio_buffer(al0, 8);
    P("get_audio.null=%s", a ? "nonnull" : "NULL");
    dump_frame("gan", a);
    print_audio_samples("gan", a);
    av_frame_free(&a);

    avfilter_free(src); avfilter_free(cus); avfilter_free(snk);
    avfilter_graph_free(&g2);
    avfilter_graph_free(&graph);
}

/* ---------------- section FLOW ---------------- */
static void test_flow(void)
{
    SEC("FLOW");
    AVFilterGraph *graph = graph_alloc();
    AVFilterContext *src = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src");
    AVFilterContext *nul = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "nul");
    AVFilterContext *snk = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk");
    int r;
    r = avfilter_init_str(src, NULL); P("init.src=%d", r);
    r = avfilter_init_str(nul, NULL); P("init.nul=%d", r);
    r = avfilter_init_str(snk, NULL); P("init.snk=%d", r);
    P("link.0=%d", avfilter_link(src, 0, nul, 0));
    P("link.1=%d", avfilter_link(nul, 0, snk, 0));
    P("config=%d", config_links(snk));

    AVFilterLink *l0 = src->outputs[0];
    AVFilterLink *l1 = nul->outputs[0];

    /* push a frame */
    AVFrame *f = make_video_frame(100, 64, 48, AV_PIX_FMT_YUV420P, 5);
    f->duration = 1;
    P("filter_frame=%d", ff_filter_frame(l0, f));
    dump_link("l0", l0);
    P("snk.ready=%u", fffilterctx(snk)->ready);
    P("nul.ready=%u", fffilterctx(nul)->ready);

    /* activate the null filter: consumes l0, forwards to l1 */
    P("activate.nul=%d", ff_filter_activate(nul));
    dump_link("l0", l0);
    dump_link("l1", l1);
    P("snk.ready=%u", fffilterctx(snk)->ready);

    /* activate the sink: consumes l1 */
    P("activate.snk=%d", ff_filter_activate(snk));
    dump_link("l1", l1);
    P("snk.ready=%u", fffilterctx(snk)->ready);
    P("activate.snk2=%d", ff_filter_activate(snk));

    /* inlink API on an empty link */
    AVFrame *out = NULL;
    P("consume.empty=%d", ff_inlink_consume_frame(l1, &out));
    P("out.null=%s", out ? "nonnull" : "NULL");
    P("check_avail.empty=%d", ff_inlink_check_available_frame(l1));
    P("queued_frames.empty=%zu", ff_inlink_queued_frames(l1));

    /* check_frame_params */
    AVFrame *probe = make_video_frame(0, 64, 48, AV_PIX_FMT_YUV420P, 0);
    P("check_params.ok=%d", ff_inlink_check_frame_params(l0, probe, 0));
    probe->format = AV_PIX_FMT_YUV444P;
    P("check_params.fmt=%d", ff_inlink_check_frame_params(l0, probe, 0));
    P("check_params.fmt.dyn=%d", ff_inlink_check_frame_params(l0, probe,
                                                              FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT));
    probe->format = AV_PIX_FMT_YUV420P;
    probe->width = 32;
    P("check_params.w=%d", ff_inlink_check_frame_params(l0, probe, 0));
    P("check_params.w.dyn=%d", ff_inlink_check_frame_params(l0, probe,
                                                            FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE));
    probe->width = 64;

    /* ff_filter_frame with a wrong format is rejected */
    AVFrame *bad = make_video_frame(101, 64, 48, AV_PIX_FMT_YUV444P, 6);
    P("filter_frame.badfmt=%d", ff_filter_frame(l0, bad));
    dump_link("l0", l0);

    /* dynamic-format filter accepts it (separate chain) */
    AVFilterGraph *gd = graph_alloc();
    AVFilterContext *dsrc = avfilter_graph_alloc_filter(gd, &vsrc_filter.p, "dsrc");
    AVFilterContext *dnul = avfilter_graph_alloc_filter(gd, &vnull_filter.p, "dnul");
    AVFilterContext *dyn = avfilter_graph_alloc_filter(gd, &vnull_filter.p, "dyn");
    AVFilterContext *dsnk = avfilter_graph_alloc_filter(gd, &vsink_filter.p, "dsnk");
    r = avfilter_init_str(dsrc, NULL); P("init.dsrc=%d", r);
    r = avfilter_init_str(dnul, NULL); P("init.dnul=%d", r);
    r = avfilter_init_str(dyn, NULL); P("init.dyn=%d", r);
    r = avfilter_init_str(dsnk, NULL); P("init.dsnk=%d", r);
    vnull_filter.flags_internal = FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT;
    P("link.d.0=%d", avfilter_link(dsrc, 0, dnul, 0));
    P("link.d.1=%d", avfilter_link(dnul, 0, dyn, 0));
    P("link.d.2=%d", avfilter_link(dyn, 0, dsnk, 0));
    P("config.d=%d", config_links(dsnk));
    AVFrame *dynf = make_video_frame(102, 64, 48, AV_PIX_FMT_YUV444P, 7);
    P("filter_frame.dyn=%d", ff_filter_frame(dnul->outputs[0], dynf));
    dump_link("dl1", dnul->outputs[0]);
    P("activate.dyn=%d", ff_filter_activate(dyn));
    P("activate.dsnk=%d", ff_filter_activate(dsnk));
    vnull_filter.flags_internal = 0;

    /* make_frame_writable: shared (read-only) buffer is copied */
    AVFrame *shared = make_video_frame(200, 64, 48, AV_PIX_FMT_YUV420P, 11);
    AVFrame *ref = av_frame_alloc();
    av_frame_ref(ref, shared);
    P("writable.shared=%d", av_frame_is_writable(ref));
    P("make_writable=%d", ff_inlink_make_frame_writable(l0, &ref));
    P("writable.after=%d", av_frame_is_writable(ref));
    dump_frame("rw", ref);
    print_video_pixels("rw", ref);
    /* mutate the copy; the original must be untouched */
    memset(ref->data[0], 0xee, ref->linesize[0] * 16);
    printf("orig.p0=");
    for (int x = 0; x < 64; x++)
        printf("%02x", shared->data[0][x]);
    P("");
    av_frame_free(&ref);
    av_frame_free(&shared);

    /* make_frame_writable on a writable frame is a no-op */
    AVFrame *wr = make_video_frame(201, 64, 48, AV_PIX_FMT_YUV420P, 12);
    P("writable.wr=%d", av_frame_is_writable(wr));
    AVFrame *wr2 = wr;
    P("make_writable.wr=%d", ff_inlink_make_frame_writable(l0, &wr2));
    P("same=%d", wr2 == wr);
    av_frame_free(&wr);

    /* make_frame_writable with a format mismatch falls back to av_frame_make_writable */
    AVFrame *mm = make_video_frame(202, 64, 48, AV_PIX_FMT_YUV444P, 13);
    AVFrame *mmref = av_frame_alloc();
    av_frame_ref(mmref, mm);
    P("make_writable.mm=%d", ff_inlink_make_frame_writable(l0, &mmref));
    P("writable.mm.after=%d", av_frame_is_writable(mmref));
    dump_frame("mm", mmref);
    print_video_pixels("mm", mmref);
    av_frame_free(&mmref);
    av_frame_free(&mm);

    /* make_frame_writable on an unknown media type */
    AVFilterContext *u0 = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "u0");
    AVFilterContext *u1 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "u1");
    r = avfilter_init_str(u0, NULL); P("init.u0=%d", r);
    r = avfilter_init_str(u1, NULL); P("init.u1=%d", r);
    P("link.u=%d", avfilter_link(u0, 0, u1, 0));
    P("config.u=%d", config_links(u1));
    AVFilterLink *ul = u0->outputs[0];
    ul->type = AVMEDIA_TYPE_DATA;
    AVFrame *uf = make_video_frame(203, 64, 48, AV_PIX_FMT_YUV420P, 14);
    AVFrame *uref = av_frame_alloc();
    av_frame_ref(uref, uf);
    P("make_writable.unk=%d", ff_inlink_make_frame_writable(ul, &uref));
    av_frame_free(&uref);
    av_frame_free(&uf);

    av_frame_free(&probe);
    avfilter_free(src); avfilter_free(nul); avfilter_free(snk);
    avfilter_graph_free(&gd);
    avfilter_free(u0); avfilter_free(u1);
    avfilter_graph_free(&graph);
}

/* ---------------- section STATUS ---------------- */
static void test_status(void)
{
    SEC("STATUS");
    AVFilterGraph *graph = graph_alloc();
    AVFilterContext *src = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src");
    AVFilterContext *nul = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "nul");
    AVFilterContext *snk = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk");
    int r;
    r = avfilter_init_str(src, NULL); P("init.src=%d", r);
    r = avfilter_init_str(nul, NULL); P("init.nul=%d", r);
    r = avfilter_init_str(snk, NULL); P("init.snk=%d", r);
    P("link.0=%d", avfilter_link(src, 0, nul, 0));
    P("link.1=%d", avfilter_link(nul, 0, snk, 0));
    P("config=%d", config_links(snk));

    AVFilterLink *l0 = src->outputs[0];
    AVFilterLink *l1 = nul->outputs[0];

    /* set input status on l0 */
    ff_avfilter_link_set_in_status(l0, AVERROR_EOF, 1000);
    dump_link("l0", l0);
    P("snk.ready=%u", fffilterctx(snk)->ready);
    P("nul.ready=%u", fffilterctx(nul)->ready);
    P("outlink_status=%d", ff_outlink_get_status(l0));

    /* acknowledge */
    int rstatus = 123;
    int64_t rpts = -123;
    P("ack=%d", ff_inlink_acknowledge_status(l0, &rstatus, &rpts));
    P("ack.status=%d", rstatus);
    P("ack.pts=%" PRId64, rpts);
    dump_link("l0", l0);

    /* request_frame on a link with status_out set */
    P("request_frame=%d", ff_request_frame(l0));

    /* consume with status */
    AVFrame *out = NULL;
    P("consume.status=%d", ff_inlink_consume_frame(l0, &out));
    P("out.null=%s", out ? "nonnull" : "NULL");

    /* inlink_set_status drains the fifo (fresh link) */
    AVFilterGraph *g2 = graph_alloc();
    AVFilterContext *s2 = avfilter_graph_alloc_filter(g2, &vsrc_filter.p, "s2");
    AVFilterContext *n2 = avfilter_graph_alloc_filter(g2, &vnull_filter.p, "n2");
    AVFilterContext *snk2 = avfilter_graph_alloc_filter(g2, &vsink_filter.p, "snk2");
    r = avfilter_init_str(s2, NULL); P("init.s2=%d", r);
    r = avfilter_init_str(n2, NULL); P("init.n2=%d", r);
    r = avfilter_init_str(snk2, NULL); P("init.snk2=%d", r);
    P("link.2=%d", avfilter_link(s2, 0, n2, 0));
    P("link.2b=%d", avfilter_link(n2, 0, snk2, 0));
    P("config.2=%d", config_links(snk2));
    AVFilterLink *m0 = s2->outputs[0];
    AVFrame *f = make_video_frame(1, 64, 48, AV_PIX_FMT_YUV420P, 1);
    P("filter_frame=%d", ff_filter_frame(m0, f));
    P("queued.before=%zu", ff_inlink_queued_frames(m0));
    ff_inlink_set_status(m0, AVERROR_EOF);
    P("queued.after=%zu", ff_inlink_queued_frames(m0));
    dump_link("m0", m0);
    P("outlink_status2=%d", ff_outlink_get_status(m0));

    /* acknowledge on a fresh link */
    AVFilterGraph *g3 = graph_alloc();
    AVFilterContext *a3 = avfilter_graph_alloc_filter(g3, &vsrc_filter.p, "a3");
    AVFilterContext *b3 = avfilter_graph_alloc_filter(g3, &vnull_filter.p, "b3");
    AVFilterContext *sink2 = avfilter_graph_alloc_filter(g3, &vsink_filter.p, "sink2");
    r = avfilter_init_str(a3, NULL); P("init.a3=%d", r);
    r = avfilter_init_str(b3, NULL); P("init.b3=%d", r);
    r = avfilter_init_str(sink2, NULL); P("init.sink2=%d", r);
    P("link.3=%d", avfilter_link(a3, 0, b3, 0));
    P("link.sink2=%d", avfilter_link(b3, 0, sink2, 0));
    P("config.3=%d", config_links(sink2));
    AVFilterLink *n0 = a3->outputs[0];
    int st = 0;
    int64_t pts = 0;
    P("ack.none=%d", ff_inlink_acknowledge_status(n0, &st, &pts));
    P("ack.none.status=%d", st);
    ff_avfilter_link_set_in_status(n0, AVERROR_EOF, 500);
    P("ack.eof=%d", ff_inlink_acknowledge_status(n0, &st, &pts));
    P("ack.eof.status=%d", st);
    P("ack.eof.pts=%" PRId64, pts);
    P("ack.eof2=%d", ff_inlink_acknowledge_status(n0, &st, &pts));
    P("ack.eof2.status=%d", st);

    /* forward_status_change: activate b3 with input status_in set */
    P("activate.b3=%d", ff_filter_activate(b3));
    dump_link("n0", n0);
    P("b3.out.status_in=%d", ff_link_internal(b3->outputs[0])->status_in);
    P("b3.out.status_out=%d", ff_link_internal(b3->outputs[0])->status_out);

    /* filter_activate_default: all outputs EOF -> set all inputs EOF */
    ff_avfilter_link_set_in_status(b3->outputs[0], AVERROR_EOF, 600);
    P("activate.b3.2=%d", ff_filter_activate(b3));
    P("b3.in.status_in=%d", ff_link_internal(b3->inputs[0])->status_in);
    P("b3.in.status_out=%d", ff_link_internal(b3->inputs[0])->status_out);

    /* ff_inlink_request_frame / ff_outlink_frame_wanted */
    AVFilterGraph *g4 = graph_alloc();
    AVFilterContext *r0 = avfilter_graph_alloc_filter(g4, &vsrc_filter.p, "r0");
    AVFilterContext *r1 = avfilter_graph_alloc_filter(g4, &req_filter.p, "r1");
    AVFilterContext *snk4 = avfilter_graph_alloc_filter(g4, &vsink_filter.p, "snk4");
    r = avfilter_init_str(r0, NULL); P("init.r0=%d", r);
    r = avfilter_init_str(r1, NULL); P("init.r1=%d", r);
    r = avfilter_init_str(snk4, NULL); P("init.snk4=%d", r);
    P("link.r=%d", avfilter_link(r0, 0, r1, 0));
    P("link.r2=%d", avfilter_link(r1, 0, snk4, 0));
    P("config.r=%d", config_links(snk4));
    AVFilterLink *rl = r1->outputs[0];
    P("wanted.before=%d", ff_outlink_frame_wanted(rl));
    ff_inlink_request_frame(rl);
    P("wanted.after=%d", ff_outlink_frame_wanted(rl));
    P("r0.ready=%u", fffilterctx(r0)->ready);
    P("activate.r1=%d", ff_filter_activate(r1));
    P("wanted.after2=%d", ff_outlink_frame_wanted(rl));

    /* ff_inoutlink_check_flow */
    P("flow.none=%d", ff_inoutlink_check_flow(rl, rl));
    AVFrame *ff = make_video_frame(1, 64, 48, AV_PIX_FMT_YUV420P, 1);
    ff_filter_frame(rl, ff);
    P("flow.frame=%d", ff_inoutlink_check_flow(rl, rl));

    avfilter_free(src); avfilter_free(nul); avfilter_free(snk);
    avfilter_graph_free(&g2);
    avfilter_graph_free(&g3);
    avfilter_graph_free(&g4);
    avfilter_graph_free(&graph);
}

/* ---------------- section AUDIO ---------------- */
static void test_audio(void)
{
    SEC("AUDIO");
    AVFilterGraph *graph = graph_alloc();
    AVFilterContext *src = avfilter_graph_alloc_filter(graph, &asrc_filter.p, "src");
    AVFilterContext *nul = avfilter_graph_alloc_filter(graph, &anull_filter.p, "nul");
    AVFilterContext *snk = avfilter_graph_alloc_filter(graph, &asink_filter.p, "snk");
    int r;
    r = avfilter_init_str(src, NULL); P("init.src=%d", r);
    r = avfilter_init_str(nul, NULL); P("init.nul=%d", r);
    r = avfilter_init_str(snk, NULL); P("init.snk=%d", r);
    P("link.0=%d", avfilter_link(src, 0, nul, 0));
    P("link.1=%d", avfilter_link(nul, 0, snk, 0));
    P("config=%d", config_links(snk));

    AVFilterLink *l0 = src->outputs[0];
    AVFilterLink *l1 = nul->outputs[0];

    /* three 4-sample frames */
    for (int i = 0; i < 3; i++) {
        AVFrame *f = make_audio_frame(i * 4, 4, AV_SAMPLE_FMT_S16, 2, i);
        P("filter_frame%d=%d", i, ff_filter_frame(l0, f));
    }
    dump_link("l0", l0);
    P("queued_samples=%d", ff_inlink_queued_samples(l0));
    P("check_avail.8=%d", ff_inlink_check_available_samples(l0, 8));
    P("check_avail.13=%d", ff_inlink_check_available_samples(l0, 13));

    /* merge 8 samples */
    AVFrame *out = NULL;
    P("consume_samples.8.8=%d", ff_inlink_consume_samples(l0, 8, 8, &out));
    dump_frame("m8", out);
    print_audio_samples("m8", out);
    av_frame_free(&out);
    dump_link("l0", l0);

    /* consume the remaining 4 */
    P("consume_samples.4.4=%d", ff_inlink_consume_samples(l0, 4, 4, &out));
    dump_frame("m4", out);
    print_audio_samples("m4", out);
    av_frame_free(&out);
    P("consume_samples.1.1=%d", ff_inlink_consume_samples(l0, 1, 1, &out));
    P("out.null=%s", out ? "nonnull" : "NULL");

    /* skip-samples path: push a 10-sample frame, consume 4 */
    AVFrame *big = make_audio_frame(100, 10, AV_SAMPLE_FMT_S16, 2, 9);
    P("filter_frame.big=%d", ff_filter_frame(l0, big));
    P("consume_samples.4.4b=%d", ff_inlink_consume_samples(l0, 4, 4, &out));
    dump_frame("s4", out);
    print_audio_samples("s4", out);
    av_frame_free(&out);
    dump_link("l0", l0);
    /* the front frame now has 6 samples and an adjusted pts */
    const AVFrame *front = ff_inlink_peek_frame(l0, 0);
    P("front.pts=%" PRId64, front->pts);
    P("front.nb_samples=%d", front->nb_samples);
    P("front.linesize0=%d", front->linesize[0]);
    /* consume the rest */
    P("consume_samples.6.6=%d", ff_inlink_consume_samples(l0, 6, 6, &out));
    dump_frame("s6", out);
    print_audio_samples("s6", out);
    av_frame_free(&out);

    /* min_samples/max_samples on the link (filter_frame_to_filter path) */
    AVFilterGraph *g2 = graph_alloc();
    AVFilterContext *a0 = avfilter_graph_alloc_filter(g2, &asrc_filter.p, "a0");
    AVFilterContext *a1 = avfilter_graph_alloc_filter(g2, &anull_filter.p, "a1");
    AVFilterContext *a2 = avfilter_graph_alloc_filter(g2, &asink_filter.p, "a2");
    r = avfilter_init_str(a0, NULL); P("init.a0=%d", r);
    r = avfilter_init_str(a1, NULL); P("init.a1=%d", r);
    r = avfilter_init_str(a2, NULL); P("init.a2=%d", r);
    P("link.a.0=%d", avfilter_link(a0, 0, a1, 0));
    P("link.a.1=%d", avfilter_link(a1, 0, a2, 0));
    P("config.a=%d", config_links(a2));
    /* a1's input link wants 8-sample chunks */
    ff_filter_link(a1->inputs[0])->min_samples = 8;
    ff_filter_link(a1->inputs[0])->max_samples = 8;
    for (int i = 0; i < 3; i++) {
        AVFrame *f = make_audio_frame(i * 4, 4, AV_SAMPLE_FMT_S16, 2, i + 20);
        ff_filter_frame(a0->outputs[0], f);
    }
    P("activate.a1=%d", ff_filter_activate(a1));
    dump_link("a0out", a0->outputs[0]);
    P("a2.ready=%u", fffilterctx(a2)->ready);
    P("activate.a1.2=%d", ff_filter_activate(a1));
    P("activate.a2=%d", ff_filter_activate(a2));
    P("activate.a2.2=%d", ff_filter_activate(a2));

    /* planar audio */
    AVFilterGraph *g3 = graph_alloc();
    AVFilterContext *p0 = avfilter_graph_alloc_filter(g3, &asrcp_filter.p, "p0");
    AVFilterContext *p1 = avfilter_graph_alloc_filter(g3, &anull_filter.p, "p1");
    AVFilterContext *psnk = avfilter_graph_alloc_filter(g3, &asink_filter.p, "psnk");
    r = avfilter_init_str(p0, NULL); P("init.p0=%d", r);
    r = avfilter_init_str(p1, NULL); P("init.p1=%d", r);
    r = avfilter_init_str(psnk, NULL); P("init.psnk=%d", r);
    P("link.p=%d", avfilter_link(p0, 0, p1, 0));
    P("link.p2=%d", avfilter_link(p1, 0, psnk, 0));
    P("config.p=%d", config_links(psnk));
    for (int i = 0; i < 2; i++) {
        AVFrame *f = make_audio_frame(i * 4, 4, AV_SAMPLE_FMT_S16P, 2, i + 40);
        ff_filter_frame(p0->outputs[0], f);
    }
    AVFrame *pout = NULL;
    P("consume.p=%d", ff_inlink_consume_samples(p1->inputs[0], 8, 8, &pout));
    dump_frame("p8", pout);
    print_audio_samples("p8", pout);
    av_frame_free(&pout);

    avfilter_free(src); avfilter_free(nul); avfilter_free(snk);
    avfilter_graph_free(&g2);
    avfilter_graph_free(&g3);
    avfilter_graph_free(&graph);
}

/* ---------------- section OPTS ---------------- */
static void test_opts(void)
{
    SEC("OPTS");
    AVFilterGraph *graph = graph_alloc();
    int r;

    /* avfilter_init_str with generic options */
    AVFilterContext *c = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "c");
    P("init.opts=%d", avfilter_init_str(c, "thread_type=slice:threads=2:extra_hw_frames=3"));
    dump_ctx("c", c);

    /* invalid option name */
    AVFilterContext *c2 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "c2");
    P("init.bogus=%d", avfilter_init_str(c2, "bogus=1"));

    /* invalid value */
    AVFilterContext *c3 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "c3");
    P("init.badval=%d", avfilter_init_str(c3, "threads=abc"));

    /* invalid thread_type */
    AVFilterContext *c4 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "c4");
    P("init.badtt=%d", avfilter_init_str(c4, "thread_type=bogus"));

    /* NULL and empty args */
    AVFilterContext *c5 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "c5");
    P("init.null=%d", avfilter_init_str(c5, NULL));
    AVFilterContext *c6 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "c6");
    P("init.empty=%d", avfilter_init_str(c6, ""));

    /* double init */
    P("init.double=%d", avfilter_init_str(c, NULL));

    /* enable option on a timeline filter */
    AVFilterContext *tl = avfilter_graph_alloc_filter(graph, &tl_filter.p, "tl");
    P("init.tl=%d", avfilter_init_str(tl, "enable=eq(n\\,1)"));
    dump_ctx("tl", tl);

    /* enable on a non-timeline filter */
    AVFilterContext *ntl = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "ntl");
    P("init.ntl=%d", avfilter_init_str(ntl, "enable=eq(n\\,1)"));

    /* private options */
    AVFilterContext *pv = avfilter_graph_alloc_filter(graph, &priv_filter.p, "pv");
    P("init.pv=%d", avfilter_init_str(pv, "priv_int=42:priv_str=hello"));
    PrivData *pd = pv->priv;
    P("pv.int=%d", pd->priv_int);
    P("pv.str=%s", pd->priv_str);
    dump_ctx("pv", pv);

    /* private option with invalid value */
    AVFilterContext *pv2 = avfilter_graph_alloc_filter(graph, &priv_filter.p, "pv2");
    P("init.pv2=%d", avfilter_init_str(pv2, "priv_int=abc"));

    /* avfilter_init_dict */
    AVFilterContext *d = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "d");
    AVDictionary *opts = NULL;
    av_dict_set(&opts, "threads", "3", 0);
    av_dict_set(&opts, "extra_hw_frames", "4", 0);
    P("init.dict=%d", avfilter_init_dict(d, &opts));
    dump_ctx("d", d);
    P("dict.left=%s", opts ? "nonnull" : "NULL");
    av_dict_free(&opts);

    /* avfilter_init_dict with an unknown option */
    AVFilterContext *d2 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "d2");
    AVDictionary *opts2 = NULL;
    av_dict_set(&opts2, "nope", "1", 0);
    P("init.dict2=%d", avfilter_init_dict(d2, &opts2));
    P("dict2.left=%s", opts2 ? "nonnull" : "NULL");
    av_dict_free(&opts2);

    /* ff_filter_opt_parse */
    AVDictionary *parsed = NULL;
    P("opt_parse.simple=%d", ff_filter_opt_parse(NULL, NULL, &parsed, "a=1:b=2"));
    P("parsed.a=%s", av_dict_get(parsed, "a", NULL, 0)->value);
    P("parsed.b=%s", av_dict_get(parsed, "b", NULL, 0)->value);
    av_dict_free(&parsed);

    parsed = NULL;
    P("opt_parse.shorthand=%d", ff_filter_opt_parse(NULL, &priv_class, &parsed, "42:hello"));
    P("parsed.priv_int=%s", av_dict_get(parsed, "priv_int", NULL, 0)->value);
    P("parsed.priv_str=%s", av_dict_get(parsed, "priv_str", NULL, 0)->value);
    av_dict_free(&parsed);

    parsed = NULL;
    P("opt_parse.nokey=%d", ff_filter_opt_parse(NULL, NULL, &parsed, "=1"));
    av_dict_free(&parsed);

    /* avfilter_process_command: ping */
    char res[256];
    memset(res, 0, sizeof(res));
    P("cmd.ping=%d", avfilter_process_command(c, "ping", NULL, res, sizeof(res), 0));
    P("ping.res=%s", res);
    P("cmd.ping.null=%d", avfilter_process_command(c, "ping", NULL, NULL, 0, 0));

    /* avfilter_process_command: enable */
    P("cmd.enable=%d", avfilter_process_command(tl, "enable", "gte(t,2)", NULL, 0, 0));
    P("tl.enable_str=%s", tl->enable_str);
    P("cmd.enable.bad=%d", avfilter_process_command(tl, "enable", "eq(", NULL, 0, 0));
    P("cmd.enable.ntl=%d", avfilter_process_command(ntl, "enable", "eq(n\\,1)", NULL, 0, 0));

    /* avfilter_process_command: unknown */
    P("cmd.unknown=%d", avfilter_process_command(c, "unknown", NULL, NULL, 0, 0));

    /* ff_filter_process_command */
    P("fpc.noPriv=%d", ff_filter_process_command(c, "threads", "1", NULL, 0, 0));
    P("fpc.priv=%d", ff_filter_process_command(pv, "priv_int", "9", NULL, 0, 0));
    P("pv.int2=%d", ((PrivData *)pv->priv)->priv_int);
    P("fpc.priv.bad=%d", ff_filter_process_command(pv, "nope", "9", NULL, 0, 0));
    P("fpc.priv.ro=%d", ff_filter_process_command(pv, "priv_str", "x", NULL, 0, 0));
    P("pv.str2=%s", ((PrivData *)pv->priv)->priv_str);
    P("fpc.priv.rt=%d", ff_filter_process_command(pv, "priv_rt", "55", NULL, 0, 0));
    P("pv.rt=%d", ((PrivData *)pv->priv)->priv_rt);

    /* process_command callback on the filter */
    char eres[64];
    memset(eres, 0, sizeof(eres));
    P("cmd.echo=%d", avfilter_process_command(pv, "echo", "argval", eres, sizeof(eres), 0));
    P("echo.res=%s", eres);
    P("cmd.echo.fast=%d", avfilter_process_command(pv, "echo", "fastval", eres, sizeof(eres),
                                                  AVFILTER_CMD_FLAG_FAST));
    P("cmd.echo.unknown=%d", avfilter_process_command(pv, "nope", "", NULL, 0, 0));

    avfilter_free(c); avfilter_free(c2); avfilter_free(c3); avfilter_free(c4);
    avfilter_free(c5); avfilter_free(c6); avfilter_free(tl); avfilter_free(ntl);
    avfilter_free(pv); avfilter_free(pv2); avfilter_free(d); avfilter_free(d2);
    avfilter_graph_free(&graph);
}

/* ---------------- section TIMELINE ---------------- */
static void test_timeline(void)
{
    SEC("TIMELINE");
    AVFilterGraph *graph = graph_alloc();
    AVFilterContext *src = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src");
    AVFilterContext *tl = avfilter_graph_alloc_filter(graph, &tl_filter.p, "tl");
    AVFilterContext *snk = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk");
    int r;
    r = avfilter_init_str(src, NULL); P("init.src=%d", r);
    r = avfilter_init_str(tl, "enable=eq(n\\,1)"); P("init.tl=%d", r);
    r = avfilter_init_str(snk, NULL); P("init.snk=%d", r);
    P("link.0=%d", avfilter_link(src, 0, tl, 0));
    P("link.1=%d", avfilter_link(tl, 0, snk, 0));
    P("config=%d", config_links(snk));

    AVFilterLink *l0 = src->outputs[0];
    AVFilterLink *l1 = tl->outputs[0];

    /* frames with pts 0..4: only n==1 is enabled */
    for (int i = 0; i < 5; i++) {
        AVFrame *f = make_video_frame(i, 64, 48, AV_PIX_FMT_YUV420P, i);
        P("filter_frame%d=%d", i, ff_filter_frame(l0, f));
        P("activate.tl%d=%d", i, ff_filter_activate(tl));
        P("tl.is_disabled=%d", tl->is_disabled);
        P("activate.snk%d=%d", i, ff_filter_activate(snk));
    }
    dump_link("l0", l0);
    dump_link("l1", l1);

    /* time-based expression (separate chain) */
    AVFilterContext *src2 = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src2");
    AVFilterContext *tl2 = avfilter_graph_alloc_filter(graph, &tl_filter.p, "tl2");
    AVFilterContext *snk2 = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk2");
    r = avfilter_init_str(src2, NULL); P("init.src2=%d", r);
    r = avfilter_init_str(tl2, "enable=gte(t\\,0.08)"); P("init.tl2=%d", r);
    r = avfilter_init_str(snk2, NULL); P("init.snk2=%d", r);
    P("link.t2.0=%d", avfilter_link(src2, 0, tl2, 0));
    P("link.t2.1=%d", avfilter_link(tl2, 0, snk2, 0));
    P("config.t2=%d", config_links(snk2));
    for (int i = 0; i < 3; i++) {
        AVFrame *f = make_video_frame(i, 64, 48, AV_PIX_FMT_YUV420P, i);
        ff_filter_frame(src2->outputs[0], f);
        P("activate.tl2.%d=%d", i, ff_filter_activate(tl2));
        P("tl2.is_disabled=%d", tl2->is_disabled);
        P("activate.snk2.%d=%d", i, ff_filter_activate(snk2));
    }

    /* NOPTS frames: t is NaN, eq(n,..) still works */
    AVFilterContext *src3 = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src3");
    AVFilterContext *tl3 = avfilter_graph_alloc_filter(graph, &tl_filter.p, "tl3");
    AVFilterContext *snk3 = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk3");
    r = avfilter_init_str(src3, NULL); P("init.src3=%d", r);
    r = avfilter_init_str(tl3, "enable=eq(n\\,0)"); P("init.tl3=%d", r);
    r = avfilter_init_str(snk3, NULL); P("init.snk3=%d", r);
    P("link.t3.0=%d", avfilter_link(src3, 0, tl3, 0));
    P("link.t3.1=%d", avfilter_link(tl3, 0, snk3, 0));
    P("config.t3=%d", config_links(snk3));
    AVFrame *nopts = make_video_frame(AV_NOPTS_VALUE, 64, 48, AV_PIX_FMT_YUV420P, 3);
    ff_filter_frame(src3->outputs[0], nopts);
    P("activate.tl3=%d", ff_filter_activate(tl3));
    P("tl3.is_disabled=%d", tl3->is_disabled);

    avfilter_free(src); avfilter_free(tl); avfilter_free(snk);
    avfilter_free(src2); avfilter_free(tl2); avfilter_free(snk2);
    avfilter_free(src3); avfilter_free(tl3); avfilter_free(snk3);
    avfilter_graph_free(&graph);
}

/* ---------------- section EXEC ---------------- */
static int exec_action(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    int *sum = arg;
    P("exec.action jobnr=%d nb_jobs=%d", jobnr, nb_jobs);
    *sum += jobnr * 2;
    return jobnr * 2;
}

/* avfilter_execute_func wrapper around exec_action */
static int exec_graph(AVFilterContext *ctx, avfilter_action_func *func, void *arg,
                      int *ret, int nb_jobs)
{
    P("exec.graph nb_jobs=%d", nb_jobs);
    for (int i = 0; i < nb_jobs; i++) {
        int r = func(ctx, arg, i, nb_jobs);
        if (ret)
            ret[i] = r;
    }
    return 0;
}

static void test_exec(void)
{
    SEC("EXEC");
    AVFilterGraph *graph = graph_alloc();
    AVFilterContext *c = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "c");
    int r = avfilter_init_str(c, NULL); P("init=%d", r);
    int sum = 0;
    int ret[3] = { -1, -1, -1 };
    P("execute=%d", ff_filter_execute(c, exec_action, &sum, ret, 3));
    P("sum=%d", sum);
    P("ret=%d/%d/%d", ret[0], ret[1], ret[2]);
    int ret0[1] = { -1 };
    P("execute.nullret=%d", ff_filter_execute(c, exec_action, &sum, NULL, 2));
    P("sum2=%d", sum);
    P("execute.0jobs=%d", ff_filter_execute(c, exec_action, &sum, ret0, 0));

    /* graph.execute as thread_execute */
    AVFilterGraph *g2 = graph_alloc();
    g2->thread_type = AVFILTER_THREAD_SLICE;
    g2->execute = exec_graph;
    AVFilterContext *s = avfilter_graph_alloc_filter(g2, &vnull_filter.p, "s");
    P("g2.thread_execute=%s", fffiltergraph(g2)->thread_execute ? "set" : "NULL");
    P("init.s=%d", avfilter_init_str(s, "thread_type=slice"));
    P("s.execute=%s", fffilterctx(s)->execute ? "set" : "NULL");
    P("s.thread_type=%d", s->thread_type);

    avfilter_free(c);
    avfilter_graph_free(&g2);
    avfilter_graph_free(&graph);
}

/* ---------------- section HW ---------------- */
static void test_hw(void)
{
    SEC("HW");
    AVFilterGraph *graph = graph_alloc();
    AVFilterContext *c = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "c");
    AVFilterContext *d = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "d");
    int r;
    r = avfilter_init_str(c, NULL); P("init.c=%d", r);
    r = avfilter_init_str(d, NULL); P("init.d=%d", r);
    P("link=%d", avfilter_link(c, 0, d, 0));
    AVFilterLink *l = c->outputs[0];
    P("hw.null=%s", avfilter_link_get_hw_frames_ctx(l) ? "set" : "NULL");

    /* craft an AVHWFramesContext with initial_pool_size */
    AVBufferRef *hw = av_buffer_alloc(sizeof(AVHWFramesContext));
    AVHWFramesContext *frames = (AVHWFramesContext *)hw->data;
    memset(frames, 0, sizeof(*frames));
    frames->initial_pool_size = 5;
    ff_filter_link(l)->hw_frames_ctx = av_buffer_ref(hw);
    P("hw.set=%s", avfilter_link_get_hw_frames_ctx(l) ? "set" : "NULL");

    c->extra_hw_frames = -1;
    P("init_hw.default=%d", ff_filter_init_hw_frames(c, l, 10));
    P("pool.default=%d", frames->initial_pool_size);
    c->extra_hw_frames = 3;
    P("init_hw.extra=%d", ff_filter_init_hw_frames(c, l, 10));
    P("pool.extra=%d", frames->initial_pool_size);
    frames->initial_pool_size = 0;
    P("init_hw.dyn=%d", ff_filter_init_hw_frames(c, l, 10));
    P("pool.dyn=%d", frames->initial_pool_size);

    av_buffer_unref(&hw);
    avfilter_free(c);
    avfilter_free(d);
    avfilter_graph_free(&graph);
}

/* ---------------- section INSERT ---------------- */
static void test_insert(void)
{
    SEC("INSERT");
    AVFilterGraph *graph = graph_alloc();
    AVFilterContext *src = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src");
    AVFilterContext *n1 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "n1");
    AVFilterContext *n2 = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "n2");
    AVFilterContext *snk = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk");
    int r;
    r = avfilter_init_str(src, NULL); P("init.src=%d", r);
    r = avfilter_init_str(n1, NULL); P("init.n1=%d", r);
    r = avfilter_init_str(n2, NULL); P("init.n2=%d", r);
    r = avfilter_init_str(snk, NULL); P("init.snk=%d", r);
    P("link.0=%d", avfilter_link(src, 0, n1, 0));
    P("link.1=%d", avfilter_link(n1, 0, snk, 0));
    /* preserve some negotiated format info on the link */
    AVFilterLink *l = n1->outputs[0];
    AVFilterFormats *fmts = av_mallocz(sizeof(*fmts));
    fmts->formats = av_mallocz(2 * sizeof(int));
    fmts->formats[0] = AV_PIX_FMT_YUV420P;
    fmts->formats[1] = AV_PIX_FMT_NONE;
    fmts->nb_formats = 2;
    fmts->refcount = 1;
    fmts->refs = av_mallocz(sizeof(*fmts->refs));
    fmts->refs[0] = &l->outcfg.formats;
    l->outcfg.formats = fmts;

    P("insert=%d", avfilter_insert_filter(l, n2, 0, 0));
    dump_link("l", l);
    P("n1.out.dst=%s", n1->outputs[0]->dst->filter->name);
    P("n2.in.src=%s", n2->inputs[0]->src->filter->name);
    P("n2.out.dst=%s", n2->outputs[0]->dst->filter->name);
    P("snk.in.src=%s", snk->inputs[0]->src->filter->name);
    P("l.same=%d", n1->outputs[0] == l);
    P("n2.in.same=%d", n2->inputs[0] == l);
    P("outcfg.preserved=%s", n2->outputs[0]->outcfg.formats ? "set" : "NULL");
    P("l.outcfg.formats=%s", l->outcfg.formats ? "set" : "NULL");
    if (n2->outputs[0]->outcfg.formats) {
        P("preserved.fmt0=%d", n2->outputs[0]->outcfg.formats->formats[0]);
        P("preserved.nb=%d", n2->outputs[0]->outcfg.formats->nb_formats);
    }

    /* insert a 2-input filter on its second input pad (fresh chain) */
    AVFilterGraph *g2 = graph_alloc();
    AVFilterContext *t0 = avfilter_graph_alloc_filter(g2, &vsrc_filter.p, "t0");
    AVFilterContext *t1 = avfilter_graph_alloc_filter(g2, &two_in_filter.p, "t1");
    AVFilterContext *t2 = avfilter_graph_alloc_filter(g2, &vsink_filter.p, "t2");
    r = avfilter_init_str(t0, NULL); P("init.t0=%d", r);
    r = avfilter_init_str(t1, NULL); P("init.t1=%d", r);
    r = avfilter_init_str(t2, NULL); P("init.t2=%d", r);
    P("link.t0=%d", avfilter_link(t0, 0, t2, 0));
    P("insert.two=%d", avfilter_insert_filter(t0->outputs[0], t1, 1, 0));
    P("t0.out.dst=%s", t0->outputs[0]->dst->filter->name);
    P("t0.out.dstpad=%d", (int)(t0->outputs[0]->dstpad - t0->outputs[0]->dst->input_pads));
    P("t1.in1.src=%s", t1->inputs[1]->src->filter->name);
    P("t1.in0.src=%s", t1->inputs[0] ? (t1->inputs[0]->src ? t1->inputs[0]->src->filter->name : "NULL") : "NULL");
    P("t1.out.dst=%s", t1->outputs[0]->dst->filter->name);

    avfilter_free(src); avfilter_free(n1); avfilter_free(n2);
    avfilter_free(snk);
    avfilter_graph_free(&g2);
    avfilter_graph_free(&graph);
}

/* ---------------- section FREE ---------------- */
static void test_free(void)
{
    SEC("FREE");
    AVFilterGraph *graph = graph_alloc();
    AVFilterContext *src = avfilter_graph_alloc_filter(graph, &vsrc_filter.p, "src");
    AVFilterContext *nul = avfilter_graph_alloc_filter(graph, &vnull_filter.p, "nul");
    AVFilterContext *snk = avfilter_graph_alloc_filter(graph, &vsink_filter.p, "snk");
    int r;
    r = avfilter_init_str(src, NULL); P("init.src=%d", r);
    r = avfilter_init_str(nul, NULL); P("init.nul=%d", r);
    r = avfilter_init_str(snk, NULL); P("init.snk=%d", r);
    P("link.0=%d", avfilter_link(src, 0, nul, 0));
    P("link.1=%d", avfilter_link(nul, 0, snk, 0));
    P("config=%d", config_links(snk));

    /* command queue: build one and pop via avfilter_free */
    AVFilterCommand *cmd = av_mallocz(sizeof(*cmd));
    cmd->time = 1.5;
    cmd->command = av_strdup("ping");
    cmd->arg = av_strdup("x");
    cmd->flags = 0;
    cmd->next = NULL;
    fffilterctx(snk)->command_queue = cmd;

    avfilter_free(src);
    P("nb_filters.1=%u", graph->nb_filters);
    avfilter_free(nul);
    P("nb_filters.2=%u", graph->nb_filters);
    avfilter_free(snk);
    P("nb_filters.3=%u", graph->nb_filters);
    avfilter_graph_free(&graph);
    P("graph=%s", graph ? "nonnull" : "NULL");

    /* ff_filter_graph_remove_filter directly */
    AVFilterGraph *g2 = graph_alloc();
    AVFilterContext *a = avfilter_graph_alloc_filter(g2, &vnull_filter.p, "a");
    AVFilterContext *b = avfilter_graph_alloc_filter(g2, &vnull_filter.p, "b");
    AVFilterContext *c = avfilter_graph_alloc_filter(g2, &vnull_filter.p, "c");
    P("nb_filters.g2=%u", g2->nb_filters);
    ff_filter_graph_remove_filter(g2, b);
    P("nb_filters.rm=%u", g2->nb_filters);
    P("b.graph=%s", b->graph ? "set" : "NULL");
    P("a.graph=%s", a->graph ? "set" : "NULL");
    P("c.graph=%s", c->graph ? "set" : "NULL");
    ff_filter_graph_remove_filter(g2, a);
    ff_filter_graph_remove_filter(g2, c);
    P("nb_filters.rm2=%u", g2->nb_filters);
    /* removing again is a no-op */
    ff_filter_graph_remove_filter(g2, b);
    P("nb_filters.rm3=%u", g2->nb_filters);
    avfilter_free(a);
    avfilter_free(b);
    avfilter_free(c);
    avfilter_graph_free(&g2);
}

int main(void)
{
    av_log_set_level(AV_LOG_DEBUG);
    av_log_set_callback(log_cb);
    init_filters();

    test_framequeue();
    test_alloc();
    test_link();
    test_config();
    test_buf();
    test_flow();
    test_status();
    test_audio();
    test_opts();
    test_timeline();
    test_exec();
    test_hw();
    test_insert();
    test_free();

    P("DONE");
    return 0;
}
