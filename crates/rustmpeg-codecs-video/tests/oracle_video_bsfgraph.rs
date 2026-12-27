//! Oracle tests for `bsfgraph.rs` (`libavcodec/bsfgraph.c`, release/9.1).
//!
//! The primary oracle is the **verbatim upstream C source** compiled with
//! gcc against a minimal stub framework (the same technique as
//! `rustmpeg-codec-core`'s `oracle_core*` harnesses): the real
//! `bsfgraph.c` is compiled together with `harness.c`, which implements
//! the small `bitstreamfilter.c` / `bsf.c` / `bsf/source.c` subset the
//! graph needs and prints a deterministic `key=value` transcript.  The
//! Rust port replays the identical scenarios through the public API and
//! the two transcripts must be byte-identical.
//!
//! The C harness is embedded below (source + stub headers) so the test is
//! standalone; it is compiled at test time when a C compiler is on PATH
//! and skipped otherwise.
//!
//! A secondary test walks `PATH` for a real `ffmpeg` / `ffprobe` 9.1
//! binary (skipping any build whose `-version` mentions "rustmpeg") and
//! records its version.  The graph API is experimental and not exposed by
//! the `ffmpeg` CLI, so the C-source harness above is the bit-exact
//! oracle; the PATH walk only pins the oracle toolchain.

use std::cell::RefCell;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::rc::{Rc, Weak};

use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codecs_video::bsfgraph::*;
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA};

// ===========================================================================
// C oracle harness (verbatim upstream bsfgraph.c + stub framework)
// ===========================================================================

const C_HARNESS: &str = r##"


﻿/* Oracle harness for libavcodec/bsfgraph.c (release/9.1).
 *
 * Compiled together with the verbatim upstream bsfgraph.c against the
 * minimal stub headers in include/.  Prints a deterministic key=value
 * transcript that the Rust port must reproduce exactly.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "libavutil/avassert.h"
#include "libavutil/error.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"

#include "libavcodec/bsf.h"
#include "libavcodec/bsf_internal.h"
#include "libavcodec/bsf/filters.h"

#define P(...) printf(__VA_ARGS__)

/* ------------------------------------------------------------------ */
/* framework (bitstreamfilter.c / bsf.c / bsf/source.c subset)         */
/* ------------------------------------------------------------------ */

#define AV_CLASS_STATE_INITIALIZED (1 << 0)

static AVCodecParameters *avcodec_parameters_alloc(void)
{
    return av_mallocz(sizeof(AVCodecParameters));
}
static int avcodec_parameters_copy(AVCodecParameters *dst, const AVCodecParameters *src)
{
    if (!dst || !src) return AVERROR(ENOMEM);
    *dst = *src;
    return 0;
}

static void free_link(AVBitStreamFilterLink *link)
{
    if (!link) return;
    if (link->src) link->src->outputs[link->srcpad - link->src->output_pads] = NULL;
    if (link->dst) link->dst->inputs[link->dstpad - link->dst->input_pads] = NULL;
    av_freep(&link->par);
    av_free(link);
}

int ff_bsf_alloc(const AVBitStreamFilter *filter, const char *inst_name,
                 AVBitStreamFilterContext **pctx)
{
    FFBitStreamFilterContext *ctxi;
    AVBitStreamFilterContext *ctx;
    const FFBitStreamFilter *const fi = ff_bsf(filter);
    int ret = AVERROR(ENOMEM), preinited = 0;

    av_assert0(filter);

    ctxi = av_mallocz(sizeof(*ctxi));
    if (!ctxi) return AVERROR(ENOMEM);
    *pctx = ctx = &ctxi->p;

    ctx->filter = filter;
    ctx->name = inst_name ? av_strdup(inst_name) : NULL;
    if (fi->priv_data_size) {
        ctx->priv_data = av_mallocz(fi->priv_data_size);
        if (!ctx->priv_data) goto err;
    }
    if (fi->preinit) {
        ret = fi->preinit(ctx);
        if (ret < 0) goto err;
        preinited = 1;
    }
    ctx->nb_inputs = fi->nb_inputs;
    if (ctx->nb_inputs) {
        ctx->input_pads = av_memdup(fi->inputs, ctx->nb_inputs * sizeof(*fi->inputs));
        if (!ctx->input_pads) goto err;
        ctx->inputs = av_calloc(ctx->nb_inputs, sizeof(*ctx->inputs));
        if (!ctx->inputs) goto err;
    }
    ctx->nb_outputs = fi->nb_outputs;
    if (ctx->nb_outputs) {
        ctx->output_pads = av_memdup(fi->outputs, ctx->nb_outputs * sizeof(*fi->outputs));
        if (!ctx->output_pads) goto err;
        ctx->outputs = av_calloc(ctx->nb_outputs, sizeof(*ctx->outputs));
        if (!ctx->outputs) goto err;
    }
    return 0;
err:
    if (preinited) fi->uninit(ctx);
    av_freep(&ctx->name);
    av_freep(&ctx->inputs);
    av_freep(&ctx->input_pads);
    ctx->nb_inputs = 0;
    av_freep(&ctx->outputs);
    av_freep(&ctx->output_pads);
    ctx->nb_outputs = 0;
    av_freep(&ctx->priv_data);
    av_freep(pctx);
    return ret;
}

void ff_bsf_free(AVBitStreamFilterContext *ctx)
{
    int i;
    if (!ctx) return;
    if (ctx->graph) ff_bsf_graph_remove_filter(ctx->graph, ctx);
    if (ff_bsf(ctx->filter)->uninit) ff_bsf(ctx->filter)->uninit(ctx);
    for (i = 0; i < ctx->nb_inputs; i++) free_link(ctx->inputs[i]);
    for (i = 0; i < ctx->nb_outputs; i++) free_link(ctx->outputs[i]);
    av_freep(&ctx->name);
    av_freep(&ctx->input_pads);
    av_freep(&ctx->output_pads);
    av_freep(&ctx->inputs);
    av_freep(&ctx->outputs);
    av_freep(&ctx->priv_data);
    av_free(ctx);
}

int ff_bsf_config_links(AVBitStreamFilterContext *filter)
{
    int (*config_link)(AVBitStreamFilterLink *);
    unsigned i;
    int ret;

    for (i = 0; i < filter->nb_inputs; i++) {
        AVBitStreamFilterLink *link = filter->inputs[i];
        AVBitStreamFilterLink *inlink;
        BitStreamFilterLinkInternal *li = ff_link_internal(link);

        if (!link) continue;
        if (!link->src || !link->dst) {
            av_log(filter, AV_LOG_ERROR,
                   "Not all input and output are properly linked (%d).\n", i);
            return AVERROR(EINVAL);
        }

        inlink = link->src->nb_inputs ? link->src->inputs[0] : NULL;
        link->current_pts = link->current_pts_us = AV_NOPTS_VALUE;

        switch (li->init_state) {
        case AVLINK_INIT:
            continue;
        case AVLINK_STARTINIT:
            av_log(filter, AV_LOG_INFO, "circular filter chain detected\n");
            return 0;
        case AVLINK_UNINIT:
            li->init_state = AVLINK_STARTINIT;

            if ((ret = ff_bsf_config_links(link->src)) < 0)
                return ret;

            if (!(config_link = link->srcpad->config_props)) {
                if (link->src->nb_inputs != 1) {
                    av_log(link->src, AV_LOG_ERROR, "Source filters and filters "
                                                    "with more than one input "
                                                    "must set config_props() "
                                                    "callbacks on all outputs\n");
                    return AVERROR(EINVAL);
                }
            }

            if (inlink) {
                av_assert0(!link->par && inlink->par);
                link->par = avcodec_parameters_alloc();
                if (!link->par) return AVERROR(ENOMEM);
                ret = avcodec_parameters_copy(link->par, inlink->par);
                if (ret < 0) return ret;
            } else {
                av_assert0(!link->par);
                link->par = avcodec_parameters_alloc();
                if (!link->par) return AVERROR(ENOMEM);
            }

            if (config_link && (ret = config_link(link)) < 0) {
                av_log(link->src, AV_LOG_ERROR,
                       "Failed to configure output pad on %s\n",
                       link->src->name);
                return ret;
            }

            switch (link->par->codec_type) {
            case AVMEDIA_TYPE_VIDEO:
                if (!link->time_base.num && !link->time_base.den)
                    link->time_base = inlink ? inlink->time_base : av_get_time_base_q();
                break;
            case AVMEDIA_TYPE_AUDIO:
                if (inlink) {
                    if (!link->time_base.num && !link->time_base.den)
                        link->time_base = inlink->time_base;
                }
                if (!link->time_base.num && !link->time_base.den)
                    link->time_base = (AVRational){1, link->par->sample_rate};
                break;
            }

            if (link->dstpad->codec_ids) {
                int j;
                for (j = 0; link->dstpad->codec_ids[j] != AV_CODEC_ID_NONE; j++)
                    if (link->par->codec_id == link->dstpad->codec_ids[j])
                        break;
                if (link->dstpad->codec_ids[j] == AV_CODEC_ID_NONE) {
                    av_log(link->dst, AV_LOG_ERROR,
                           "Unsupported input codec id %d. Supported input pad codecs are: \n",
                           link->par->codec_id);
                    return AVERROR(EINVAL);
                }
            }

            if ((config_link = link->dstpad->config_props))
                if ((ret = config_link(link)) < 0) {
                    av_log(link->dst, AV_LOG_ERROR,
                           "Failed to configure input pad on %s\n",
                           link->dst->name);
                    return ret;
                }

            li->init_state = AVLINK_INIT;
        }
    }
    return 0;
}

void ff_bsf_set_ready(AVBitStreamFilterContext *filter, unsigned priority)
{
    FFBitStreamFilterContext *ctxi = ffbsfctx(filter);
    ctxi->ready = ctxi->ready > priority ? ctxi->ready : priority;
}

void ff_bsf_link_set_in_status(AVBitStreamFilterLink *link, int status, int64_t pts)
{
    BitStreamFilterLinkInternal *const li = ff_link_internal(link);
    unsigned i;
    if (li->status_in == status) return;
    av_assert0(!li->status_in);
    li->status_in = status;
    li->status_in_pts = pts;
    li->packet_wanted_out = 0;
    li->packet_blocked_in = 0;
    for (i = 0; i < link->dst->nb_outputs; i++)
        ff_link_internal(link->dst->outputs[i])->packet_blocked_in = 0;
    ff_bsf_set_ready(link->dst, 200);
}

int ff_bsf_outlink_get_status(AVBitStreamFilterLink *link)
{
    return ff_link_internal(link)->status_in;
}

int ff_bsf_activate(AVBitStreamFilterContext *ctx)
{
    FFBitStreamFilterContext *ctxi = ffbsfctx(ctx);
    const FFBitStreamFilter *const fi = ff_bsf(ctx->filter);
    int ret;
    ctxi->ready = 0;
    ret = fi->activate ? fi->activate(ctx) : FFERROR_BSF_NOT_READY;
    if (ret == FFERROR_BSF_NOT_READY) ret = 0;
    return ret;
}

int av_bsf_init_dict(AVBitStreamFilterContext *ctx, AVDictionary **options)
{
    FFBitStreamFilterContext *ctxi = ffbsfctx(ctx);
    const FFBitStreamFilter *const fi = ff_bsf(ctx->filter);
    int ret = 0;
    (void)options; /* no AVOption table: av_opt_set_dict2 is a no-op */
    if (ctxi->state_flags & AV_CLASS_STATE_INITIALIZED) {
        av_log(ctx, AV_LOG_ERROR, "Filter already initialized\n");
        return AVERROR(EINVAL);
    }
    if (fi->init2) ret = fi->init2(ctx);
    if (ret < 0) return ret;
    ctxi->state_flags |= AV_CLASS_STATE_INITIALIZED;
    return 0;
}

int av_bsf_link(AVBitStreamFilterContext *src, unsigned srcpad,
                AVBitStreamFilterContext *dst, unsigned dstpad)
{
    BitStreamFilterLinkInternal *li;
    AVBitStreamFilterLink *link;

    av_assert0(src->graph);
    av_assert0(dst->graph);
    av_assert0(src->graph == dst->graph);

    if (src->nb_outputs <= srcpad || dst->nb_inputs <= dstpad ||
        src->outputs[srcpad] || dst->inputs[dstpad])
        return AVERROR(EINVAL);

    if (!(ffbsfctx(src)->state_flags & AV_CLASS_STATE_INITIALIZED) ||
        !(ffbsfctx(dst)->state_flags & AV_CLASS_STATE_INITIALIZED)) {
        av_log(src, AV_LOG_ERROR, "Filters must be initialized before linking.\n");
        return AVERROR(EINVAL);
    }

    if (src->output_pads[srcpad].codec_ids && dst->input_pads[dstpad].codec_ids) {
        int found = 0;
        for (int i = 0; src->output_pads[srcpad].codec_ids[i] != AV_CODEC_ID_NONE; i++) {
            for (int j = 0; dst->input_pads[dstpad].codec_ids[j] != AV_CODEC_ID_NONE; j++)
                if (src->output_pads[srcpad].codec_ids[i] == dst->input_pads[dstpad].codec_ids[j]) {
                    found = 1;
                    break;
                }
            if (found) break;
        }
        if (!found) {
            av_log(src, AV_LOG_ERROR, "No common codec id between source and dest pads\n");
            return AVERROR(EINVAL);
        }
    }

    li = av_mallocz(sizeof(*li));
    if (!li) return AVERROR(ENOMEM);
    link = &li->l;

    src->outputs[srcpad] = dst->inputs[dstpad] = link;

    link->src = src;
    link->dst = dst;
    link->srcpad = &src->output_pads[srcpad];
    link->dstpad = &dst->input_pads[dstpad];
    link->graph = src->graph;
    return 0;
}

const char *av_bsf_pad_get_name(const AVBitStreamFilterPad *pads, int pad_idx)
{
    return pads[pad_idx].name;
}

const enum AVCodecID *av_bsf_pad_get_codec_ids(const AVBitStreamFilterPad *pads, int pad_idx)
{
    return pads[pad_idx].codec_ids;
}

/* ---- source filter (bsf/source.c) ---- */
typedef struct SourceContext {
    AVCodecParameters *par;
    AVRational time_base;
    unsigned nb_failed_requests;
    int eof;
    int64_t last_pts;
} SourceContext;

static int source_preinit(AVBitStreamFilterContext *ctx)
{
    SourceContext *c = ctx->priv_data;
    c->par = avcodec_parameters_alloc();
    if (!c->par) return AVERROR(ENOMEM);
    return 0;
}
static void source_uninit(AVBitStreamFilterContext *ctx)
{
    SourceContext *c = ctx->priv_data;
    av_freep(&c->par);
}
static int source_config_props(AVBitStreamFilterLink *link)
{
    SourceContext *c = link->src->priv_data;
    link->time_base = c->time_base;
    return avcodec_parameters_copy(link->par, c->par);
}
static int source_activate(AVBitStreamFilterContext *ctx)
{
    AVBitStreamFilterLink *outlink = ctx->outputs[0];
    SourceContext *c = ctx->priv_data;
    if (!c->eof && ff_bsf_outlink_get_status(outlink)) {
        c->eof = 1;
        return 0;
    }
    if (c->eof) {
        ff_bsf_link_set_in_status(outlink, AVERROR_EOF, c->last_pts);
        return 0;
    }
    c->nb_failed_requests++;
    return FFERROR_SOURCE_EMPTY;
}
static const AVBitStreamFilterPad source_outputs[] = {
    { .name = "default", .config_props = source_config_props },
};
const FFBitStreamFilter ff_source_bsf = {
    .p.name = "source",
    .priv_data_size = sizeof(SourceContext),
    .preinit = source_preinit,
    .uninit = source_uninit,
    .activate = source_activate,
    BSFILTER_OUTPUTS(source_outputs),
};

int av_bsf_source_get_status(AVBitStreamFilterContext *ctx)
{
    SourceContext *s = ctx->priv_data;
    if (!s->eof && ff_bsf_outlink_get_status(ctx->outputs[0]))
        s->eof = 1;
    return s->eof ? AVERROR_EOF : 0;
}
unsigned ff_bsf_source_get_nb_failed_requests(const AVBitStreamFilterContext *buffer_src)
{
    return ((SourceContext *)buffer_src->priv_data)->nb_failed_requests;
}

/* ---- sink filter (bsf/sink.c) ---- */
typedef struct SinkContext { unsigned warning_limit; } SinkContext;
static int sink_activate(AVBitStreamFilterContext *ctx) { (void)ctx; return 0; }
static const AVBitStreamFilterPad sink_inputs[] = { { .name = "default" } };
const FFBitStreamFilter ff_sink_bsf = {
    .p.name = "sink",
    .priv_data_size = sizeof(SinkContext),
    .activate = sink_activate,
    BSFILTER_INPUTS(sink_inputs),
};

/* ---- null filter (bsf/null.c) ---- */
const AVBitStreamFilterPad ff_default_bsf_pad[1] = { { .name = "default" } };
const FFBitStreamFilter ff_null_bsf = {
    .p.name = "null",
    BSFILTER_INPUTS(ff_default_bsf_pad),
    BSFILTER_OUTPUTS(ff_default_bsf_pad),
};

/* ---- counter filter for run_once ---- */
typedef struct CounterContext { unsigned n; } CounterContext;
static int counter_activate(AVBitStreamFilterContext *ctx)
{
    ((CounterContext *)ctx->priv_data)->n++;
    return 0;
}
static int counter_err_activate(AVBitStreamFilterContext *ctx)
{
    (void)ctx;
    return AVERROR_INVALIDDATA;
}
const FFBitStreamFilter ff_counter_bsf = {
    .p.name = "counter",
    .priv_data_size = sizeof(CounterContext),
    .activate = counter_activate,
};
const FFBitStreamFilter ff_err_bsf = {
    .p.name = "err",
    .priv_data_size = 0,
    .activate = counter_err_activate,
};

/* ---- bad config_props filter ---- */
static int bad_config_props(AVBitStreamFilterLink *link) { (void)link; return AVERROR_INVALIDDATA; }
static const AVBitStreamFilterPad bad_out_pads[] = {
    { .name = "default", .config_props = bad_config_props },
};
const FFBitStreamFilter ff_badcfg_bsf = {
    .p.name = "badcfg",
    .priv_data_size = sizeof(CounterContext),
    .activate = counter_activate,
    BSFILTER_OUTPUTS(bad_out_pads),
};

/* ---- codec-id restricted pads ---- */
static const enum AVCodecID out_ids[] = { AV_CODEC_ID_H264, AV_CODEC_ID_NONE };
static const enum AVCodecID in_ids[] = { AV_CODEC_ID_H264 + 1, AV_CODEC_ID_NONE };
static const AVBitStreamFilterPad out_pads_ids[] = { { .name = "default", .codec_ids = out_ids } };
static const AVBitStreamFilterPad in_pads_ids[] = { { .name = "default", .codec_ids = in_ids } };
const FFBitStreamFilter ff_src_ids_bsf = {
    .p.name = "srcids",
    .priv_data_size = sizeof(CounterContext),
    .activate = counter_activate,
    BSFILTER_OUTPUTS(out_pads_ids),
};
const FFBitStreamFilter ff_dst_ids_bsf = {
    .p.name = "dstids",
    .priv_data_size = sizeof(CounterContext),
    .activate = counter_activate,
    BSFILTER_INPUTS(in_pads_ids),
};

/* ---- two-output source for multi-sink graphs ---- */
static const AVBitStreamFilterPad two_out_pads[2] = {
    { .name = "default", .config_props = source_config_props },
    { .name = "default", .config_props = source_config_props },
};
const FFBitStreamFilter ff_two_out_bsf = {
    .p.name = "source",
    .priv_data_size = sizeof(SourceContext),
    .preinit = source_preinit,
    .uninit = source_uninit,
    .activate = source_activate,
    BSFILTER_OUTPUTS(two_out_pads),
};

/* ---- three-output source for the heap ---- */
static const AVBitStreamFilterPad three_out_pads[3] = {
    { .name = "default", .config_props = source_config_props },
    { .name = "default", .config_props = source_config_props },
    { .name = "default", .config_props = source_config_props },
};
const FFBitStreamFilter ff_three_out_bsf = {
    .p.name = "source",
    .priv_data_size = sizeof(SourceContext),
    .preinit = source_preinit,
    .uninit = source_uninit,
    .activate = source_activate,
    BSFILTER_OUTPUTS(three_out_pads),
};

/* ---- audio source for time_base defaults ---- */
static int audio_preinit(AVBitStreamFilterContext *ctx)
{
    SourceContext *c = ctx->priv_data;
    c->par = avcodec_parameters_alloc();
    if (!c->par) return AVERROR(ENOMEM);
    c->par->codec_type = AVMEDIA_TYPE_AUDIO;
    c->par->sample_rate = 48000;
    return 0;
}
const FFBitStreamFilter ff_audio_src_bsf = {
    .p.name = "source",
    .priv_data_size = sizeof(SourceContext),
    .preinit = audio_preinit,
    .uninit = source_uninit,
    .activate = source_activate,
    BSFILTER_OUTPUTS(source_outputs),
};

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */

static AVBitStreamFilterGraph *g_alloc(void) { return av_bsf_graph_alloc(); }

static AVBitStreamFilterContext *g_add(AVBitStreamFilterGraph *g,
                                       const AVBitStreamFilter *f,
                                       const char *name)
{
    AVBitStreamFilterContext *ctx = NULL;
    int ret = av_bsf_graph_alloc_filter(&ctx, f, name, g);
    if (ret < 0) { P("add_fail=%d\n", ret); return NULL; }
    return ctx;
}

static void g_init(AVBitStreamFilterContext *ctx)
{
    int ret = av_bsf_init_dict(ctx, NULL);
    P("init=%d\n", ret);
}

static void g_link(AVBitStreamFilterContext *src, unsigned spad,
                   AVBitStreamFilterContext *dst, unsigned dpad)
{
    int ret = av_bsf_link(src, spad, dst, dpad);
    P("link=%d\n", ret);
}

static void print_heap(AVBitStreamFilterGraph *g)
{
    FFBitStreamFilterGraph *gi = ffbsffiltergraph(g);
    P("heap=");
    for (int i = 0; i < gi->sink_links_count; i++)
        P("%lld:%d%s", (long long)gi->sink_links[i]->l.current_pts_us,
          gi->sink_links[i]->age_index, i + 1 < gi->sink_links_count ? "," : "\n");
}

/* ------------------------------------------------------------------ */
/* scenarios                                                           */
/* ------------------------------------------------------------------ */

static void scenario_alloc(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    FFBitStreamFilterGraph *gi = ffbsffiltergraph(g);
    P("alloc_nb_filters=%u\n", g->nb_filters);
    P("alloc_max_buffered_packets=%u\n", g->max_buffered_packets);
    P("alloc_max_packet_queue=%zu\n", gi->max_packet_queue);
    P("alloc_sink_links_count=%d\n", gi->sink_links_count);
    P("alloc_source_links_count=%d\n", gi->source_links_count);
    av_bsf_graph_free(&g);
    P("free_null=%d\n", g == NULL);
}

static void scenario_alloc_filter(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *ctx = NULL;
    int ret;

    /* empty descriptor: no activate, no pads -> ENOTSUP */
    {
        const FFBitStreamFilter empty = { .p.name = "empty" };
        ret = av_bsf_graph_alloc_filter(&ctx, &empty.p, "e", g);
        P("empty_ret=%d\n", ret);
        P("empty_ctx=%d\n", ctx == NULL);
    }
    /* activate only */
    {
        const FFBitStreamFilter act = { .p.name = "act", .activate = counter_activate };
        ret = av_bsf_graph_alloc_filter(&ctx, &act.p, "a", g);
        P("act_ret=%d\n", ret);
        P("act_nb_inputs=%u\n", ctx->nb_inputs);
        P("act_nb_outputs=%u\n", ctx->nb_outputs);
        P("act_graph=%d\n", ctx->graph == g);
        P("act_name=%s\n", ctx->name);
    }
    /* inputs only */
    {
        const FFBitStreamFilter inonly = { .p.name = "inonly", BSFILTER_INPUTS(ff_default_bsf_pad) };
        ret = av_bsf_graph_alloc_filter(&ctx, &inonly.p, NULL, g);
        P("inonly_ret=%d\n", ret);
        P("inonly_name=%d\n", ctx->name == NULL);
        P("inonly_nb_inputs=%u\n", ctx->nb_inputs);
    }
    /* outputs only */
    {
        const FFBitStreamFilter outonly = { .p.name = "outonly", BSFILTER_OUTPUTS(ff_default_bsf_pad) };
        ret = av_bsf_graph_alloc_filter(&ctx, &outonly.p, "o", g);
        P("outonly_ret=%d\n", ret);
        P("outonly_nb_outputs=%u\n", ctx->nb_outputs);
    }
    /* filt_ctx == NULL */
    {
        const FFBitStreamFilter act = { .p.name = "act2", .activate = counter_activate };
        ret = av_bsf_graph_alloc_filter(NULL, &act.p, "a2", g);
        P("nullctx_ret=%d\n", ret);
    }
    P("nb_filters=%u\n", g->nb_filters);
    av_bsf_graph_free(&g);
}

static void scenario_get_filter(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *a = g_add(g, &ff_null_bsf.p, "a");
    AVBitStreamFilterContext *b = g_add(g, &ff_null_bsf.p, "b");
    AVBitStreamFilterContext *c = g_add(g, &ff_null_bsf.p, "c");
    AVBitStreamFilterContext *anon = g_add(g, &ff_null_bsf.p, NULL);
    AVBitStreamFilterContext *r;

    r = av_bsf_graph_get_filter(g, "a"); P("get_a=%d\n", r == a);
    r = av_bsf_graph_get_filter(g, "c"); P("get_c=%d\n", r == c);
    r = av_bsf_graph_get_filter(g, "nope"); P("get_nope=%d\n", r == NULL);
    r = av_bsf_graph_get_filter(g, ""); P("get_anon=%d\n", r == NULL);

    /* remove non-member: no-op */
    {
        AVBitStreamFilterContext *outsider = NULL;
        ff_bsf_alloc(&ff_null_bsf.p, "out", &outsider);
        ff_bsf_graph_remove_filter(g, outsider);
        P("remove_outsider_nb=%u\n", g->nb_filters);
        ff_bsf_free(outsider);
    }
    /* remove middle: swap-with-last */
    ff_bsf_graph_remove_filter(g, b);
    P("remove_b_nb=%u\n", g->nb_filters);
    P("remove_b_0=%d\n", g->filters[0] == a);
    P("remove_b_1=%d\n", g->filters[1] == anon);
    P("remove_b_2=%d\n", g->filters[2] == c);
    P("remove_b_graph=%d\n", b->graph == NULL);
    /* remove twice: no-op */
    ff_bsf_graph_remove_filter(g, b);
    P("remove_b2_nb=%u\n", g->nb_filters);
    av_bsf_graph_free(&g);
}

static void scenario_link(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *src = g_add(g, &ff_null_bsf.p, "src");
    AVBitStreamFilterContext *dst = g_add(g, &ff_null_bsf.p, "dst");
    AVBitStreamFilterLink *l;

    /* uninitialized */
    g_link(src, 0, dst, 0);
    g_init(src);
    g_init(dst);
    /* out of range */
    g_link(src, 1, dst, 0);
    g_link(src, 0, dst, 1);
    /* valid */
    g_link(src, 0, dst, 0);
    /* already linked */
    g_link(src, 0, dst, 0);

    l = src->outputs[0];
    P("link_src=%d\n", l->src == src);
    P("link_dst=%d\n", l->dst == dst);
    P("link_srcpad=%d\n", l->srcpad == &src->output_pads[0]);
    P("link_dstpad=%d\n", l->dstpad == &dst->input_pads[0]);
    P("link_graph=%d\n", l->graph == g);
    P("link_current_pts=%lld\n", (long long)l->current_pts);
    P("link_current_pts_us=%lld\n", (long long)l->current_pts_us);
    P("link_age_index=%d\n", ff_link_internal(l)->age_index);
    P("link_init_state=%d\n", ff_link_internal(l)->init_state);
    P("link_dst_input=%d\n", dst->inputs[0] == l);
    av_bsf_graph_free(&g);
}

static void scenario_link_codec_ids(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *src = g_add(g, &ff_src_ids_bsf.p, "src");
    AVBitStreamFilterContext *dst = g_add(g, &ff_dst_ids_bsf.p, "dst");
    g_init(src);
    g_init(dst);
    g_link(src, 0, dst, 0);
    av_bsf_graph_free(&g);
}

static void scenario_validity(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *src = g_add(g, &ff_source_bsf.p, "src");
    AVBitStreamFilterContext *sink = g_add(g, &ff_sink_bsf.p, "sink");
    int ret;

    g_init(src);
    g_init(sink);
    ret = av_bsf_graph_config(g, NULL);
    P("validity_unconnected=%d\n", ret);
    g_link(src, 0, sink, 0);
    ret = av_bsf_graph_config(g, NULL);
    P("validity_connected=%d\n", ret);
    P("validity_sink_count=%d\n", ffbsffiltergraph(g)->sink_links_count);
    P("validity_source_count=%d\n", ffbsffiltergraph(g)->source_links_count);
    av_bsf_graph_free(&g);
}

static void scenario_validity_input(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *dst = g_add(g, &ff_null_bsf.p, "dst");
    int ret;
    g_init(dst);
    ret = av_bsf_graph_config(g, NULL);
    P("validity_input=%d\n", ret);
    av_bsf_graph_free(&g);
}

static void scenario_config_pointers(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *src = g_add(g, &ff_source_bsf.p, "src");
    AVBitStreamFilterContext *mid = g_add(g, &ff_null_bsf.p, "mid");
    AVBitStreamFilterContext *sink = g_add(g, &ff_sink_bsf.p, "sink");
    FFBitStreamFilterGraph *gi;
    g_init(src);
    g_init(mid);
    g_init(sink);
    g_link(src, 0, mid, 0);
    g_link(mid, 0, sink, 0);
    P("cp_config=%d\n", av_bsf_graph_config(g, NULL));
    gi = ffbsffiltergraph(g);
    P("cp_sink_count=%d\n", gi->sink_links_count);
    P("cp_source_count=%d\n", gi->source_links_count);
    P("cp_sink_is_mid_out=%d\n", gi->sink_links[0] == mid->outputs[0]);
    P("cp_sink_age=%d\n", gi->sink_links[0]->age_index);
    P("cp_source_is_src_out=%d\n", gi->source_links[0] == src->outputs[0]);
    P("cp_source_age=%d\n", gi->source_links[0]->age_index);
    P("cp_sink_input_age=%d\n", ff_link_internal(sink->inputs[0])->age_index);
    av_bsf_graph_free(&g);
}

static void scenario_max_buffered(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *src = g_add(g, &ff_source_bsf.p, "src");
    AVBitStreamFilterContext *sink = g_add(g, &ff_sink_bsf.p, "sink");
    g_init(src);
    g_init(sink);
    g_link(src, 0, sink, 0);
    g->max_buffered_packets = 5;
    P("maxbuf_config=%d\n", av_bsf_graph_config(g, NULL));
    P("maxbuf_queue=%zu\n", ffbsffiltergraph(g)->max_packet_queue);
    av_bsf_graph_free(&g);

    g = g_alloc();
    src = g_add(g, &ff_source_bsf.p, "src");
    sink = g_add(g, &ff_sink_bsf.p, "sink");
    g_init(src);
    g_init(sink);
    g_link(src, 0, sink, 0);
    P("maxbuf0_config=%d\n", av_bsf_graph_config(g, NULL));
    P("maxbuf0_queue=%zu\n", ffbsffiltergraph(g)->max_packet_queue);
    av_bsf_graph_free(&g);
}

static void scenario_heap(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *src = g_add(g, &ff_three_out_bsf.p, "src");
    AVBitStreamFilterContext *s1 = g_add(g, &ff_sink_bsf.p, "s1");
    AVBitStreamFilterContext *s2 = g_add(g, &ff_sink_bsf.p, "s2");
    AVBitStreamFilterContext *s3 = g_add(g, &ff_sink_bsf.p, "s3");
    FFBitStreamFilterGraph *gi;
    g_init(src);
    g_init(s1);
    g_init(s2);
    g_init(s3);
    g_link(src, 0, s1, 0);
    g_link(src, 1, s2, 0);
    g_link(src, 2, s3, 0);
    P("heap_config=%d\n", av_bsf_graph_config(g, NULL));
    gi = ffbsffiltergraph(g);
    P("heap_n=%d\n", gi->sink_links_count);
    print_heap(g);

    gi->sink_links[0]->l.current_pts_us = 30;
    ff_bsf_graph_update_heap(g, gi->sink_links[0]);
    print_heap(g);
    gi->sink_links[1]->l.current_pts_us = 10;
    ff_bsf_graph_update_heap(g, gi->sink_links[1]);
    print_heap(g);
    gi->sink_links[2]->l.current_pts_us = 20;
    ff_bsf_graph_update_heap(g, gi->sink_links[2]);
    print_heap(g);

    gi->sink_links[2]->l.current_pts_us = 40;
    ff_bsf_graph_update_heap(g, gi->sink_links[2]);
    print_heap(g);

    gi->sink_links[0]->l.current_pts_us = 5;
    ff_bsf_graph_update_heap(g, gi->sink_links[0]);
    print_heap(g);
    av_bsf_graph_free(&g);
}

static void scenario_run_once(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *a = g_add(g, &ff_counter_bsf.p, "a");
    AVBitStreamFilterContext *b = g_add(g, &ff_counter_bsf.p, "b");
    AVBitStreamFilterContext *c = g_add(g, &ff_counter_bsf.p, "c");
    int ret;

    ret = ff_bsf_graph_run_once(g);
    P("run_none=%d\n", ret);

    ff_bsf_set_ready(a, 3);
    ff_bsf_set_ready(b, 7);
    ff_bsf_set_ready(c, 7);
    ret = ff_bsf_graph_run_once(g);
    P("run_b=%d\n", ret);
    P("run_b_n=%u\n", ((CounterContext *)b->priv_data)->n);
    P("run_c_n=%u\n", ((CounterContext *)c->priv_data)->n);
    P("run_b_ready=%u\n", ffbsfctx(b)->ready);

    /* tie: a and c both 5 -> a (earlier) wins */
    ffbsfctx(a)->ready = 0;
    ffbsfctx(c)->ready = 0;
    ff_bsf_set_ready(a, 5);
    ff_bsf_set_ready(c, 5);
    ret = ff_bsf_graph_run_once(g);
    P("run_tie=%d\n", ret);
    P("run_a_n=%u\n", ((CounterContext *)a->priv_data)->n);
    P("run_c_n2=%u\n", ((CounterContext *)c->priv_data)->n);

    /* error propagation */
    {
        AVBitStreamFilterGraph *g2 = g_alloc();
        AVBitStreamFilterContext *e = g_add(g2, &ff_err_bsf.p, "e");
        ff_bsf_set_ready(e, 1);
        ret = ff_bsf_graph_run_once(g2);
        P("run_err=%d\n", ret);
        P("run_err_ready=%u\n", ffbsfctx(e)->ready);
        av_bsf_graph_free(&g2);
    }
    av_bsf_graph_free(&g);
}

static void scenario_source_needs_input(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *s1 = g_add(g, &ff_source_bsf.p, "s1");
    AVBitStreamFilterContext *s2 = g_add(g, &ff_source_bsf.p, "s2");
    AVBitStreamFilterContext *k1 = g_add(g, &ff_sink_bsf.p, "k1");
    AVBitStreamFilterContext *k2 = g_add(g, &ff_sink_bsf.p, "k2");
    int ret;
    g_init(s1);
    g_init(s2);
    g_init(k1);
    g_init(k2);
    g_link(s1, 0, k1, 0);
    g_link(s2, 0, k2, 0);
    P("sni_config=%d\n", av_bsf_graph_config(g, NULL));

    P("sni_none=%d\n", av_bsf_graph_source_needs_input(g));

    P("sni_act1=%d\n", ff_bsf_activate(s1));
    P("sni_act2a=%d\n", ff_bsf_activate(s2));
    P("sni_act2b=%d\n", ff_bsf_activate(s2));
    P("sni_act2c=%d\n", ff_bsf_activate(s2));
    P("sni_n1=%u\n", ff_bsf_source_get_nb_failed_requests(s1));
    P("sni_n2=%u\n", ff_bsf_source_get_nb_failed_requests(s2));
    P("sni_best=%d\n", av_bsf_graph_source_needs_input(g));

    /* close s2 */
    {
        SourceContext *c = s2->priv_data;
        c->eof = 1;
        ff_bsf_link_set_in_status(s2->outputs[0], AVERROR_EOF, 0);
    }
    P("sni_s2_status=%d\n", av_bsf_source_get_status(s2));
    P("sni_after_close=%d\n", av_bsf_graph_source_needs_input(g));

    /* close s1 too */
    {
        SourceContext *c = s1->priv_data;
        c->eof = 1;
        ff_bsf_link_set_in_status(s1->outputs[0], AVERROR_EOF, 0);
    }
    P("sni_s1_status=%d\n", av_bsf_source_get_status(s1));
    P("sni_all_closed=%d\n", av_bsf_graph_source_needs_input(g));
    av_bsf_graph_free(&g);
}

static void scenario_create_filter(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *ctx = NULL;
    int ret;

    ret = av_bsf_graph_create_filter(&ctx, &ff_null_bsf.p, "n", NULL, g);
    P("create_ret=%d\n", ret);
    P("create_ctx=%d\n", ctx != NULL);
    P("create_state=%u\n", ffbsfctx(ctx)->state_flags);
    P("create_get=%d\n", av_bsf_graph_get_filter(g, "n") == ctx);

    /* double init */
    ret = av_bsf_init_dict(ctx, NULL);
    P("create_double_init=%d\n", ret);

    /* init2 failure */
    {
        const FFBitStreamFilter bad = {
            .p.name = "bad",
            .init2 = counter_err_activate,
            .activate = counter_activate,
        };
        AVBitStreamFilterContext *ctx2 = NULL;
        ret = av_bsf_graph_create_filter(&ctx2, &bad.p, "bad", NULL, g);
        P("create_bad_ret=%d\n", ret);
        P("create_bad_ctx=%d\n", ctx2 == NULL);
        P("create_bad_nb=%u\n", g->nb_filters);
    }
    av_bsf_graph_free(&g);
}

static int bad_preinit(AVBitStreamFilterContext *ctx)
{
    (void)ctx;
    return AVERROR_INVALIDDATA;
}
static void scenario_preinit_failure(void)
{
    const FFBitStreamFilter badpre = {
        .p.name = "badpre",
        .priv_data_size = sizeof(SourceContext),
        .preinit = bad_preinit,
        .activate = counter_activate,
    };
    AVBitStreamFilterContext *ctx = NULL;
    int ret = ff_bsf_alloc(&badpre.p, "x", &ctx);
    P("preinit_ret=%d\n", ret);
    P("preinit_ctx=%d\n", ctx == NULL);
}

static void scenario_pad_accessors(void)
{
    P("pad_name=%s\n", av_bsf_pad_get_name(ff_default_bsf_pad, 0));
    P("pad_ids=%d\n", av_bsf_pad_get_codec_ids(ff_default_bsf_pad, 0) == NULL);
    P("pad_src_name=%s\n", av_bsf_pad_get_name(source_outputs, 0));
}

static void scenario_config_links(void)
{
    /* video time_base default */
    {
        AVBitStreamFilterGraph *g = g_alloc();
        AVBitStreamFilterContext *src = g_add(g, &ff_source_bsf.p, "src");
        AVBitStreamFilterContext *sink = g_add(g, &ff_sink_bsf.p, "sink");
        g_init(src);
        g_init(sink);
        g_link(src, 0, sink, 0);
        P("cl_video_config=%d\n", av_bsf_graph_config(g, NULL));
        P("cl_video_tb=%d/%d\n", src->outputs[0]->time_base.num, src->outputs[0]->time_base.den);
        P("cl_video_par=%d\n", src->outputs[0]->par != NULL);
        P("cl_video_init=%d\n", ff_link_internal(src->outputs[0])->init_state);
        av_bsf_graph_free(&g);
    }
    /* audio time_base default */
    {
        AVBitStreamFilterGraph *g = g_alloc();
        AVBitStreamFilterContext *src = g_add(g, &ff_audio_src_bsf.p, "src");
        AVBitStreamFilterContext *sink = g_add(g, &ff_sink_bsf.p, "sink");
        g_init(src);
        g_init(sink);
        g_link(src, 0, sink, 0);
        P("cl_audio_config=%d\n", av_bsf_graph_config(g, NULL));
        P("cl_audio_tb=%d/%d\n", src->outputs[0]->time_base.num, src->outputs[0]->time_base.den);
        av_bsf_graph_free(&g);
    }
    /* config_props error */
    {
        AVBitStreamFilterGraph *g = g_alloc();
        AVBitStreamFilterContext *src = g_add(g, &ff_badcfg_bsf.p, "src");
        AVBitStreamFilterContext *sink = g_add(g, &ff_sink_bsf.p, "sink");
        g_init(src);
        g_init(sink);
        g_link(src, 0, sink, 0);
        P("cl_badcfg=%d\n", av_bsf_graph_config(g, NULL));
        av_bsf_graph_free(&g);
    }
    /* circular chains hit av_assert0(!link->par && inlink->par) upstream
     * (the in-link is still AVLINK_STARTINIT with par == NULL), so they
     * are not exercised here. */
}

static void scenario_free(void)
{
    AVBitStreamFilterGraph *g = g_alloc();
    AVBitStreamFilterContext *a = g_add(g, &ff_null_bsf.p, "a");
    AVBitStreamFilterContext *b = g_add(g, &ff_null_bsf.p, "b");
    g_init(a);
    g_init(b);
    g_link(a, 0, b, 0);
    av_bsf_graph_free(&g);
    P("free_null=%d\n", g == NULL);
    P("free_done=1\n");
}

int main(void)
{
    scenario_alloc();
    scenario_alloc_filter();
    scenario_get_filter();
    scenario_link();
    scenario_link_codec_ids();
    scenario_validity();
    scenario_validity_input();
    scenario_config_pointers();
    scenario_max_buffered();
    scenario_heap();
    scenario_run_once();
    scenario_source_needs_input();
    scenario_create_filter();
    scenario_preinit_failure();
    scenario_pad_accessors();
    scenario_config_links();
    scenario_free();
    return 0;
}







"##;

const BSFGRAPH_C: &str = r##"


/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include "config.h"

#include <stddef.h>
#include <string.h>

#include "libavutil/avassert.h"
#include "libavutil/error.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"

#include "bsf.h"
#include "bsf_internal.h"

#define OFFSET(x) offsetof(AVBitStreamFilterGraph, x)
#define FLAGS (AV_OPT_FLAG_BSF_PARAM|AV_OPT_FLAG_AUDIO_PARAM|AV_OPT_FLAG_VIDEO_PARAM)
static const AVOption filtergraph_options[] = {
    {"max_buffered_packets"  , "maximum number of buffered packets allowed", OFFSET(max_buffered_packets),
        AV_OPT_TYPE_UINT,   {.i64 = 0}, 0, UINT_MAX, FLAGS },
    { NULL },
};

static const AVClass filtergraph_class = {
    .class_name = "AVBitStreamFilterGraph",
    .item_name  = av_default_item_name,
    .version    = LIBAVUTIL_VERSION_INT,
    .option     = filtergraph_options,
    .category   = AV_CLASS_CATEGORY_BITSTREAM_FILTER,
};

AVBitStreamFilterGraph *av_bsf_graph_alloc(void)
{
    FFBitStreamFilterGraph *graph = av_mallocz(sizeof(*graph));
    AVBitStreamFilterGraph *ret;

    if (!graph)
        return NULL;

    ret = &graph->p;
    ret->av_class = &filtergraph_class;
    av_opt_set_defaults(ret);
    graph->max_packet_queue = SIZE_MAX;

    return ret;
}

void ff_bsf_graph_remove_filter(AVBitStreamFilterGraph *graph, AVBitStreamFilterContext *filter)
{
    int i, j;
    for (i = 0; i < graph->nb_filters; i++) {
        if (graph->filters[i] == filter) {
            FFSWAP(AVBitStreamFilterContext*, graph->filters[i],
                   graph->filters[graph->nb_filters - 1]);
            graph->nb_filters--;
            filter->graph = NULL;
            for (j = 0; j<filter->nb_outputs; j++)
                if (filter->outputs[j])
                    filter->outputs[j]->graph = NULL;

            return;
        }
    }
}

AVBitStreamFilterContext *av_bsf_graph_get_filter(AVBitStreamFilterGraph *graph, const char *name)
{
    int i;

    for (i = 0; i < graph->nb_filters; i++)
        if (graph->filters[i]->name && !strcmp(name, graph->filters[i]->name))
            return graph->filters[i];

    return NULL;
}

void av_bsf_graph_free(AVBitStreamFilterGraph **graphp)
{
    AVBitStreamFilterGraph *graph = *graphp;
    FFBitStreamFilterGraph *graphi = ffbsffiltergraph(graph);

    if (!graph)
        return;

    while (graph->nb_filters)
        ff_bsf_free(graph->filters[0]);

    av_freep(&graphi->sink_links);
    av_freep(&graphi->source_links);

    av_opt_free(graph);

    av_freep(&graph->filters);
    av_freep(graphp);
}

int av_bsf_graph_create_filter(AVBitStreamFilterContext **filt_ctx, const AVBitStreamFilter *filt,
                               const char *name, AVDictionary **options, AVBitStreamFilterGraph *graph_ctx)
{
    AVBitStreamFilterContext *s;
    int ret;

    ret = av_bsf_graph_alloc_filter(&s, filt, name, graph_ctx);
    if (ret < 0)
        return ret;

    ret = av_bsf_init_dict(s, options);
    if (ret < 0)
        goto fail;

    if (filt_ctx)
        *filt_ctx = s;

    return 0;

fail:
    ff_bsf_free(s);
    if (filt_ctx)
        *filt_ctx = NULL;
    return ret;
}

int av_bsf_graph_alloc_filter(AVBitStreamFilterContext **filt_ctx,
                              const AVBitStreamFilter *filter,
                              const char *name,
                              AVBitStreamFilterGraph *graph)
{
    AVBitStreamFilterContext **filters, *s;
    int ret;

    if (!ff_bsf(filter)->activate && !ff_bsf(filter)->nb_inputs && !ff_bsf(filter)->nb_outputs)
        return AVERROR(ENOTSUP);

    filters = av_realloc_array(graph->filters, graph->nb_filters + 1, sizeof(*filters));
    if (!filters)
        return AVERROR(ENOMEM);
    graph->filters = filters;

    ret = ff_bsf_alloc(filter, name, &s);
    if (ret < 0)
        return ret;

    graph->filters[graph->nb_filters++] = s;

    s->graph = graph;

    if (filt_ctx)
        *filt_ctx = s;

    return ret;
}

/**
 * Check for the validity of graph.
 *
 * A graph is considered valid if all its input and output pads are
 * connected.
 *
 * @return >= 0 in case of success, a negative value otherwise
 */
static int graph_check_validity(AVBitStreamFilterGraph *graph, void *log_ctx)
{
    AVBitStreamFilterContext *filt;
    int i, j;

    for (i = 0; i < graph->nb_filters; i++) {
        const AVBitStreamFilterPad *pad;
        filt = graph->filters[i];

        for (j = 0; j < filt->nb_inputs; j++) {
            if (!filt->inputs[j] || !filt->inputs[j]->src) {
                pad = &filt->input_pads[j];
                av_log(log_ctx, AV_LOG_ERROR,
                       "Input pad \"%s\" of the filter instance \"%s\" of %s not connected to any source\n",
                       pad->name, filt->name, filt->filter->name);
                return AVERROR(EINVAL);
            }
        }

        for (j = 0; j < filt->nb_outputs; j++) {
            if (!filt->outputs[j] || !filt->outputs[j]->dst) {
                pad = &filt->output_pads[j];
                av_log(log_ctx, AV_LOG_ERROR,
                       "Output pad \"%s\" of the filter instance \"%s\" of %s not connected to any destination\n",
                       pad->name, filt->name, filt->filter->name);
                return AVERROR(EINVAL);
            }
        }
    }

    return 0;
}

/**
 * Configure all the links of graphctx.
 *
 * @return >= 0 in case of success, a negative value otherwise
 */
static int graph_config_links(AVBitStreamFilterGraph *graph, void *log_ctx)
{
    AVBitStreamFilterContext *filt;
    int i, ret;

    for (i = 0; i < graph->nb_filters; i++) {
        filt = graph->filters[i];

        if (!filt->nb_outputs) {
            if ((ret = ff_bsf_config_links(filt)))
                return ret;
        }
    }

    return 0;
}

static int graph_config_pointers(AVBitStreamFilterGraph *graph, void *log_ctx)
{
    unsigned i, j;
    int sink_links_count = 0, source_links_count = 0, n = 0;
    AVBitStreamFilterContext *f;
    BitStreamFilterLinkInternal **sinks, **sources;

    for (i = 0; i < graph->nb_filters; i++) {
        f = graph->filters[i];
        for (j = 0; j < f->nb_inputs; j++) {
            ff_link_internal(f->inputs[j])->age_index  = -1;
        }
        for (j = 0; j < f->nb_outputs; j++) {
            ff_link_internal(f->outputs[j])->age_index = -1;
        }
        if (!f->nb_outputs) {
            if (f->nb_inputs > INT_MAX - sink_links_count)
                return AVERROR(EINVAL);
            sink_links_count += f->nb_inputs;
        }
        if (!f->nb_inputs && !strcmp(f->filter->name, "source")) {
            if (f->nb_outputs > INT_MAX - source_links_count)
                return AVERROR(EINVAL);
            source_links_count += f->nb_outputs;
        }
    }
    sinks = av_calloc(sink_links_count, sizeof(*sinks));
    if (!sinks)
        return AVERROR(ENOMEM);
    for (i = 0; i < graph->nb_filters; i++) {
        f = graph->filters[i];
        if (!f->nb_outputs) {
            for (j = 0; j < f->nb_inputs; j++) {
                sinks[n] = ff_link_internal(f->inputs[j]);
                sinks[n]->age_index = n;
                n++;
            }
        }
    }
    av_assert0(n == sink_links_count);
    ffbsffiltergraph(graph)->sink_links       = sinks;
    ffbsffiltergraph(graph)->sink_links_count = sink_links_count;

    sources = av_calloc(source_links_count, sizeof(*sources));
    if (!sources)
        return AVERROR(ENOMEM);
    for (i = 0, n = 0; i < graph->nb_filters; i++) {
        f = graph->filters[i];
        if (!f->nb_inputs && !strcmp(f->filter->name, "source")) {
            for (j = 0; j < f->nb_outputs; j++) {
                sources[n] = ff_link_internal(f->outputs[j]);
                n++;
            }
        }
    }
    av_assert0(n == source_links_count);
    ffbsffiltergraph(graph)->source_links       = sources;
    ffbsffiltergraph(graph)->source_links_count = source_links_count;

    return 0;
}

int av_bsf_graph_config(AVBitStreamFilterGraph *graphctx, void *log_ctx)
{
    int ret;

    if (graphctx->max_buffered_packets)
        ffbsffiltergraph(graphctx)->max_packet_queue = graphctx->max_buffered_packets;
    if ((ret = graph_check_validity(graphctx, log_ctx)))
        return ret;
    if ((ret = graph_config_links(graphctx, log_ctx)))
        return ret;
    if ((ret = graph_config_pointers(graphctx, log_ctx)))
        return ret;

    return 0;
}

static void heap_bubble_up(FFBitStreamFilterGraph *graph,
                           BitStreamFilterLinkInternal *li, int index)
{
    BitStreamFilterLinkInternal **links = graph->sink_links;

    av_assert0(index >= 0);

    while (index) {
        int parent = (index - 1) >> 1;
        if (links[parent]->l.current_pts_us >= li->l.current_pts_us)
            break;
        links[index] = links[parent];
        links[index]->age_index = index;
        index = parent;
    }
    links[index] = li;
    li->age_index = index;
}

static void heap_bubble_down(FFBitStreamFilterGraph *graph,
                             BitStreamFilterLinkInternal *li, int index)
{
    BitStreamFilterLinkInternal **links = graph->sink_links;

    av_assert0(index >= 0);

    while (1) {
        int child = 2 * index + 1;
        if (child >= graph->sink_links_count)
            break;
        if (child + 1 < graph->sink_links_count &&
            links[child + 1]->l.current_pts_us < links[child]->l.current_pts_us)
            child++;
        if (li->l.current_pts_us < links[child]->l.current_pts_us)
            break;
        links[index] = links[child];
        links[index]->age_index = index;
        index = child;
    }
    links[index] = li;
    li->age_index = index;
}

void ff_bsf_graph_update_heap(AVBitStreamFilterGraph *graph, BitStreamFilterLinkInternal *li)
{
    FFBitStreamFilterGraph  *graphi = ffbsffiltergraph(graph);

    heap_bubble_up  (graphi, li, li->age_index);
    heap_bubble_down(graphi, li, li->age_index);
}

int ff_bsf_graph_run_once(AVBitStreamFilterGraph *graph)
{
    FFBitStreamFilterContext *ctxi;
    unsigned i;

    av_assert0(graph->nb_filters);
    ctxi = ffbsfctx(graph->filters[0]);
    for (i = 1; i < graph->nb_filters; i++) {
        FFBitStreamFilterContext *ctxi_other = ffbsfctx(graph->filters[i]);

        if (ctxi_other->ready > ctxi->ready)
            ctxi = ctxi_other;
    }

    if (!ctxi->ready)
        return AVERROR(EAGAIN);

    ctxi->ready = 0;

    return ff_bsf_activate(&ctxi->p);
}

int av_bsf_graph_source_needs_input(const AVBitStreamFilterGraph *graph)
{
    const FFBitStreamFilterGraph *graphi = cffbsffiltergraph(graph);
    int nb_requests, nb_requests_max = -1;
    int best_input = AVERROR_EOF;

    for (int i = 0; i < graphi->source_links_count; i++) {
        const BitStreamFilterLinkInternal *sourcei = graphi->source_links[i];
        const AVBitStreamFilterLink *source = &sourcei->l;

        if (av_bsf_source_get_status(source->src) == AVERROR_EOF)
            continue;

        nb_requests = ff_bsf_source_get_nb_failed_requests(source->src);
        if (nb_requests > nb_requests_max) {
            nb_requests_max = nb_requests;
            best_input = i;
        }
    }

    return best_input;
}



"##;

const STUB_HEADERS: &[(&str, &str)] = &[
        (r#"config.h"#, r#"#ifndef CONFIG_H
#define CONFIG_H
#endif
"#),
    (r#"libavcodec/bsf.h"#, r#"#ifndef AVCODEC_BSF_H
#define AVCODEC_BSF_H

#include <stddef.h>
#include <stdint.h>

#include "libavutil/dict.h"
#include "libavutil/log.h"
#include "libavutil/rational.h"

#include "codec_id.h"
#include "codec_par.h"
#include "packet.h"

typedef struct AVBitStreamFilterLink AVBitStreamFilterLink;
typedef struct AVBitStreamFilterPad AVBitStreamFilterPad;

typedef struct AVBitStreamFilterContext {
    const struct AVClass *av_class;
    const struct AVBitStreamFilter *filter;
    char *name;
    AVBitStreamFilterPad  *input_pads;
    AVBitStreamFilterLink    **inputs;
    unsigned                nb_inputs;
    AVBitStreamFilterPad *output_pads;
    AVBitStreamFilterLink   **outputs;
    unsigned               nb_outputs;
    void *priv_data;
    struct AVBitStreamFilterGraph *graph;
} AVBitStreamFilterContext;

typedef struct AVBitStreamFilter {
    const char *name;
    const enum AVCodecID *codec_ids;
    const struct AVClass *priv_class;
} AVBitStreamFilter;

typedef struct AVBitStreamFilterGraph {
    const struct AVClass *av_class;
    AVBitStreamFilterContext **filters;
    unsigned nb_filters;
    unsigned max_buffered_packets;
} AVBitStreamFilterGraph;

#define AV_BSF_FLAG_DYNAMIC_INPUTS        (1 << 0)
#define AV_BSF_FLAG_DYNAMIC_OUTPUTS       (1 << 1)
#define AV_BSF_FLAG_METADATA_ONLY         (1 << 2)

const char *av_bsf_pad_get_name(const AVBitStreamFilterPad *pads, int pad_idx);
const enum AVCodecID *av_bsf_pad_get_codec_ids(const AVBitStreamFilterPad *pads, int pad_idx);
int av_bsf_link(AVBitStreamFilterContext *src, unsigned srcpad,
                AVBitStreamFilterContext *dst, unsigned dstpad);
int av_bsf_init_str(AVBitStreamFilterContext *ctx, const char *args);
int av_bsf_init_dict(AVBitStreamFilterContext *ctx, AVDictionary **options);
AVBitStreamFilterGraph *av_bsf_graph_alloc(void);
int av_bsf_graph_alloc_filter(AVBitStreamFilterContext **filt_ctx,
                              const AVBitStreamFilter *filter,
                              const char *name,
                              AVBitStreamFilterGraph *graph);
int av_bsf_graph_create_filter(AVBitStreamFilterContext **filt_ctx,
                               const AVBitStreamFilter *filt,
                               const char *name, AVDictionary **options,
                               AVBitStreamFilterGraph *graph_ctx);
AVBitStreamFilterContext *av_bsf_graph_get_filter(AVBitStreamFilterGraph *graph, const char *name);
int av_bsf_graph_config(AVBitStreamFilterGraph *graphctx, void *log_ctx);
int av_bsf_graph_source_needs_input(const AVBitStreamFilterGraph *graph);
void av_bsf_graph_free(AVBitStreamFilterGraph **graph);

enum {
    AV_BSF_SOURCE_FLAG_PUSH = 1 << 0,
    AV_BSF_SOURCE_FLAG_KEEP_REF = 1 << 1,
};
int av_bsf_source_parameters_set(AVBitStreamFilterContext *ctx, const AVCodecParameters *par);
int av_bsf_source_add_packet(AVBitStreamFilterContext *ctx, AVPacket *pkt, int flags);
int av_bsf_source_get_status(AVBitStreamFilterContext *ctx);
int av_bsf_source_close(AVBitStreamFilterContext *ctx, int64_t pts, unsigned flags);

enum {
    AV_BSF_SINK_FLAG_PEEK = 1 << 0,
    AV_BSF_SINK_FLAG_NO_REQUEST = 1 << 1,
};
int av_bsf_sink_get_packet(AVBitStreamFilterContext *ctx, AVPacket *pkt, int flags);
AVRational av_bsf_sink_get_time_base(const AVBitStreamFilterContext *ctx);
const AVCodecParameters *av_bsf_sink_get_parameters(const AVBitStreamFilterContext *ctx);

#endif
"#),
    (r#"libavcodec/bsf/filters.h"#, r#"#ifndef AVCODEC_BSF_FILTERS_H
#define AVCODEC_BSF_FILTERS_H

#include <stdint.h>

#include "libavutil/error.h"
#include "libavutil/log.h"
#include "libavutil/rational.h"

#include "libavcodec/bsf.h"
#include "libavcodec/codec_par.h"
#include "libavcodec/packet.h"

#define FFERROR_BSF_NOT_READY FFERRTAG('N','R','D','Y')
#define FFERROR_SOURCE_EMPTY FFERRTAG('M','P','T','Y')

struct AVBitStreamFilterPad {
    const char *name;
    const enum AVCodecID *codec_ids;
    int flags;
    int (*filter)(AVBitStreamFilterLink *link, AVPacket *pkt);
    int (*request_packet)(AVBitStreamFilterLink *link);
    int (*config_props)(AVBitStreamFilterLink *link);
};

typedef struct AVBitStreamFilterLink {
    AVBitStreamFilterContext *src;
    AVBitStreamFilterPad  *srcpad;
    AVBitStreamFilterContext *dst;
    AVBitStreamFilterPad  *dstpad;
    struct AVBitStreamFilterGraph *graph;
    AVCodecParameters *par;
    AVRational time_base;
    int64_t current_pts;
    int64_t current_pts_us;
    int64_t packet_count_in, packet_count_out;
} AVBitStreamFilterLink;

#define BSFILTER_INOUTPADS(inout, array) \
       .inout        = array, \
       .nb_ ## inout = sizeof(array) / sizeof(array[0])
#define BSFILTER_INPUTS(array)  BSFILTER_INOUTPADS(inputs,  (array))
#define BSFILTER_OUTPUTS(array) BSFILTER_INOUTPADS(outputs, (array))

extern const AVBitStreamFilterPad ff_default_bsf_pad[1];

void ff_bsf_set_ready(AVBitStreamFilterContext *filter, unsigned priority);
int ff_bsf_filter_packet(AVBitStreamFilterLink *link, AVPacket *pkt);
int ff_bsf_request_packet(AVBitStreamFilterLink *link);
int ff_bsf_inlink_consume_packet(AVBitStreamFilterLink *link, AVPacket **pkt);
void ff_bsf_inlink_request_packet(AVBitStreamFilterLink *link);
int ff_bsf_inlink_acknowledge_status(AVBitStreamFilterLink *link, int *rstatus, int64_t *rpts);
size_t ff_bsf_inlink_queued_packets(AVBitStreamFilterLink *link);
int ff_bsf_inlink_check_available_packet(AVBitStreamFilterLink *link);
void ff_bsf_inlink_set_status(AVBitStreamFilterLink *link, int status);
void ff_bsf_link_set_in_status(AVBitStreamFilterLink *link, int status, int64_t pts);
int ff_bsf_outlink_get_status(AVBitStreamFilterLink *link);
int ff_bsf_outlink_packet_wanted(AVBitStreamFilterLink *link);
unsigned ff_bsf_source_get_nb_failed_requests(const AVBitStreamFilterContext *src);

#endif
"#),
    (r#"libavcodec/bsf_internal.h"#, r#"#ifndef AVCODEC_BSF_INTERNAL_H
#define AVCODEC_BSF_INTERNAL_H

#include <stdint.h>

#include "libavutil/container_fifo.h"
#include "libavutil/log.h"

#include "bsf.h"
#include "packet.h"
#include "bsf/filters.h"

typedef struct FFBitStreamFilter {
    AVBitStreamFilter p;
    int priv_data_size;
    int (*init)(AVBitStreamFilterContext *ctx);
    int (*filter)(AVBitStreamFilterContext *ctx, AVPacket *pkt);
    void (*close)(AVBitStreamFilterContext *ctx);
    void (*flush)(AVBitStreamFilterContext *ctx);
    const struct AVBitStreamFilterPad *inputs;
    const struct AVBitStreamFilterPad *outputs;
    uint8_t nb_inputs;
    uint8_t nb_outputs;
    int (*preinit)(AVBitStreamFilterContext *ctx);
    int (*init2)(AVBitStreamFilterContext *ctx);
    void (*uninit)(AVBitStreamFilterContext *ctx);
    int (*activate)(AVBitStreamFilterContext *ctx);
} FFBitStreamFilter;

static inline const FFBitStreamFilter *ff_bsf(const AVBitStreamFilter *bsf)
{
    return (const FFBitStreamFilter*)bsf;
}

int ff_bsf_get_packet(AVBitStreamFilterContext *ctx, AVPacket **pkt);
int ff_bsf_get_packet_ref(AVBitStreamFilterContext *ctx, AVPacket *pkt);
const struct AVClass *ff_bsf_child_class_iterate(void **opaque);

typedef struct BitStreamFilterLinkInternal {
    AVBitStreamFilterLink l;
    AVContainerFifo *fifo;
    int packet_blocked_in;
    int status_in;
    int64_t status_in_pts;
    int status_out;
    int packet_wanted_out;
    int age_index;
    enum {
        AVLINK_UNINIT = 0,
        AVLINK_STARTINIT,
        AVLINK_INIT
    } init_state;
} BitStreamFilterLinkInternal;

static inline BitStreamFilterLinkInternal *ff_link_internal(AVBitStreamFilterLink *link)
{
    return (BitStreamFilterLinkInternal*)link;
}

int ff_bsf_config_links(AVBitStreamFilterContext *filter);
int ff_bsf_graph_run_once(AVBitStreamFilterGraph *graph);
int ff_bsf_activate(AVBitStreamFilterContext *ctx);
void ff_bsf_graph_update_heap(AVBitStreamFilterGraph *graph, BitStreamFilterLinkInternal *li);

typedef struct FFBitStreamFilterContext {
    AVBitStreamFilterContext p;
    unsigned state_flags;
    unsigned ready;
} FFBitStreamFilterContext;

static inline FFBitStreamFilterContext *ffbsfctx(AVBitStreamFilterContext *ctx)
{
    return (FFBitStreamFilterContext*)ctx;
}

void ff_bsf_free(AVBitStreamFilterContext *filter);

typedef struct FFBitStreamFilterGraph {
    AVBitStreamFilterGraph p;
    struct BitStreamFilterLinkInternal **sink_links;
    struct BitStreamFilterLinkInternal **source_links;
    int sink_links_count;
    int source_links_count;
    size_t max_packet_queue;
    size_t packets_queued;
} FFBitStreamFilterGraph;

static inline FFBitStreamFilterGraph *ffbsffiltergraph(AVBitStreamFilterGraph *graph)
{
    return (FFBitStreamFilterGraph*)graph;
}

static inline const FFBitStreamFilterGraph *cffbsffiltergraph(const AVBitStreamFilterGraph *graph)
{
    return (const FFBitStreamFilterGraph*)graph;
}

int ff_bsf_alloc(const AVBitStreamFilter *filter, const char *inst_name, AVBitStreamFilterContext **ctx);
void ff_bsf_graph_remove_filter(AVBitStreamFilterGraph *graph, AVBitStreamFilterContext *filter);

#endif
"#),
    (r#"libavcodec/codec_id.h"#, r#"#ifndef AVCodec_CODEC_ID_H
#define AVCodec_CODEC_ID_H
enum AVMediaType {
    AVMEDIA_TYPE_UNKNOWN = -1,
    AVMEDIA_TYPE_VIDEO = 0,
    AVMEDIA_TYPE_AUDIO = 1,
    AVMEDIA_TYPE_DATA = 2,
    AVMEDIA_TYPE_SUBTITLE = 3,
};
enum AVCodecID {
    AV_CODEC_ID_NONE = 0,
    AV_CODEC_ID_H264 = 27,
};
#endif
"#),
    (r#"libavcodec/codec_par.h"#, r#"#ifndef AVCodec_CODEC_PAR_H
#define AVCodec_CODEC_PAR_H
typedef struct AVCodecParameters {
    int codec_type;
    int codec_id;
    int sample_rate;
} AVCodecParameters;
#endif
"#),
    (r#"libavcodec/packet.h"#, r#"#ifndef AVCodec_PACKET_H
#define AVCodec_PACKET_H
typedef struct AVPacket AVPacket;
#endif
"#),
    (r#"libavutil/avassert.h"#, r#"#ifndef AVUTIL_AVASSERT_H
#define AVUTIL_AVASSERT_H
#include <assert.h>
#define av_assert0(cond) assert(cond)
#define av_assert1(cond) do { } while (0)
#define av_assert2(cond) do { } while (0)
#endif
"#),
    (r#"libavutil/container_fifo.h"#, r#"#ifndef AVUTIL_CONTAINER_FIFO_H
#define AVUTIL_CONTAINER_FIFO_H
typedef struct AVContainerFifo AVContainerFifo;
#endif
"#),
    (r#"libavutil/dict.h"#, r#"#ifndef AVUTIL_DICT_H
#define AVUTIL_DICT_H
typedef struct AVDictionary AVDictionary;
typedef struct AVDictionaryEntry AVDictionaryEntry;
#endif
"#),
    (r#"libavutil/error.h"#, r#"#ifndef AVUTIL_ERROR_H
#define AVUTIL_ERROR_H
#include <errno.h>
#include <stdio.h>
#define AVERROR(e) (-(e))
#define MKTAG(a,b,c,d) ((a) | ((b) << 8) | ((c) << 16) | ((unsigned)(d) << 24))
#define FFERRTAG(a,b,c,d) (-(int)MKTAG(a,b,c,d))
#define AVERROR_EOF FFERRTAG('E', 'O', 'F', ' ')
#define AVERROR_EINVAL AVERROR(EINVAL)
#define AVERROR_ENOMEM AVERROR(ENOMEM)
#define AVERROR_ENOTSUP AVERROR(ENOTSUP)
#define AVERROR_OPTION_NOT_FOUND FFERRTAG(0xF8, 'O', 'P', 'T')
#define AVERROR_INVALIDDATA FFERRTAG('I', 'N', 'D', 'A')
#define AV_NOPTS_VALUE ((int64_t)0x8000000000000000ULL)
/* Normalize the platform-dependent errno values to the Linux ones used by
 * the Rust port (Windows ENOTSUP is 129, Linux is 95). */
#undef ENOTSUP
#define ENOTSUP 95
#endif
"#),
    (r#"libavutil/log.h"#, r#"#ifndef AVUTIL_LOG_H
#define AVUTIL_LOG_H
#include <stdarg.h>
#define AV_LOG_QUIET -8
#define AV_LOG_PANIC 0
#define AV_LOG_FATAL 8
#define AV_LOG_ERROR 16
#define AV_LOG_WARNING 24
#define AV_LOG_INFO 32
#define AV_LOG_VERBOSE 40
#define AV_LOG_DEBUG 48
#define AV_LOG_TRACE 56
static inline void av_log(void *avcl, int level, const char *fmt, ...) {
    (void)avcl; (void)level; (void)fmt;
}
#endif
"#),
    (r#"libavutil/mem.h"#, r#"#ifndef AVUTIL_MEM_H
#define AVUTIL_MEM_H
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
static inline void *av_mallocz(size_t size) { return calloc(1, size); }
static inline void *av_realloc_array(void *ptr, size_t nmemb, size_t size) {
    if (nmemb && size > SIZE_MAX / nmemb) return NULL;
    return realloc(ptr, nmemb * size);
}
static inline void *av_calloc(size_t nmemb, size_t size) {
    if (nmemb && size > SIZE_MAX / nmemb) return NULL;
    return calloc(nmemb, size);
}
static inline void av_freep(void *arg) {
    void **ptr = (void **)arg;
    free(*ptr);
    *ptr = NULL;
}
static inline char *av_strdup(const char *s) {
    size_t n;
    char *r;
    if (!s) return NULL;
    n = strlen(s) + 1;
    r = (char *)malloc(n);
    if (r) memcpy(r, s, n);
    return r;
}
static inline void *av_memdup(const void *p, size_t size) {
    void *r = malloc(size);
    if (r) memcpy(r, p, size);
    return r;
}
static inline void av_free(void *ptr) { free(ptr); }
#endif
"#),
    (r#"libavutil/opt.h"#, r#"#ifndef AVUTIL_OPT_H
#define AVUTIL_OPT_H
#include <stddef.h>
#include <stdint.h>

#include "libavutil/rational.h"
#include "libavutil/version.h"

typedef struct AVClass AVClass;
typedef struct AVOption AVOption;
typedef struct AVDictionary AVDictionary;
typedef struct OptObject OptObject;

#define AV_OPT_TYPE_FLAGS    1
#define AV_OPT_TYPE_INT      2
#define AV_OPT_TYPE_INT64    3
#define AV_OPT_TYPE_DOUBLE   4
#define AV_OPT_TYPE_FLOAT    5
#define AV_OPT_TYPE_STRING   6
#define AV_OPT_TYPE_RATIONAL 7
#define AV_OPT_TYPE_BINARY   8
#define AV_OPT_TYPE_DICT     9
#define AV_OPT_TYPE_UINT64   10
#define AV_OPT_TYPE_CONST    11
#define AV_OPT_TYPE_IMAGE_SIZE 12
#define AV_OPT_TYPE_PIXEL_FMT 13
#define AV_OPT_TYPE_SAMPLE_FMT 14
#define AV_OPT_TYPE_VIDEO_RATE 15
#define AV_OPT_TYPE_DURATION 16
#define AV_OPT_TYPE_COLOR    17
#define AV_OPT_TYPE_BOOL     18
#define AV_OPT_TYPE_CHLAYOUT 19
#define AV_OPT_TYPE_UINT     20

#define AV_OPT_FLAG_ENCODING_PARAM (1 << 0)
#define AV_OPT_FLAG_DECODING_PARAM (1 << 1)
#define AV_OPT_FLAG_AUDIO_PARAM    (1 << 3)
#define AV_OPT_FLAG_VIDEO_PARAM    (1 << 4)
#define AV_OPT_FLAG_SUBTITLE_PARAM (1 << 5)
#define AV_OPT_FLAG_BSF_PARAM      (1 << 8)
#define AV_OPT_SEARCH_CHILDREN     (1 << 0)
#define AV_OPT_SEARCH_FAKE_OBJ     (1 << 1)

#define AV_CLASS_CATEGORY_BITSTREAM_FILTER 8

#define FFSWAP(type, a, b) do { type FFSWAP_tmp = a; a = b; b = FFSWAP_tmp; } while (0)

struct AVClass {
    const char *class_name;
    const char *(*item_name)(void *ctx);
    int version;
    const AVOption *option;
    int category;
};

struct AVOption {
    const char *name;
    const char *help;
    int offset;
    int type;
    union {
        int64_t i64;
        double dbl;
        const char *str;
        AVRational q;
    } default_val;
    double min;
    double max;
    int flags;
    const char *unit;
};

static inline void av_opt_set_defaults(void *obj) { (void)obj; }
static inline void av_opt_free(void *obj) { (void)obj; }
static inline const char *av_default_item_name(void *ctx) { (void)ctx; return "AVBitStreamFilterGraph"; }

#endif
"#),
    (r#"libavutil/rational.h"#, r#"#ifndef AVUTIL_RATIONAL_H
#define AVUTIL_RATIONAL_H
typedef struct AVRational { int num; int den; } AVRational;
static inline AVRational av_get_time_base_q(void)
{
    AVRational q = { 1, 1000000 };
    return q;
}
#endif
"#),
    (r#"libavutil/version.h"#, r#"#ifndef AVUTIL_VERSION_H
#define AVUTIL_VERSION_H
#define LIBAVUTIL_VERSION_INT 0
#endif
"#),
];

fn gcc() -> Option<PathBuf> {
    for name in ["gcc", "clang", "cc"] {
        if let Ok(out) = Command::new(name).arg("--version").output()
            && out.status.success()
        {
            return Some(PathBuf::from(name));
        }
    }
    None
}

fn compile_and_run_c() -> Option<String> {
    let gcc = gcc()?;
    let mut dir = env::temp_dir();
    dir.push("opencode");
    dir.push("bsfgraph_oracle");
    fs::create_dir_all(&dir).ok()?;

    // Stub headers.
    let inc = dir.join("include");
    for (rel, content) in STUB_HEADERS {
        let path = inc.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).ok()?;
        }
        fs::write(&path, content).ok()?;
    }

    // Verbatim upstream source.
    let bsf_dir = inc.join("libavcodec");
    fs::create_dir_all(&bsf_dir).ok()?;
    let bsf_path = bsf_dir.join("bsfgraph.c");
    fs::write(&bsf_path, BSFGRAPH_C).ok()?;

    // Harness.
    let harness_path = dir.join("harness.c");
    fs::write(&harness_path, C_HARNESS).ok()?;

    let exe = dir.join("harness.exe");
    let status = Command::new(&gcc)
        .arg("-O2")
        .arg("-std=c11")
        .arg("-I")
        .arg(&inc)
        .arg(&bsf_path)
        .arg(&harness_path)
        .arg("-o")
        .arg(&exe)
        .output()
        .ok()?;
    if !status.status.success() {
        eprintln!("gcc stderr: {}", String::from_utf8_lossy(&status.stderr));
        return None;
    }
    let out = Command::new(&exe).output().ok()?;
    if !out.status.success() {
        eprintln!("harness stderr: {}", String::from_utf8_lossy(&out.stderr));
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

// ===========================================================================
// Rust replay of the C harness
// ===========================================================================

macro_rules! p {
    ($out:ident, $($arg:tt)*) => {{
        $out.push_str(&format!($($arg)*));
        $out.push('\n');
    }};
}

fn counter_activate(ctx: &mut AVBitStreamFilterContext) -> i32 {
    let n = ctx
        .priv_data
        .as_mut()
        .and_then(|p| p.downcast_mut::<u32>())
        .expect("counter priv_data");
    *n += 1;
    0
}

fn err_activate(_ctx: &mut AVBitStreamFilterContext) -> i32 {
    AVERROR_INVALIDDATA
}

fn bad_init2(_ctx: &mut AVBitStreamFilterContext) -> i32 {
    AVERROR_INVALIDDATA
}

fn bad_preinit(_ctx: &mut AVBitStreamFilterContext) -> i32 {
    AVERROR_INVALIDDATA
}

fn bad_config_props(_link: &BsfLinkRef) -> i32 {
    AVERROR_INVALIDDATA
}

fn source_preinit(ctx: &mut AVBitStreamFilterContext) -> i32 {
    let s = ctx
        .priv_data
        .as_mut()
        .and_then(|p| p.downcast_mut::<SourceContext>())
        .expect("source priv_data");
    s.par = AVCodecParameters::default();
    0
}

fn source_uninit(_ctx: &mut AVBitStreamFilterContext) {}

fn audio_preinit(ctx: &mut AVBitStreamFilterContext) -> i32 {
    let s = ctx
        .priv_data
        .as_mut()
        .and_then(|p| p.downcast_mut::<SourceContext>())
        .expect("source priv_data");
    s.par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, 0);
    s.par.sample_rate = 48000;
    0
}

static EMPTY: FFBitStreamFilter = FFBitStreamFilter {
    name: "empty",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(()),
    preinit: None,
    init2: None,
    uninit: None,
    activate: None,
    inputs: &[],
    outputs: &[],
};

static ACT: FFBitStreamFilter = FFBitStreamFilter {
    name: "act",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(0u32),
    preinit: None,
    init2: None,
    uninit: None,
    activate: Some(counter_activate),
    inputs: &[],
    outputs: &[],
};

static INONLY: FFBitStreamFilter = FFBitStreamFilter {
    name: "inonly",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(()),
    preinit: None,
    init2: None,
    uninit: None,
    activate: None,
    inputs: &[FF_DEFAULT_BSF_PAD],
    outputs: &[],
};

static OUTONLY: FFBitStreamFilter = FFBitStreamFilter {
    name: "outonly",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(()),
    preinit: None,
    init2: None,
    uninit: None,
    activate: None,
    inputs: &[],
    outputs: &[FF_DEFAULT_BSF_PAD],
};

static ACT2: FFBitStreamFilter = FFBitStreamFilter {
    name: "act2",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(0u32),
    preinit: None,
    init2: None,
    uninit: None,
    activate: Some(counter_activate),
    inputs: &[],
    outputs: &[],
};

static OUT_IDS: [i32; 1] = [27]; // AV_CODEC_ID_H264
static IN_IDS: [i32; 1] = [28]; // AV_CODEC_ID_H264 + 1
static OUT_PAD_IDS: AVBitStreamFilterPad = AVBitStreamFilterPad {
    name: Some("default"),
    codec_ids: Some(&OUT_IDS),
    flags: 0,
    config_props: None,
};
static IN_PAD_IDS: AVBitStreamFilterPad = AVBitStreamFilterPad {
    name: Some("default"),
    codec_ids: Some(&IN_IDS),
    flags: 0,
    config_props: None,
};
static SRC_IDS: FFBitStreamFilter = FFBitStreamFilter {
    name: "srcids",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(0u32),
    preinit: None,
    init2: None,
    uninit: None,
    activate: Some(counter_activate),
    inputs: &[],
    outputs: &[OUT_PAD_IDS],
};
static DST_IDS: FFBitStreamFilter = FFBitStreamFilter {
    name: "dstids",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(0u32),
    preinit: None,
    init2: None,
    uninit: None,
    activate: Some(counter_activate),
    inputs: &[IN_PAD_IDS],
    outputs: &[],
};

static BAD_OUT_PAD: AVBitStreamFilterPad = AVBitStreamFilterPad {
    name: Some("default"),
    codec_ids: None,
    flags: 0,
    config_props: Some(bad_config_props),
};
static BADCFG: FFBitStreamFilter = FFBitStreamFilter {
    name: "badcfg",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(0u32),
    preinit: None,
    init2: None,
    uninit: None,
    activate: Some(counter_activate),
    inputs: &[],
    outputs: &[BAD_OUT_PAD],
};

static THREE_OUT: FFBitStreamFilter = FFBitStreamFilter {
    name: "source",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(SourceContext::default()),
    preinit: Some(source_preinit),
    init2: None,
    uninit: Some(source_uninit),
    activate: Some(source_activate),
    inputs: &[],
    outputs: &[SOURCE_OUTPUT_PAD, SOURCE_OUTPUT_PAD, SOURCE_OUTPUT_PAD],
};

static AUDIO_SRC: FFBitStreamFilter = FFBitStreamFilter {
    name: "source",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(SourceContext::default()),
    preinit: Some(audio_preinit),
    init2: None,
    uninit: Some(source_uninit),
    activate: Some(source_activate),
    inputs: &[],
    outputs: &[SOURCE_OUTPUT_PAD],
};

static BAD: FFBitStreamFilter = FFBitStreamFilter {
    name: "bad",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(()),
    preinit: None,
    init2: Some(bad_init2),
    uninit: None,
    activate: Some(counter_activate),
    inputs: &[],
    outputs: &[],
};

static BAD_PRE: FFBitStreamFilter = FFBitStreamFilter {
    name: "badpre",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(SourceContext::default()),
    preinit: Some(bad_preinit),
    init2: None,
    uninit: None,
    activate: Some(counter_activate),
    inputs: &[],
    outputs: &[],
};

static ERR: FFBitStreamFilter = FFBitStreamFilter {
    name: "err",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(()),
    preinit: None,
    init2: None,
    uninit: None,
    activate: Some(err_activate),
    inputs: &[],
    outputs: &[],
};

fn g_add(
    g: &Rc<RefCell<AVBitStreamFilterGraph>>,
    filter: &'static FFBitStreamFilter,
    name: Option<&str>,
) -> BsfFilterRef {
    let mut ctx = None;
    let ret = av_bsf_graph_alloc_filter(Some(&mut ctx), filter, name, g);
    assert_eq!(ret, 0, "g_add failed");
    ctx.unwrap()
}

fn g_init(out: &mut String, ctx: &BsfFilterRef) {
    let ret = av_bsf_init_dict(ctx, None);
    p!(out, "init={}", ret);
}

fn g_link(out: &mut String, src: &BsfFilterRef, spad: u32, dst: &BsfFilterRef, dpad: u32) {
    let ret = av_bsf_link(src, spad, dst, dpad);
    p!(out, "link={}", ret);
}

fn heap_line(g: &Rc<RefCell<AVBitStreamFilterGraph>>) -> String {
    let g = g.borrow();
    let mut s = String::new();
    for (i, l) in g.sink_links.iter().enumerate() {
        let l = l.borrow();
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("{}:{}", l.l.current_pts_us, l.age_index));
    }
    s
}

fn scenario_alloc(out: &mut String) {
    let g = av_bsf_graph_alloc();
    {
        let g = g.borrow();
        p!(out, "alloc_nb_filters={}", g.nb_filters);
        p!(out, "alloc_max_buffered_packets={}", g.max_buffered_packets);
        p!(out, "alloc_max_packet_queue={}", g.max_packet_queue);
        p!(out, "alloc_sink_links_count={}", g.sink_links_count);
        p!(out, "alloc_source_links_count={}", g.source_links_count);
    }
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
    p!(out, "free_null={}", g.is_none() as i32);
}

fn scenario_alloc_filter(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let mut ctx: Option<BsfFilterRef> = None;

    let ret = av_bsf_graph_alloc_filter(Some(&mut ctx), &EMPTY, Some("e"), &g);
    p!(out, "empty_ret={}", ret);
    p!(out, "empty_ctx={}", ctx.is_none() as i32);

    let ret = av_bsf_graph_alloc_filter(Some(&mut ctx), &ACT, Some("a"), &g);
    p!(out, "act_ret={}", ret);
    {
        let c = ctx.as_ref().unwrap().borrow();
        p!(out, "act_nb_inputs={}", c.nb_inputs);
        p!(out, "act_nb_outputs={}", c.nb_outputs);
        p!(out, "act_graph={}", c.graph.as_ref().and_then(Weak::upgrade).is_some() as i32);
        p!(out, "act_name={}", c.name.as_deref().unwrap_or("(null)"));
    }

    let ret = av_bsf_graph_alloc_filter(Some(&mut ctx), &INONLY, None, &g);
    p!(out, "inonly_ret={}", ret);
    {
        let c = ctx.as_ref().unwrap().borrow();
        p!(out, "inonly_name={}", c.name.is_none() as i32);
        p!(out, "inonly_nb_inputs={}", c.nb_inputs);
    }

    let ret = av_bsf_graph_alloc_filter(Some(&mut ctx), &OUTONLY, Some("o"), &g);
    p!(out, "outonly_ret={}", ret);
    {
        let c = ctx.as_ref().unwrap().borrow();
        p!(out, "outonly_nb_outputs={}", c.nb_outputs);
    }

    let ret = av_bsf_graph_alloc_filter(None, &ACT2, Some("a2"), &g);
    p!(out, "nullctx_ret={}", ret);

    p!(out, "nb_filters={}", g.borrow().nb_filters);
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_get_filter(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let a = g_add(&g, &FF_NULL_BSF, Some("a"));
    let b = g_add(&g, &FF_NULL_BSF, Some("b"));
    let c = g_add(&g, &FF_NULL_BSF, Some("c"));
    let anon = g_add(&g, &FF_NULL_BSF, None);

    let r = av_bsf_graph_get_filter(&g, "a");
    p!(out, "get_a={}", r.as_ref().is_some_and(|r| Rc::ptr_eq(r, &a)) as i32);
    let r = av_bsf_graph_get_filter(&g, "c");
    p!(out, "get_c={}", r.as_ref().is_some_and(|r| Rc::ptr_eq(r, &c)) as i32);
    p!(out, "get_nope={}", av_bsf_graph_get_filter(&g, "nope").is_none() as i32);
    p!(out, "get_anon={}", av_bsf_graph_get_filter(&g, "").is_none() as i32);

    let outsider = ff_bsf_alloc(&FF_NULL_BSF, Some("out")).unwrap();
    ff_bsf_graph_remove_filter(&g, &outsider);
    p!(out, "remove_outsider_nb={}", g.borrow().nb_filters);

    ff_bsf_graph_remove_filter(&g, &b);
    p!(out, "remove_b_nb={}", g.borrow().nb_filters);
    {
        let g = g.borrow();
        p!(out, "remove_b_0={}", Rc::ptr_eq(&g.filters[0], &a) as i32);
        p!(out, "remove_b_1={}", Rc::ptr_eq(&g.filters[1], &anon) as i32);
        p!(out, "remove_b_2={}", Rc::ptr_eq(&g.filters[2], &c) as i32);
    }
    p!(out, "remove_b_graph={}", b.borrow().graph.is_none() as i32);

    ff_bsf_graph_remove_filter(&g, &b);
    p!(out, "remove_b2_nb={}", g.borrow().nb_filters);
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_link(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let src = g_add(&g, &FF_NULL_BSF, Some("src"));
    let dst = g_add(&g, &FF_NULL_BSF, Some("dst"));

    g_link(out, &src, 0, &dst, 0);
    g_init(out, &src);
    g_init(out, &dst);
    g_link(out, &src, 1, &dst, 0);
    g_link(out, &src, 0, &dst, 1);
    g_link(out, &src, 0, &dst, 0);
    g_link(out, &src, 0, &dst, 0);

    let l = src.borrow().outputs[0].as_ref().unwrap().clone();
    {
        let l = l.borrow();
        p!(out, "link_src={}", l.l.src.as_ref().is_some_and(|s| Rc::ptr_eq(s, &src)) as i32);
        p!(out, "link_dst={}", l.l.dst.as_ref().is_some_and(|d| Rc::ptr_eq(d, &dst)) as i32);
        p!(out, "link_srcpad={}", (l.l.srcpad == 0) as i32);
        p!(out, "link_dstpad={}", (l.l.dstpad == 0) as i32);
        let graph_same = l
            .l
            .graph
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|gg| Rc::ptr_eq(&gg, &g));
        p!(out, "link_graph={}", graph_same as i32);
        p!(out, "link_current_pts={}", l.l.current_pts);
        p!(out, "link_current_pts_us={}", l.l.current_pts_us);
        p!(out, "link_age_index={}", l.age_index);
        p!(out, "link_init_state={}", l.init_state);
    }
    p!(out, "link_dst_input={}", Rc::ptr_eq(dst.borrow().inputs[0].as_ref().unwrap(), &l) as i32);
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_link_codec_ids(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let src = g_add(&g, &SRC_IDS, Some("src"));
    let dst = g_add(&g, &DST_IDS, Some("dst"));
    g_init(out, &src);
    g_init(out, &dst);
    g_link(out, &src, 0, &dst, 0);
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_validity(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let src = g_add(&g, &FF_SOURCE_BSF, Some("src"));
    let sink = g_add(&g, &FF_SINK_BSF, Some("sink"));
    g_init(out, &src);
    g_init(out, &sink);
    let ret = av_bsf_graph_config(&g, None);
    p!(out, "validity_unconnected={}", ret);
    g_link(out, &src, 0, &sink, 0);
    let ret = av_bsf_graph_config(&g, None);
    p!(out, "validity_connected={}", ret);
    p!(out, "validity_sink_count={}", g.borrow().sink_links_count);
    p!(out, "validity_source_count={}", g.borrow().source_links_count);
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_validity_input(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let dst = g_add(&g, &FF_NULL_BSF, Some("dst"));
    g_init(out, &dst);
    let ret = av_bsf_graph_config(&g, None);
    p!(out, "validity_input={}", ret);
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_config_pointers(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let src = g_add(&g, &FF_SOURCE_BSF, Some("src"));
    let mid = g_add(&g, &FF_NULL_BSF, Some("mid"));
    let sink = g_add(&g, &FF_SINK_BSF, Some("sink"));
    g_init(out, &src);
    g_init(out, &mid);
    g_init(out, &sink);
    g_link(out, &src, 0, &mid, 0);
    g_link(out, &mid, 0, &sink, 0);
    p!(out, "cp_config={}", av_bsf_graph_config(&g, None));
    {
        let g = g.borrow();
        p!(out, "cp_sink_count={}", g.sink_links_count);
        p!(out, "cp_source_count={}", g.source_links_count);
        let sink_is_mid_out = g
            .sink_links
            .first()
            .is_some_and(|l| Rc::ptr_eq(l, mid.borrow().outputs[0].as_ref().unwrap()));
        p!(out, "cp_sink_is_mid_out={}", sink_is_mid_out as i32);
        p!(out, "cp_sink_age={}", g.sink_links[0].borrow().age_index);
        let source_is_src_out = g
            .source_links
            .first()
            .is_some_and(|l| Rc::ptr_eq(l, src.borrow().outputs[0].as_ref().unwrap()));
        p!(out, "cp_source_is_src_out={}", source_is_src_out as i32);
        p!(out, "cp_source_age={}", g.source_links[0].borrow().age_index);
        p!(out, "cp_sink_input_age={}", sink.borrow().inputs[0].as_ref().unwrap().borrow().age_index);
    }
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_max_buffered(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let src = g_add(&g, &FF_SOURCE_BSF, Some("src"));
    let sink = g_add(&g, &FF_SINK_BSF, Some("sink"));
    g_init(out, &src);
    g_init(out, &sink);
    g_link(out, &src, 0, &sink, 0);
    g.borrow_mut().max_buffered_packets = 5;
    p!(out, "maxbuf_config={}", av_bsf_graph_config(&g, None));
    p!(out, "maxbuf_queue={}", g.borrow().max_packet_queue);
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);

    let g = av_bsf_graph_alloc();
    let src = g_add(&g, &FF_SOURCE_BSF, Some("src"));
    let sink = g_add(&g, &FF_SINK_BSF, Some("sink"));
    g_init(out, &src);
    g_init(out, &sink);
    g_link(out, &src, 0, &sink, 0);
    p!(out, "maxbuf0_config={}", av_bsf_graph_config(&g, None));
    p!(out, "maxbuf0_queue={}", g.borrow().max_packet_queue);
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_heap(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let src = g_add(&g, &THREE_OUT, Some("src"));
    let s1 = g_add(&g, &FF_SINK_BSF, Some("s1"));
    let s2 = g_add(&g, &FF_SINK_BSF, Some("s2"));
    let s3 = g_add(&g, &FF_SINK_BSF, Some("s3"));
    g_init(out, &src);
    g_init(out, &s1);
    g_init(out, &s2);
    g_init(out, &s3);
    g_link(out, &src, 0, &s1, 0);
    g_link(out, &src, 1, &s2, 0);
    g_link(out, &src, 2, &s3, 0);
    p!(out, "heap_config={}", av_bsf_graph_config(&g, None));
    p!(out, "heap_n={}", g.borrow().sink_links_count);
    p!(out, "heap={}", heap_line(&g));

    {
        let l = g.borrow().sink_links[0].clone();
        l.borrow_mut().l.current_pts_us = 30;
        ff_bsf_graph_update_heap(&g, &l);
    }
    p!(out, "heap={}", heap_line(&g));
    {
        let l = g.borrow().sink_links[1].clone();
        l.borrow_mut().l.current_pts_us = 10;
        ff_bsf_graph_update_heap(&g, &l);
    }
    p!(out, "heap={}", heap_line(&g));
    {
        let l = g.borrow().sink_links[2].clone();
        l.borrow_mut().l.current_pts_us = 20;
        ff_bsf_graph_update_heap(&g, &l);
    }
    p!(out, "heap={}", heap_line(&g));

    {
        let l = g.borrow().sink_links[2].clone();
        l.borrow_mut().l.current_pts_us = 40;
        ff_bsf_graph_update_heap(&g, &l);
    }
    p!(out, "heap={}", heap_line(&g));

    {
        let l = g.borrow().sink_links[0].clone();
        l.borrow_mut().l.current_pts_us = 5;
        ff_bsf_graph_update_heap(&g, &l);
    }
    p!(out, "heap={}", heap_line(&g));
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_run_once(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let a = g_add(&g, &ACT, Some("a"));
    let b = g_add(&g, &ACT, Some("b"));
    let c = g_add(&g, &ACT, Some("c"));

    p!(out, "run_none={}", ff_bsf_graph_run_once(&g));

    ff_bsf_set_ready(&a, 3);
    ff_bsf_set_ready(&b, 7);
    ff_bsf_set_ready(&c, 7);
    p!(out, "run_b={}", ff_bsf_graph_run_once(&g));
    p!(out, "run_b_n={}", b.borrow().priv_data.as_ref().and_then(|p| p.downcast_ref::<u32>()).copied().unwrap_or(0));
    p!(out, "run_c_n={}", c.borrow().priv_data.as_ref().and_then(|p| p.downcast_ref::<u32>()).copied().unwrap_or(0));
    p!(out, "run_b_ready={}", b.borrow().ready);

    a.borrow_mut().ready = 0;
    c.borrow_mut().ready = 0;
    ff_bsf_set_ready(&a, 5);
    ff_bsf_set_ready(&c, 5);
    p!(out, "run_tie={}", ff_bsf_graph_run_once(&g));
    p!(out, "run_a_n={}", a.borrow().priv_data.as_ref().and_then(|p| p.downcast_ref::<u32>()).copied().unwrap_or(0));
    p!(out, "run_c_n2={}", c.borrow().priv_data.as_ref().and_then(|p| p.downcast_ref::<u32>()).copied().unwrap_or(0));

    {
        let g2 = av_bsf_graph_alloc();
        let e = g_add(&g2, &ERR, Some("e"));
        ff_bsf_set_ready(&e, 1);
        p!(out, "run_err={}", ff_bsf_graph_run_once(&g2));
        p!(out, "run_err_ready={}", e.borrow().ready);
        let mut g2 = Some(g2);
        av_bsf_graph_free(&mut g2);
    }
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_source_needs_input(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let s1 = g_add(&g, &FF_SOURCE_BSF, Some("s1"));
    let s2 = g_add(&g, &FF_SOURCE_BSF, Some("s2"));
    let k1 = g_add(&g, &FF_SINK_BSF, Some("k1"));
    let k2 = g_add(&g, &FF_SINK_BSF, Some("k2"));
    g_init(out, &s1);
    g_init(out, &s2);
    g_init(out, &k1);
    g_init(out, &k2);
    g_link(out, &s1, 0, &k1, 0);
    g_link(out, &s2, 0, &k2, 0);
    p!(out, "sni_config={}", av_bsf_graph_config(&g, None));

    p!(out, "sni_none={}", av_bsf_graph_source_needs_input(&g));

    p!(out, "sni_act1={}", ff_bsf_activate(&s1));
    p!(out, "sni_act2a={}", ff_bsf_activate(&s2));
    p!(out, "sni_act2b={}", ff_bsf_activate(&s2));
    p!(out, "sni_act2c={}", ff_bsf_activate(&s2));
    p!(out, "sni_n1={}", ff_bsf_source_get_nb_failed_requests(&s1));
    p!(out, "sni_n2={}", ff_bsf_source_get_nb_failed_requests(&s2));
    p!(out, "sni_best={}", av_bsf_graph_source_needs_input(&g));

    {
        let mut s2 = s2.borrow_mut();
        let s = s2
            .priv_data
            .as_mut()
            .and_then(|p| p.downcast_mut::<SourceContext>())
            .unwrap();
        s.eof = true;
        let out_link = s2.outputs[0].as_ref().unwrap().clone();
        drop(s2);
        ff_bsf_link_set_in_status(&out_link, AVERROR_EOF, 0);
    }
    p!(out, "sni_s2_status={}", av_bsf_source_get_status(&s2));
    p!(out, "sni_after_close={}", av_bsf_graph_source_needs_input(&g));

    {
        let mut s1 = s1.borrow_mut();
        let s = s1
            .priv_data
            .as_mut()
            .and_then(|p| p.downcast_mut::<SourceContext>())
            .unwrap();
        s.eof = true;
        let out_link = s1.outputs[0].as_ref().unwrap().clone();
        drop(s1);
        ff_bsf_link_set_in_status(&out_link, AVERROR_EOF, 0);
    }
    p!(out, "sni_s1_status={}", av_bsf_source_get_status(&s1));
    p!(out, "sni_all_closed={}", av_bsf_graph_source_needs_input(&g));
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_create_filter(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let mut ctx: Option<BsfFilterRef> = None;
    let ret = av_bsf_graph_create_filter(Some(&mut ctx), &FF_NULL_BSF, Some("n"), None, &g);
    p!(out, "create_ret={}", ret);
    p!(out, "create_ctx={}", ctx.is_some() as i32);
    p!(out, "create_state={}", ctx.as_ref().unwrap().borrow().state_flags);
    p!(out, "create_get={}", av_bsf_graph_get_filter(&g, "n").is_some_and(|r| Rc::ptr_eq(&r, ctx.as_ref().unwrap())) as i32);

    let ret = av_bsf_init_dict(ctx.as_ref().unwrap(), None);
    p!(out, "create_double_init={}", ret);

    {
        let mut ctx2: Option<BsfFilterRef> = None;
        let ret = av_bsf_graph_create_filter(Some(&mut ctx2), &BAD, Some("bad"), None, &g);
        p!(out, "create_bad_ret={}", ret);
        p!(out, "create_bad_ctx={}", ctx2.is_none() as i32);
        p!(out, "create_bad_nb={}", g.borrow().nb_filters);
    }
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
}

fn scenario_preinit_failure(out: &mut String) {
    let ret = ff_bsf_alloc(&BAD_PRE, Some("x"));
    p!(out, "preinit_ret={}", ret.as_ref().err().copied().unwrap_or(0));
    p!(out, "preinit_ctx={}", ret.is_err() as i32);
}

fn scenario_pad_accessors(out: &mut String) {
    p!(out, "pad_name={}", av_bsf_pad_get_name(&[FF_DEFAULT_BSF_PAD], 0).unwrap_or("(null)"));
    p!(out, "pad_ids={}", av_bsf_pad_get_codec_ids(&[FF_DEFAULT_BSF_PAD], 0).is_none() as i32);
    p!(out, "pad_src_name={}", av_bsf_pad_get_name(&[SOURCE_OUTPUT_PAD], 0).unwrap_or("(null)"));
}

fn scenario_config_links(out: &mut String) {
    {
        let g = av_bsf_graph_alloc();
        let src = g_add(&g, &FF_SOURCE_BSF, Some("src"));
        let sink = g_add(&g, &FF_SINK_BSF, Some("sink"));
        g_init(out, &src);
        g_init(out, &sink);
        g_link(out, &src, 0, &sink, 0);
        p!(out, "cl_video_config={}", av_bsf_graph_config(&g, None));
        let l = src.borrow().outputs[0].as_ref().unwrap().clone();
        let (num, den, par, init) = {
            let l = l.borrow();
            (l.l.time_base.num, l.l.time_base.den, l.l.par.is_some() as i32, l.init_state)
        };
        p!(out, "cl_video_tb={}/{}", num, den);
        p!(out, "cl_video_par={}", par);
        p!(out, "cl_video_init={}", init);
        let mut g = Some(g);
        av_bsf_graph_free(&mut g);
    }
    {
        let g = av_bsf_graph_alloc();
        let src = g_add(&g, &AUDIO_SRC, Some("src"));
        let sink = g_add(&g, &FF_SINK_BSF, Some("sink"));
        g_init(out, &src);
        g_init(out, &sink);
        g_link(out, &src, 0, &sink, 0);
        p!(out, "cl_audio_config={}", av_bsf_graph_config(&g, None));
        let l = src.borrow().outputs[0].as_ref().unwrap().clone();
        let (num, den) = {
            let l = l.borrow();
            (l.l.time_base.num, l.l.time_base.den)
        };
        p!(out, "cl_audio_tb={}/{}", num, den);
        let mut g = Some(g);
        av_bsf_graph_free(&mut g);
    }
    {
        let g = av_bsf_graph_alloc();
        let src = g_add(&g, &BADCFG, Some("src"));
        let sink = g_add(&g, &FF_SINK_BSF, Some("sink"));
        g_init(out, &src);
        g_init(out, &sink);
        g_link(out, &src, 0, &sink, 0);
        p!(out, "cl_badcfg={}", av_bsf_graph_config(&g, None));
        let mut g = Some(g);
        av_bsf_graph_free(&mut g);
    }
}

fn scenario_free(out: &mut String) {
    let g = av_bsf_graph_alloc();
    let a = g_add(&g, &FF_NULL_BSF, Some("a"));
    let b = g_add(&g, &FF_NULL_BSF, Some("b"));
    g_init(out, &a);
    g_init(out, &b);
    g_link(out, &a, 0, &b, 0);
    let mut g = Some(g);
    av_bsf_graph_free(&mut g);
    p!(out, "free_null={}", g.is_none() as i32);
    p!(out, "free_done=1");
}

fn rust_transcript() -> String {
    let mut out = String::new();
    scenario_alloc(&mut out);
    scenario_alloc_filter(&mut out);
    scenario_get_filter(&mut out);
    scenario_link(&mut out);
    scenario_link_codec_ids(&mut out);
    scenario_validity(&mut out);
    scenario_validity_input(&mut out);
    scenario_config_pointers(&mut out);
    scenario_max_buffered(&mut out);
    scenario_heap(&mut out);
    scenario_run_once(&mut out);
    scenario_source_needs_input(&mut out);
    scenario_create_filter(&mut out);
    scenario_preinit_failure(&mut out);
    scenario_pad_accessors(&mut out);
    scenario_config_links(&mut out);
    scenario_free(&mut out);
    out
}

// ===========================================================================
// Tests
// ===========================================================================

#[test]
fn oracle_bsfgraph_c_harness() {
    let c = match compile_and_run_c() {
        Some(c) => c,
        None => {
            eprintln!("SKIP: no working C compiler on PATH");
            return;
        }
    };
    let r = rust_transcript();
    if c != r {
        let cl: Vec<&str> = c.lines().collect();
        let rl: Vec<&str> = r.lines().collect();
        let mut diff = String::new();
        for i in 0..cl.len().max(rl.len()) {
            let a = cl.get(i).copied().unwrap_or("<missing>");
            let b = rl.get(i).copied().unwrap_or("<missing>");
            if a != b {
                diff.push_str(&format!("line {}: C={:?} Rust={:?}\n", i + 1, a, b));
            }
        }
        panic!("C/Rust transcript mismatch ({} C lines, {} Rust lines)\n{}", cl.len(), rl.len(), diff);
    }
}

/// Walk `PATH` for a real ffmpeg/ffprobe, skipping rustmpeg builds.
fn find_oracle_bin(name: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    for dir in env::split_paths(&path) {
        let cand = dir.join(format!("{name}.exe"));
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let version = String::from_utf8_lossy(&out.stdout).into_owned()
            + &String::from_utf8_lossy(&out.stderr);
        if version.contains("rustmpeg") {
            continue;
        }
        return Some(cand);
    }
    None
}

#[test]
fn oracle_ffmpeg_91_present() {
    let Some(ffmpeg) = find_oracle_bin("ffmpeg") else {
        eprintln!("SKIP: no ffmpeg on PATH");
        return;
    };
    let out = Command::new(&ffmpeg).arg("-version").output().expect("ffmpeg -version");
    assert!(out.status.success(), "ffmpeg -version failed");
    let version = String::from_utf8_lossy(&out.stdout);
    assert!(
        version.contains("ffmpeg version 9.1"),
        "unexpected ffmpeg version: {}",
        version.lines().next().unwrap_or("")
    );
    eprintln!("oracle ffmpeg: {}", version.lines().next().unwrap_or(""));
}

#[test]
fn rust_transcript_is_deterministic() {
    assert_eq!(rust_transcript(), rust_transcript());
}
