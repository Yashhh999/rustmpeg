/*
 * C oracle harness for libavfilter/buffersrc.c (FFmpeg release/9.1).
 *
 * The verbatim upstream libavfilter/buffersrc.c (downloaded from
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/buffersrc.c,
 * commit 08fe207, kept next to this file as buffersrc.c) is #included so
 * the harness can drive the file-static init_video/init_audio/
 * query_formats/config_props/activate/push_frame functions and the private
 * BufferSourceContext directly. The buffer/abuffer sources are also driven
 * through real buffer/abuffer -> buffersink/abuffersink graphs. The
 * stdout blob is the ORACLE string embedded in
 * ../oracle_filter_buffersrc.rs; replaying it against the Rust port
 * (crates/rustmpeg-filter/src/buffersrc.rs) and comparing byte-for-byte
 * is a bit-exact differential test.
 *
 * Build (from this directory; the binary is kept out of the source tree;
 * paths match the swarm image, FFmpeg 9.1 configured
 * --disable-asm --enable-static --disable-shared --disable-debug):
 *
 *   mkdir -p /tmp/opencode/buffersrc_harness
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9/libavfilter \
 *       -o /tmp/opencode/buffersrc_harness/harness harness.c \
 *       -Wl,--start-group \
 *       /home/vscode/ffmpeg9/libavfilter/libavfilter.a \
 *       /home/vscode/ffmpeg9/libavutil/libavutil.a \
 *       /home/vscode/ffmpeg9/libswresample/libswresample.a \
 *       /home/vscode/ffmpeg9/libavcodec/libavcodec.a \
 *       /home/vscode/ffmpeg9/libavformat/libavformat.a \
 *       /home/vscode/ffmpeg9/libavdevice/libavdevice.a \
 *       /home/vscode/ffmpeg9/libswscale/libswscale.a \
 *       -Wl,--end-group -lm -lpthread -lz -lbz2 -lcurl -llzma
 *
 * Run and regenerate the fixture (726 lines):
 *   /tmp/opencode/buffersrc_harness/harness > ../fixtures/oracle_filter_buffersrc.txt
 *
 * Determinism rules:
 *   - no pointer values are ever printed (ASLR);
 *   - every frame payload is a single manually allocated AVBufferRef
 *     filled with a fixed (i * mul + add) byte pattern; only buf[0] is
 *     dumped, never linesize padding, so the Rust port's allocator
 *     alignment cannot leak into the transcript;
 *   - av_log output goes to stderr (suppressed with AV_LOG_QUIET) and is
 *     never part of the transcript.
 *
 * Modeling notes (mirrored by the Rust port's module docs):
 *   - Sections 1-11 and 15 drive the static functions on a manually
 *     zeroed AVFilterContext (time_base 0/0, one zeroed output link whose
 *     AVFilterLink is embedded at offset 0 of a FilterLinkInternal, with a
 *     dummy self dst so ff_filter_set_ready()/filter_unblock() are safe).
 *     The zeroed time_base matters: av_q2d(0/0) is NaN and NaN <= 0 is
 *     false, so init_video accepts a 0/0 time base (init_video.tb0=0).
 *   - Sections 12-14 and 16-17 use real graphs created with
 *     avfilter_graph_create_filter (filters must be initialized before
 *     avfilter_link). The buffersink/abuffersink destination carries
 *     FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS, which is why a 32x24 yuv444p
 *     frame added with AV_BUFFERSRC_FLAG_NO_CHECK_FORMAT to a 16x12
 *     yuv420p link is accepted (wf.nocheck=0).
 *   - The AVOption dump prints ".const=" for AV_OPT_TYPE_CONST, ".dbl="
 *     for the floating-point union members and ".i64=" otherwise; the
 *     range/alpha/chroma const options have min=max=0 while the
 *     colorspace consts have INT_MIN/INT_MAX.
 *   - query_formats config lists that the C leaves NULL are printed as
 *     -1 (an empty Rust Vec mirrors NULL).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <float.h>

#include "libavutil/channel_layout.h"
#include "libavutil/frame.h"
#include "libavutil/hwcontext.h"
#include "libavutil/internal.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/samplefmt.h"
#include "libavutil/timestamp.h"
#include "libavutil/avassert.h"
#include "libavutil/common.h"
#include "libavutil/error.h"
#include "libavutil/rational.h"
#include "libavutil/log.h"

#include "libavfilter/avfilter.h"
#include "libavfilter/avfilter_internal.h"
#include "libavfilter/buffersrc.h"
#include "libavfilter/buffersink.h"
#include "libavfilter/filters.h"
#include "libavfilter/formats.h"
#include "libavfilter/framequeue.h"
#include "libavfilter/video.h"

#include "buffersrc.c"

extern const FFFilter ff_vsink_buffer;
extern const FFFilter ff_asink_abuffer;

/* Zeroed-context model for the direct static-function sections: the C
 * harness drives init_video/init_audio/query_formats/config_props/activate
 * on a manually zeroed AVFilterContext (time_base 0/0, one zeroed output
 * link), matching the standalone Rust model. */
static AVFilterContext *make_direct_ctx(const FFFilter *ff, const char *name)
{
    /* Full FFFilterContext: ff_filter_set_ready()/filter_unblock() write
     * the internal ready/frame_blocked_in fields. */
    FFFilterContext *ffi = av_mallocz(sizeof(*ffi));
    AVFilterContext *ctx = &ffi->p;
    ctx->av_class = avfilter_get_class();
    ctx->filter = &ff->p;
    ctx->priv = av_mallocz(ff->priv_size);
    ctx->name = av_strdup(name);
    ctx->nb_outputs = ff->nb_outputs;
    ctx->outputs = av_calloc(ff->nb_outputs, sizeof(*ctx->outputs));
    for (unsigned i = 0; i < ff->nb_outputs; i++) {
        /* The AVFilterLink must be embedded at offset 0 of a
         * FilterLinkInternal (ff_link_internal/ff_filter_link cast the
         * public link pointer to the internal structs). */
        FilterLinkInternal *li = av_mallocz(sizeof(*li));
        ctx->outputs[i] = &li->l.pub;
        ctx->outputs[i]->src = ctx;
        ctx->outputs[i]->dst = ctx; /* dummy dst for ff_filter_set_ready */
        ctx->outputs[i]->srcpad = (AVFilterPad *)&ff->p.outputs[i];
        ctx->outputs[i]->type = ff->p.outputs[i].type;
    }
    return ctx;
}

static void free_direct_ctx(AVFilterContext *ctx)
{
    for (unsigned i = 0; i < ctx->nb_outputs; i++)
        av_free(ctx->outputs[i]);
    av_freep(&ctx->outputs);
    av_freep(&ctx->priv);
    av_freep(&ctx->name);
    av_free(ctx);
}


/* ------------------------------------------------------------------ print */

static void pi(const char *k, int v)      { printf("%s=%d\n", k, v); }
static void pi64(const char *k, int64_t v){ printf("%s=%" PRId64 "\n", k, v); }
static void pu64(const char *k, uint64_t v){ printf("%s=%" PRIX64 "\n", k, v); }
static void pg(const char *k, double v)   { printf("%s=%.17g\n", k, v); }
static void pstr(const char *k, const char *v){ printf("%s=%s\n", k, v); }
static void phex(const char *k, const uint8_t *d, size_t n)
{
    printf("%s=", k);
    for (size_t i = 0; i < n; i++) printf("%02x", d[i]);
    printf("\n");
}

/* ----------------------------------------------------------------- frames */

static AVFrame *video_frame(int64_t pts, int colorspace, int mul, int add)
{
    AVFrame *f = av_frame_alloc();
    f->width = 16;
    f->height = 12;
    f->format = AV_PIX_FMT_YUV420P;
    f->pts = pts;
    f->duration = 1;
    f->colorspace = colorspace;
    AVBufferRef *buf = av_buffer_alloc(2304);
    for (int i = 0; i < 2304; i++) buf->data[i] = (uint8_t)(i * mul + add);
    f->buf[0] = buf;
    f->data[0] = buf->data;
    return f;
}

static AVFrame *video_frame_444(int64_t pts, int mul, int add)
{
    AVFrame *f = av_frame_alloc();
    f->width = 32;
    f->height = 24;
    f->format = AV_PIX_FMT_YUV444P;
    f->pts = pts;
    f->duration = 1;
    AVBufferRef *buf = av_buffer_alloc(3328);
    for (int i = 0; i < 3328; i++) buf->data[i] = (uint8_t)(i * mul + add);
    f->buf[0] = buf;
    f->data[0] = buf->data;
    return f;
}

static AVFrame *audio_frame(int64_t pts, int mul, int add)
{
    AVFrame *f = av_frame_alloc();
    f->format = AV_SAMPLE_FMT_S16;
    f->sample_rate = 48000;
    f->nb_samples = 4;
    f->pts = pts;
    av_channel_layout_default(&f->ch_layout, 2);
    AVBufferRef *buf = av_buffer_alloc(160);
    for (int i = 0; i < 160; i++) buf->data[i] = (uint8_t)(i * mul + add);
    f->buf[0] = buf;
    f->data[0] = buf->data;
    return f;
}

static void dump_frame(const char *tag, const AVFrame *f)
{
    char k[128];
    sprintf(k, "%s.pts", tag);          pi64(k, f->pts);
    sprintf(k, "%s.duration", tag);     pi64(k, f->duration);
    sprintf(k, "%s.width", tag);        pi(k, f->width);
    sprintf(k, "%s.height", tag);       pi(k, f->height);
    sprintf(k, "%s.format", tag);       pi(k, f->format);
    sprintf(k, "%s.colorspace", tag);   pi(k, f->colorspace);
    sprintf(k, "%s.color_range", tag);  pi(k, f->color_range);
    sprintf(k, "%s.alpha_mode", tag);   pi(k, f->alpha_mode);
    sprintf(k, "%s.chroma_location", tag); pi(k, f->chroma_location);
    sprintf(k, "%s.sample_rate", tag);  pi(k, f->sample_rate);
    sprintf(k, "%s.nb_samples", tag);   pi(k, f->nb_samples);
    sprintf(k, "%s.ch.nb", tag);        pi(k, f->ch_layout.nb_channels);
    sprintf(k, "%s.ch.order", tag);     pi(k, f->ch_layout.order);
    sprintf(k, "%s.ch.mask", tag);      pu64(k, f->ch_layout.u.mask);
    sprintf(k, "%s.sar.num", tag);      pi(k, f->sample_aspect_ratio.num);
    sprintf(k, "%s.sar.den", tag);      pi(k, f->sample_aspect_ratio.den);
    sprintf(k, "%s.tb.num", tag);       pi(k, f->time_base.num);
    sprintf(k, "%s.tb.den", tag);       pi(k, f->time_base.den);
    sprintf(k, "%s.nb_side_data", tag); pi(k, f->nb_side_data);
    sprintf(k, "%s.buf0_size", tag);
    if (f->buf[0]) {
        pi(k, f->buf[0]->size);
        sprintf(k, "%s", tag);
        phex(k, f->buf[0]->data, f->buf[0]->size);
    } else {
        pi(k, -1);
    }
}

/* --------------------------------------------------------------- sections */

static void sec1(void)
{
    AVBufferSrcParameters *par = av_buffersrc_parameters_alloc();
    pi("alloc.format", par->format);
    pi("alloc.color_range", par->color_range);
    pi("alloc.color_space", par->color_space);
    pi("alloc.alpha_mode", par->alpha_mode);
    pi("alloc.chroma_location", par->chroma_location);
    pi("alloc.nb_side_data", par->nb_side_data);
    pi64("alloc.time_base.num", par->time_base.num);
    pi64("alloc.time_base.den", par->time_base.den);
    av_free(par);
}

static void dump_opt(const char *prefix, int i, const AVOption *o)
{
    char k[128];
    sprintf(k, "%s.%d.name", prefix, i);  pstr(k, o->name);
    sprintf(k, "%s.%d.type", prefix, i);  pi(k, o->type);
    sprintf(k, "%s.%d.min", prefix, i);   pg(k, o->min);
    sprintf(k, "%s.%d.max", prefix, i);   pg(k, o->max);
    sprintf(k, "%s.%d.flags", prefix, i); pi(k, o->flags);
    sprintf(k, "%s.%d.unit", prefix, i);  pstr(k, o->unit ? o->unit : "(null)");
    if (o->type == AV_OPT_TYPE_CONST) {
        sprintf(k, "%s.%d.const", prefix, i); pi64(k, o->default_val.i64);
    } else if (o->type == AV_OPT_TYPE_RATIONAL ||
               o->type == AV_OPT_TYPE_DOUBLE ||
               o->type == AV_OPT_TYPE_FLOAT) {
        sprintf(k, "%s.%d.dbl", prefix, i); pg(k, o->default_val.dbl);
    } else {
        sprintf(k, "%s.%d.i64", prefix, i); pi64(k, o->default_val.i64);
    }
}

static void sec2(void)
{
    for (int i = 0; buffer_options[i].name; i++) dump_opt("bopt", i, &buffer_options[i]);
    for (int i = 0; abuffer_options[i].name; i++) dump_opt("aopt", i, &abuffer_options[i]);
    pstr("buffer_class.name", buffer_class.class_name);
    pi("buffer_class.version", buffer_class.version);
    pi("buffer_class.category", buffer_class.category);
    pstr("abuffer_class.name", abuffer_class.class_name);
    pstr("ff_vsrc_buffer.name", ff_vsrc_buffer.p.name);
    pstr("ff_vsrc_buffer.desc", ff_vsrc_buffer.p.description);
    pi("ff_vsrc_buffer.nb_outputs", ff_vsrc_buffer.nb_outputs);
    pstr("ff_vsrc_buffer.out0.name", ff_vsrc_buffer.p.outputs[0].name);
    pi("ff_vsrc_buffer.out0.type", ff_vsrc_buffer.p.outputs[0].type);
    pstr("ff_asrc_abuffer.name", ff_asrc_abuffer.p.name);
    pi("ff_asrc_abuffer.out0.type", ff_asrc_abuffer.p.outputs[0].type);
}

static void sec3(void)
{
    AVFilterContext *ctx = make_direct_ctx(&ff_vsrc_buffer, "src");
    BufferSourceContext *c = ctx->priv;
    pi("init_video.none", init_video(ctx));
    c->pix_fmt = AV_PIX_FMT_YUV420P;
    pi("init_video.wh0", init_video(ctx));
    c->w = 16;
    c->h = 12;
    pi("init_video.tb0", init_video(ctx));
    c->time_base = (AVRational){ 1, 25 };
    pi("init_video.ok", init_video(ctx));
    pi("init_video.warning_limit", c->warning_limit);

    AVFilterContext *ctx2 = make_direct_ctx(&ff_vsrc_buffer, "src2");
    BufferSourceContext *c2 = ctx2->priv;
    c2->pix_fmt = AV_PIX_FMT_VAAPI;
    c2->w = 16;
    c2->h = 12;
    c2->time_base = (AVRational){ 1, 25 };
    pi("init_video.hwaccel", init_video(ctx2));
    free_direct_ctx(ctx);
    free_direct_ctx(ctx2);
}

static void sec4(void)
{
    AVFilterContext *ctx = make_direct_ctx(&ff_asrc_abuffer, "src");
    BufferSourceContext *s = ctx->priv;
    pi("init_audio.none", init_audio(ctx));
    s->sample_fmt = AV_SAMPLE_FMT_S16;
    pi("init_audio.noch", init_audio(ctx));
    s->channels = 2;
    pi("init_audio.norate", init_audio(ctx));
    s->sample_rate = 44100;
    pi("init_audio.ok", init_audio(ctx));
    pi("init_audio.tb.num", s->time_base.num);
    pi("init_audio.tb.den", s->time_base.den);
    pi("init_audio.ch_layout.order", s->ch_layout.order);
    pi("init_audio.ch_layout.nb", s->ch_layout.nb_channels);
    pi("init_audio.warning_limit", s->warning_limit);

    AVFilterContext *ctx2 = make_direct_ctx(&ff_asrc_abuffer, "src2");
    BufferSourceContext *s2 = ctx2->priv;
    s2->sample_fmt = AV_SAMPLE_FMT_S16;
    s2->sample_rate = 44100;
    av_channel_layout_default(&s2->ch_layout, 2);
    s2->channels = 1;
    pi("init_audio.mismatch", init_audio(ctx2));

    AVFilterContext *ctx3 = make_direct_ctx(&ff_asrc_abuffer, "src3");
    BufferSourceContext *s3 = ctx3->priv;
    s3->sample_fmt = AV_SAMPLE_FMT_S16;
    s3->sample_rate = 48000;
    av_channel_layout_default(&s3->ch_layout, 6);
    pi("init_audio.layout_only", init_audio(ctx3));
    pi("init_audio.layout_only.ch", s3->channels);
    char buf[128];
    av_channel_layout_describe(&s3->ch_layout, buf, sizeof(buf));
    pstr("init_audio.layout_only.desc", buf);
    free_direct_ctx(ctx);
    free_direct_ctx(ctx2);
    free_direct_ctx(ctx3);
}

static void sec5(void)
{
    AVFilterContext *ctx = make_direct_ctx(&ff_vsrc_buffer, "src");
    AVBufferSrcParameters *p = av_buffersrc_parameters_alloc();
    p->format = AV_PIX_FMT_YUV444P;
    p->time_base = (AVRational){ 1, 30 };
    p->width = 32;
    p->height = 24;
    p->sample_aspect_ratio = (AVRational){ 4, 3 };
    p->frame_rate = (AVRational){ 25, 1 };
    p->color_space = AVCOL_SPC_BT709;
    p->color_range = AVCOL_RANGE_JPEG;
    p->alpha_mode = AVALPHA_MODE_STRAIGHT;
    p->chroma_location = AVCHROMA_LOC_CENTER;
    BufferSourceContext *s = ctx->priv;
    pi("pset.video", av_buffersrc_parameters_set(ctx, p));
    pi("pset.video.pix_fmt", s->pix_fmt);
    pi("pset.video.prev_pix_fmt", s->prev_pix_fmt);
    pi("pset.video.w", s->w);
    pi("pset.video.prev_w", s->prev_w);
    pi("pset.video.h", s->h);
    pi("pset.video.prev_h", s->prev_h);
    pi("pset.video.tb.num", s->time_base.num);
    pi("pset.video.tb.den", s->time_base.den);
    pi("pset.video.sar.num", s->pixel_aspect.num);
    pi("pset.video.sar.den", s->pixel_aspect.den);
    pi("pset.video.fr.num", s->frame_rate.num);
    pi("pset.video.fr.den", s->frame_rate.den);
    pi("pset.video.csp", s->color_space);
    pi("pset.video.range", s->color_range);
    pi("pset.video.alpha", s->alpha_mode);
    pi("pset.video.chroma", s->chroma_location);

    AVBufferSrcParameters *p2 = av_buffersrc_parameters_alloc();
    p2->width = 64;
    pi("pset.video2", av_buffersrc_parameters_set(ctx, p2));
    pi("pset.video2.pix_fmt", s->pix_fmt);
    pi("pset.video2.w", s->w);
    pi("pset.video2.h", s->h);
    pi("pset.video2.tb.num", s->time_base.num);
    av_free(p);
    av_free(p2);
    free_direct_ctx(ctx);
}

static void sec6(void)
{
    AVFilterContext *ctx = make_direct_ctx(&ff_asrc_abuffer, "src");
    AVBufferSrcParameters *p = av_buffersrc_parameters_alloc();
    p->format = AV_SAMPLE_FMT_S16P;
    p->time_base = (AVRational){ 1, 48000 };
    p->sample_rate = 48000;
    av_channel_layout_default(&p->ch_layout, 2);
    BufferSourceContext *s = ctx->priv;
    pi("pset.audio", av_buffersrc_parameters_set(ctx, p));
    pi("pset.audio.fmt", s->sample_fmt);
    pi("pset.audio.rate", s->sample_rate);
    pi("pset.audio.tb.num", s->time_base.num);
    pi("pset.audio.ch.nb", s->ch_layout.nb_channels);
    pi("pset.audio.ch.order", s->ch_layout.order);
    pu64("pset.audio.ch.mask", s->ch_layout.u.mask);
    av_free(p);
    free_direct_ctx(ctx);
}

static void sec7(void)
{
    AVFilterContext *ctx = make_direct_ctx(&ff_vsrc_buffer, "src");
    ctx->outputs[0]->type = AVMEDIA_TYPE_UNKNOWN;
    AVBufferSrcParameters *p = av_buffersrc_parameters_alloc();
    pi("pset.bug", av_buffersrc_parameters_set(ctx, p));
    av_free(p);
    free_direct_ctx(ctx);
}

static void dump_formats(const char *count_key, const char *val_prefix, AVFilterFormats *f)
{
    char k[128];
    if (count_key[0]) {
        pi(count_key, f ? f->nb_formats : -1);
    }
    if (!f)
        return;
    for (int i = 0; i < f->nb_formats; i++) {
        sprintf(k, "%s%d", val_prefix, i);
        pi(k, f->formats[i]);
    }
}

static void sec8(void)
{
    AVFilterContext *ctx = make_direct_ctx(&ff_vsrc_buffer, "src");
    BufferSourceContext *c = ctx->priv;

    c->pix_fmt = AV_PIX_FMT_YUV420P;
    c->color_space = AVCOL_SPC_BT709;
    c->color_range = AVCOL_RANGE_UNSPECIFIED;
    c->chroma_location = AVCHROMA_LOC_LEFT;
    AVFilterFormatsConfig *cfg_out_arr[1];
    AVFilterFormatsConfig cfg_out;
    memset(&cfg_out, 0, sizeof(cfg_out));
    cfg_out_arr[0] = &cfg_out;
    pi("qf.video", query_formats(ctx, NULL, cfg_out_arr));
    dump_formats("qf.video.formats", "qf.video.fmt", cfg_out.formats);
    dump_formats("qf.video.csp", "qf.video.cspv", cfg_out.color_spaces);
    dump_formats("qf.video.range", "qf.video.rv", cfg_out.color_ranges);
    dump_formats("qf.video.alpha", "", cfg_out.alpha_modes);
    dump_formats("qf.video.chroma", "qf.video.chv", cfg_out.chroma_locations);
    /* free the configs' lists */
    ff_formats_unref(&cfg_out.formats);
    ff_formats_unref(&cfg_out.color_spaces);
    ff_formats_unref(&cfg_out.color_ranges);
    ff_formats_unref(&cfg_out.alpha_modes);
    ff_formats_unref(&cfg_out.chroma_locations);

    AVFilterContext *ctx2 = make_direct_ctx(&ff_vsrc_buffer, "src2");
    BufferSourceContext *c2 = ctx2->priv;
    c2->pix_fmt = AV_PIX_FMT_YUVJ420P;
    c2->color_range = AVCOL_RANGE_UNSPECIFIED;
    AVFilterFormatsConfig cfg2;
    memset(&cfg2, 0, sizeof(cfg2));
    cfg_out_arr[0] = &cfg2;
    pi("qf.yuvj", query_formats(ctx2, NULL, cfg_out_arr));
    dump_formats("", "qf.yuvj.rv", cfg2.color_ranges);
    ff_formats_unref(&cfg2.formats);
    ff_formats_unref(&cfg2.color_ranges);

    AVFilterContext *ctx3 = make_direct_ctx(&ff_vsrc_buffer, "src3");
    BufferSourceContext *c3 = ctx3->priv;
    c3->pix_fmt = AV_PIX_FMT_YUVA420P;
    c3->alpha_mode = AVALPHA_MODE_UNSPECIFIED;
    AVFilterFormatsConfig cfg3;
    memset(&cfg3, 0, sizeof(cfg3));
    cfg_out_arr[0] = &cfg3;
    pi("qf.alpha", query_formats(ctx3, NULL, cfg_out_arr));
    dump_formats("", "qf.alpha.av", cfg3.alpha_modes);
    ff_formats_unref(&cfg3.formats);
    ff_formats_unref(&cfg3.alpha_modes);

    AVFilterContext *ctx4 = make_direct_ctx(&ff_vsrc_buffer, "src4");
    BufferSourceContext *c4 = ctx4->priv;
    c4->pix_fmt = AV_PIX_FMT_GRAY8;
    AVFilterFormatsConfig cfg4;
    memset(&cfg4, 0, sizeof(cfg4));
    cfg_out_arr[0] = &cfg4;
    pi("qf.gray", query_formats(ctx4, NULL, cfg_out_arr));
    dump_formats("qf.gray.csp", "", cfg4.color_spaces);
    dump_formats("qf.gray.range", "", cfg4.color_ranges);
    ff_formats_unref(&cfg4.formats);
    ff_formats_unref(&cfg4.color_spaces);
    ff_formats_unref(&cfg4.color_ranges);

    free_direct_ctx(ctx);
    free_direct_ctx(ctx2);
    free_direct_ctx(ctx3);
    free_direct_ctx(ctx4);
}

static void dump_layouts(const char *count_key, const char *val_prefix, AVFilterChannelLayouts *l)
{
    char k[128];
    pi(count_key, l ? l->nb_channel_layouts : -1);
    if (!l)
        return;
    for (int i = 0; i < l->nb_channel_layouts; i++) {
        sprintf(k, "%s%d.nb", val_prefix, i);
        pi(k, l->channel_layouts[i].nb_channels);
        sprintf(k, "%s%d.order", val_prefix, i);
        pi(k, l->channel_layouts[i].order);
    }
}

static void sec9(void)
{
    AVFilterContext *ctx = make_direct_ctx(&ff_asrc_abuffer, "src");
    BufferSourceContext *c = ctx->priv;
    c->sample_fmt = AV_SAMPLE_FMT_FLTP;
    c->sample_rate = 44100;
    av_channel_layout_default(&c->ch_layout, 2);
    AVFilterFormatsConfig *cfg_out_arr[1];
    AVFilterFormatsConfig cfg_out;
    memset(&cfg_out, 0, sizeof(cfg_out));
    cfg_out_arr[0] = &cfg_out;
    pi("qf.audio", query_formats(ctx, NULL, cfg_out_arr));
    dump_formats("", "qf.audio.fmt", cfg_out.formats);
    dump_formats("", "qf.audio.sr", cfg_out.samplerates);
    pi("qf.audio.layouts", cfg_out.channel_layouts ? cfg_out.channel_layouts->nb_channel_layouts : -1);
    if (cfg_out.channel_layouts && cfg_out.channel_layouts->nb_channel_layouts > 0) {
        pi("qf.audio.layout.nb", cfg_out.channel_layouts->channel_layouts[0].nb_channels);
        pi("qf.audio.layout.order", cfg_out.channel_layouts->channel_layouts[0].order);
    }
    ff_formats_unref(&cfg_out.formats);
    ff_formats_unref(&cfg_out.samplerates);
    ff_channel_layouts_unref(&cfg_out.channel_layouts);
    free_direct_ctx(ctx);
}

static void sec10(void)
{
    AVFilterContext *ctx = make_direct_ctx(&ff_vsrc_buffer, "src");
    BufferSourceContext *c = ctx->priv;
    c->w = 16;
    c->h = 12;
    c->pixel_aspect = (AVRational){ 1, 1 };
    c->time_base = (AVRational){ 1, 25 };
    c->frame_rate = (AVRational){ 25, 1 };
    AVFilterLink *link = ctx->outputs[0];
    pi("cp.video", config_props(link));
    pi("cp.video.w", link->w);
    pi("cp.video.h", link->h);
    pi("cp.video.sar.num", link->sample_aspect_ratio.num);
    pi("cp.video.tb.num", link->time_base.num);
    pi("cp.video.tb.den", link->time_base.den);
    pi("cp.video.fr.num", ff_filter_link(link)->frame_rate.num);
    pi("cp.video.fr.den", ff_filter_link(link)->frame_rate.den);

    AVFilterContext *ctx2 = make_direct_ctx(&ff_asrc_abuffer, "src2");
    BufferSourceContext *c2 = ctx2->priv;
    c2->ch_layout = (AVChannelLayout){ 0 };
    AVFilterLink *link2 = ctx2->outputs[0];
    av_channel_layout_default(&link2->ch_layout, 2);
    pi("cp.audio", config_props(link2));
    pi("cp.audio.ch.nb", c2->ch_layout.nb_channels);
    pi("cp.audio.ch.order", c2->ch_layout.order);
    pu64("cp.audio.ch.mask", c2->ch_layout.u.mask);
    free_direct_ctx(ctx);
    free_direct_ctx(ctx2);
}

static void sec11(void)
{
    AVFilterContext *ctx = make_direct_ctx(&ff_vsrc_buffer, "src");
    BufferSourceContext *s = ctx->priv;
    s->last_pts = 42;
    pi("close", av_buffersrc_close(ctx, 42, 0));
    pi("close.eof", s->eof);
    pi("close.status_in", ff_link_internal(ctx->outputs[0])->status_in);
    pi64("close.status_in_pts", ff_link_internal(ctx->outputs[0])->status_in_pts);
    pi("get_status", av_buffersrc_get_status(ctx));
    pi("nb_failed", av_buffersrc_get_nb_failed_requests(ctx));
    pi("activate.eof", activate(ctx));

    AVFilterContext *ctx2 = make_direct_ctx(&ff_vsrc_buffer, "src2");
    pi("activate.empty", activate(ctx2));
    pi("activate.empty.nb_failed", av_buffersrc_get_nb_failed_requests(ctx2));
    pi("activate.empty2", activate(ctx2));
    pi("activate.empty2.nb_failed", av_buffersrc_get_nb_failed_requests(ctx2));

    AVFilterContext *ctx3 = make_direct_ctx(&ff_vsrc_buffer, "src3");
    ff_link_internal(ctx3->outputs[0])->status_in = AVERROR_EOF;
    pi("get_status.downstream", av_buffersrc_get_status(ctx3));
    pi("get_status.downstream.eof", ((BufferSourceContext *)ctx3->priv)->eof);
    free_direct_ctx(ctx);
    free_direct_ctx(ctx2);
    free_direct_ctx(ctx3);
}

/* Real graph: buffer source -> buffersink. */
static AVFilterContext *make_video_graph(AVFilterGraph **pgraph, AVFilterContext **psink)
{
    AVFilterGraph *graph = avfilter_graph_alloc();
    AVFilterContext *src = NULL, *sink = NULL;
    int ret = avfilter_graph_create_filter(&src, &ff_vsrc_buffer.p, "src",
                                           "video_size=16x12:pix_fmt=yuv420p:time_base=1/25",
                                           NULL, graph);
    if (ret < 0) { fprintf(stderr, "video src create: %d\n", ret); abort(); }
    ret = avfilter_graph_create_filter(&sink, &ff_vsink_buffer.p, "sink", NULL, NULL, graph);
    if (ret < 0) { fprintf(stderr, "video sink create: %d\n", ret); abort(); }
    ret = avfilter_link(src, 0, sink, 0);
    if (ret < 0) { fprintf(stderr, "video link: %d\n", ret); abort(); }
    ret = avfilter_graph_config(graph, NULL);
    if (ret < 0) { fprintf(stderr, "VIDEO CONFIG RET: %d\n", ret); abort(); }
    *pgraph = graph;
    *psink = sink;
    return src;
}

static void sec12(void)
{
    AVFilterGraph *graph;
    AVFilterContext *sink;
    AVFilterContext *src = make_video_graph(&graph, &sink);
    pi("graph.video.config", 0);
    pi("graph.video.link.format", src->outputs[0]->format);
    pi("graph.video.link.w", src->outputs[0]->w);
    pi("graph.video.link.h", src->outputs[0]->h);

    AVFrame *f = video_frame(5, AVCOL_SPC_UNSPECIFIED, 7, 1);
    pi("graph.video.add1", av_buffersrc_add_frame_flags(src, f, 0));
    pi64("graph.video.last_pts", ((BufferSourceContext *)src->priv)->last_pts);
    pi("graph.video.nb_failed", av_buffersrc_get_nb_failed_requests(src));

    AVFrame *f2 = video_frame(6, AVCOL_SPC_BT709, 3, 2);
    pi("graph.video.add2", av_buffersrc_add_frame_flags(src, f2, 0));
    pi("graph.video.link_delta", ((BufferSourceContext *)src->priv)->link_delta);
    pi("graph.video.prev_delta", ((BufferSourceContext *)src->priv)->prev_delta);

    AVFrame *f3 = video_frame(7, AVCOL_SPC_BT709, 5, 3);
    pi("graph.video.add3", av_buffersrc_add_frame_flags(src, f3, 0));
    pi("graph.video.link_delta3", ((BufferSourceContext *)src->priv)->link_delta);
    pi("graph.video.prev_delta3", ((BufferSourceContext *)src->priv)->prev_delta);

    int n = 0;
    AVFrame *out = av_frame_alloc();
    while (av_buffersink_get_frame(sink, out) >= 0) {
        char tag[32];
        sprintf(tag, "graph.video.out%d", n);
        dump_frame(tag, out);
        n++;
        av_frame_unref(out);
    }
    av_frame_free(&out);
    pi("graph.video.nout", n);
    pi("graph.video.close", av_buffersrc_close(src, 8, 0));
    pi("graph.video.status", av_buffersrc_get_status(src));
    pi("graph.video.activate", activate(src));
    avfilter_graph_free(&graph);
}

static AVFilterContext *make_audio_graph(AVFilterGraph **pgraph, AVFilterContext **psink)
{
    AVFilterGraph *graph = avfilter_graph_alloc();
    AVFilterContext *src = NULL, *sink = NULL;
    int ret = avfilter_graph_create_filter(&src, &ff_asrc_abuffer.p, "src",
                                           "time_base=1/48000:sample_rate=48000:sample_fmt=s16:channel_layout=stereo",
                                           NULL, graph);
    if (ret < 0) { fprintf(stderr, "audio src create: %d\n", ret); abort(); }
    ret = avfilter_graph_create_filter(&sink, &ff_asink_abuffer.p, "sink", NULL, NULL, graph);
    if (ret < 0) { fprintf(stderr, "audio sink create: %d\n", ret); abort(); }
    ret = avfilter_link(src, 0, sink, 0);
    if (ret < 0) { fprintf(stderr, "audio link: %d\n", ret); abort(); }
    ret = avfilter_graph_config(graph, NULL);
    if (ret < 0) { fprintf(stderr, "AUDIO CONFIG RET: %d\n", ret); abort(); }
    *pgraph = graph;
    *psink = sink;
    return src;
}

static void sec13(void)
{
    AVFilterGraph *graph;
    AVFilterContext *sink;
    AVFilterContext *src = make_audio_graph(&graph, &sink);
    pi("graph.audio.config", 0);
    pi("graph.audio.link.format", src->outputs[0]->format);
    pi("graph.audio.link.rate", src->outputs[0]->sample_rate);
    pi("graph.audio.link.ch.nb", src->outputs[0]->ch_layout.nb_channels);

    AVFrame *f = audio_frame(0, 11, 5);
    pi("graph.audio.add1", av_buffersrc_add_frame_flags(src, f, 0));
    pi64("graph.audio.last_pts", ((BufferSourceContext *)src->priv)->last_pts);

    AVFrame *f2 = audio_frame(4, 0, 0);
    f2->sample_rate = 44100;
    pi("graph.audio.add2", av_buffersrc_add_frame_flags(src, f2, 0));

    AVFrame *f3 = audio_frame(8, 13, 7);
    av_channel_layout_uninit(&f3->ch_layout);
    f3->ch_layout = (AVChannelLayout){ 0 };
    f3->ch_layout.nb_channels = 2;
    pi("graph.audio.add3", av_buffersrc_add_frame_flags(src, f3, 0));

    int n = 0;
    AVFrame *out = av_frame_alloc();
    while (av_buffersink_get_frame(sink, out) >= 0) {
        char tag[32];
        sprintf(tag, "graph.audio.out%d", n);
        dump_frame(tag, out);
        n++;
        av_frame_unref(out);
    }
    av_frame_free(&out);
    pi("graph.audio.nout", n);
    avfilter_graph_free(&graph);
}

static void sec14(void)
{
    AVFilterGraph *graph;
    AVFilterContext *sink;
    AVFilterContext *src = make_video_graph(&graph, &sink);
    ((BufferSourceContext *)src->priv)->warning_limit = 2;
    for (int i = 0; i < 5; i++) {
        AVFrame *f = video_frame(i, AVCOL_SPC_UNSPECIFIED, 1, 0);
        pi("graph.warn.add", av_buffersrc_add_frame_flags(src, f, 0));
        pi("graph.warn.limit", ((BufferSourceContext *)src->priv)->warning_limit);
    }
    avfilter_graph_free(&graph);
}

static void sec15(void)
{
    AVFilterContext *ctx = make_direct_ctx(&ff_vsrc_buffer, "src");
    AVFrame *tmp = av_frame_alloc();
    AVFrameSideData *sd = av_frame_new_side_data(tmp, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL, 8);
    for (int i = 0; i < 8; i++) sd->buf->data[i] = 0xA0 + i;
    AVBufferSrcParameters *p = av_buffersrc_parameters_alloc();
    p->side_data = tmp->side_data;
    p->nb_side_data = 1;
    pi("pset.sd", av_buffersrc_parameters_set(ctx, p));
    BufferSourceContext *s = ctx->priv;
    pi("pset.sd.nb", s->nb_side_data);
    pi("pset.sd.type", s->side_data[0]->type);
    phex("pset.sd.data", s->side_data[0]->buf->data, s->side_data[0]->buf->size);

    AVFilterLink *link = ctx->outputs[0];
    link->type = AVMEDIA_TYPE_VIDEO;
    pi("cp.sd", config_props(link));
    pi("cp.sd.nb", link->nb_side_data);
    pi("cp.sd.type", link->side_data[0]->type);
    phex("cp.sd.data", link->side_data[0]->buf->data, link->side_data[0]->buf->size);
    av_free(p);
    av_frame_free(&tmp);
    free_direct_ctx(ctx);
}

static void sec16(void)
{
    AVFilterGraph *graph;
    AVFilterContext *sink;
    AVFilterContext *src = make_video_graph(&graph, &sink);

    AVFrame *f = video_frame(10, AVCOL_SPC_UNSPECIFIED, 17, 9);
    pi("wf.write", av_buffersrc_write_frame(src, f));
    pi64("wf.input.pts", f->pts);
    pi("wf.input.buf0", f->buf[0] != NULL);
    pi("wf.input.size", f->buf[0]->size);
    pi64("wf.last_pts", ((BufferSourceContext *)src->priv)->last_pts);

    AVFrame *f2 = video_frame_444(11, 23, 11);
    pi("wf.nocheck", av_buffersrc_add_frame_flags(src, f2, AV_BUFFERSRC_FLAG_NO_CHECK_FORMAT));
    pi("wf.nocheck.link_delta", ((BufferSourceContext *)src->priv)->link_delta);
    pi("wf.nocheck.prev_delta", ((BufferSourceContext *)src->priv)->prev_delta);

    AVFrame *f3 = video_frame(12, AVCOL_SPC_UNSPECIFIED, 29, 13);
    pi("wf.push", av_buffersrc_add_frame_flags(src, f3, AV_BUFFERSRC_FLAG_PUSH));

    pi("wf.null", av_buffersrc_add_frame_flags(src, NULL, 0));
    pi("wf.null.eof", ((BufferSourceContext *)src->priv)->eof);
    pi("wf.null.status", av_buffersrc_get_status(src));
    pi("wf.null.activate", activate(src));

    int n = 0;
    AVFrame *out = av_frame_alloc();
    while (av_buffersink_get_frame(sink, out) >= 0) {
        char tag[32];
        sprintf(tag, "wf.out%d", n);
        dump_frame(tag, out);
        n++;
        av_frame_unref(out);
    }
    av_frame_free(&out);
    pi("wf.nout", n);
    avfilter_graph_free(&graph);
}

static void sec17(void)
{
    AVFilterGraph *graph;
    AVFilterContext *sink;
    AVFilterContext *src = make_video_graph(&graph, &sink);
    AVFrame *f = video_frame(0, AVCOL_SPC_UNSPECIFIED, 1, 0);
    pi("eof.add", av_buffersrc_add_frame_flags(src, f, 0));
    pi("eof.close", av_buffersrc_close(src, 1, 0));
    AVFrame *f2 = video_frame(0, AVCOL_SPC_UNSPECIFIED, 1, 0);
    pi("eof.add2", av_buffersrc_add_frame_flags(src, f2, 0));
    pi("eof.status", av_buffersrc_get_status(src));
    avfilter_graph_free(&graph);
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    av_log_set_level(AV_LOG_QUIET);
    sec1();
    sec2();
    sec3();
    sec4();
    sec5();
    sec6();
    sec7();
    sec8();
    sec9();
    sec10();
    sec11();
    sec12();
    sec13();
    sec14();
    sec15();
    sec16();
    sec17();
    return 0;
}
