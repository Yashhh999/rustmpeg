/*
 * C oracle harness for libavfilter/stack_internal.c (FFmpeg release/9.1).
 *
 * The verbatim upstream libavfilter/stack_internal.c + stack_internal.h
 * (release/9.1, commit 08fe207, kept next to this file) are textually
 * #included exactly like vf_stack_vaapi.c does, with stand-in hardware
 * contexts (DummyHWContext / DummyStackContext) for VAAPIVPPContext /
 * StackVAAPIContext.  The DEFINE_*_OPTIONS / DEFINE_STACK_FILTER macros are
 * instantiated for the "vaapi" API exactly as in the upstream file, which
 * yields the real hstack_vaapi / vstack_vaapi / xstack_vaapi AVFilter
 * descriptors and AVOption tables.
 *
 * The harness drives the static functions stack_init / config_comm_output /
 * stack_activate / stack_uninit with hand-built AVFilterContext /
 * AVFilterLink objects (ff_filter_alloc + av_mallocz'd FilterLink, the same
 * allocation the filter core uses) over deterministic inputs and dumps a
 * line-oriented transcript: option-table metadata, return codes, private
 * state, regions, output link fields, FFFrameSync state, av_log output
 * (captured through av_log_set_callback, trailing newline stripped) and the
 * post-uninit state.
 *
 * Build (from this directory; the binary is kept out of the source tree;
 * paths match the swarm image, FFmpeg 9.1 configured
 * --disable-asm --enable-static --disable-shared --disable-debug):
 *
 *   mkdir -p /tmp/opencode/stack_oracle/build
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9/libavfilter \
 *       -I/home/vscode/ffmpeg9/libavutil \
 *       -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
 *       -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
 *       -DHAVE_AV_CONFIG_H -std=c17 \
 *       -o /tmp/opencode/stack_oracle/build/harness harness.c \
 *       -Wl,--start-group \
 *       /home/vscode/ffmpeg9/libavfilter/libavfilter.a \
 *       /home/vscode/ffmpeg9/libavutil/libavutil.a \
 *       /home/vscode/ffmpeg9/libswresample/libswresample.a \
 *       /home/vscode/ffmpeg9/libavcodec/libavcodec.a \
 *       /home/vscode/ffmpeg9/libavformat/libavformat.a \
 *       /home/vscode/ffmpeg9/libavdevice/libavdevice.a \
 *       /home/vscode/ffmpeg9/libswscale/libswscale.a \
 *       -Wl,--end-group -lm -lbz2 -lcurl -llzma -lz -latomic -pthread
 *
 * Run and regenerate the fixture:
 *   /tmp/opencode/stack_oracle/build/harness > ../fixtures/oracle_filter_stack_internal.txt
 *
 * Determinism rules:
 *   - no pointer values are ever printed (only NULL-ness);
 *   - av_log output is captured through av_log_set_callback() and printed
 *     as "LOG <level> <message>" lines (the message's trailing newline is
 *     stripped);
 *   - option offsets are NOT printed: the C offsetof values are relative to
 *     the hardware-context-embedded StackHWContext and cannot match a Rust
 *     struct that omits the leading HWContext embed (documented divergence).
 *   - the nondeterministic "random"/"bikeshed" fill colors (av_get_random_seed)
 *     are never exercised.
 */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <stdint.h>

#include "libavutil/avassert.h"
#include "libavutil/avstring.h"
#include "libavutil/avutil.h"
#include "libavutil/common.h"
#include "libavutil/error.h"
#include "libavutil/internal.h"
#include "libavutil/log.h"
#include "libavutil/mathematics.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/parseutils.h"
#include "libavutil/pixdesc.h"
#include "libavutil/rational.h"

#include "libavfilter/avfilter.h"
#include "libavfilter/avfilter_internal.h"
#include "libavfilter/filters.h"
#include "libavfilter/framesync.h"
#include "libavfilter/formats.h"
#include "libavfilter/video.h"

/* ------------------------------------------------------------ transcript */

static void log_cb(void *avcl, int level, const char *fmt, va_list vl)
{
    char msg[8192];
    size_t n;

    (void)avcl;
    vsnprintf(msg, sizeof(msg), fmt, vl);
    n = strlen(msg);
    if (n && msg[n - 1] == '\n')
        msg[n - 1] = 0;
    printf("LOG %d %s\n", level, msg);
}

/* --------------------------- mock hardware contexts (VA-API stand-ins) -- */

typedef struct DummyHWContext {
    const AVClass *class; /* must be first: av_opt_set_defaults(priv) */
    int dummy;
} DummyHWContext;

#define HSTACK_NAME "hstack_vaapi"
#define VSTACK_NAME "vstack_vaapi"
#define XSTACK_NAME "xstack_vaapi"
#define HWContext               DummyHWContext
#define StackHWContext          DummyStackContext
#include "stack_internal.h"

typedef struct DummyStackContext {
    StackBaseContext base;
    int extra;
} DummyStackContext;

static int process_frame(FFFrameSync *fs)
{
    (void)fs;
    return 0;
}

static int config_output(AVFilterLink *outlink)
{
    (void)outlink;
    return 0;
}

/* the includer-side wrappers (vf_stack_vaapi.c: vaapi_stack_init/uninit) */
static int vaapi_stack_init(AVFilterContext *avctx)
{
    return stack_init(avctx);
}

static av_cold void vaapi_stack_uninit(AVFilterContext *avctx)
{
    stack_uninit(avctx);
}

#include "stack_internal.c"

static const enum AVPixelFormat vaapi_stack_pix_fmts[] = {
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_NONE,
};

DEFINE_HSTACK_OPTIONS(vaapi);
DEFINE_VSTACK_OPTIONS(vaapi);
DEFINE_XSTACK_OPTIONS(vaapi);
DEFINE_STACK_FILTER(hstack, vaapi, "VA-API", 0);
DEFINE_STACK_FILTER(vstack, vaapi, "VA-API", 0);
DEFINE_STACK_FILTER(xstack, vaapi, "VA-API", 0);

/* ---------------------------------------------------------- option dump */

static const char *opt_type_name(int t)
{
    switch (t) {
    case AV_OPT_TYPE_INT:        return "INT";
    case AV_OPT_TYPE_BOOL:       return "BOOL";
    case AV_OPT_TYPE_STRING:     return "STRING";
    case AV_OPT_TYPE_IMAGE_SIZE: return "IMAGE_SIZE";
    default:                     return "OTHER";
    }
}

static void dump_options(const char *name, const AVOption *opts)
{
    int n = 0;

    while (opts[n].name)
        n++;
    printf("opts %s n=%d\n", name, n);
    for (int i = 0; i < n; i++) {
        const AVOption *o = &opts[i];

        printf("opt[%d] name=%s help=%s type=%s def=", i, o->name, o->help,
               opt_type_name(o->type));
        switch (o->type) {
        case AV_OPT_TYPE_STRING:
        case AV_OPT_TYPE_IMAGE_SIZE:
            printf("%s", o->default_val.str ? o->default_val.str : "(null)");
            break;
        default:
            printf("%lld", (long long)o->default_val.i64);
        }
        printf(" min=%lld max=%lld flags=0x%x unit=%s\n",
               (long long)o->min, (long long)o->max, o->flags,
               o->unit ? o->unit : "-");
    }
}

/* ------------------------------------------------------------- scenarios */

typedef struct ScenInput {
    int w, h;
    int tb_num, tb_den;
    int fr_num, fr_den;
    int sar_num, sar_den;
} ScenInput;

#define MAX_INPUTS 8

typedef struct Scenario {
    const char *tag;
    const FFFilter *ffilter;
    int nb_inputs;
    int shortest;
    int tile_width, tile_height;
    int grid_cols, grid_rows;
    const char *layout;
    const char *fill;
    int ninputs;
    int do_activate;
    ScenInput in[MAX_INPUTS];
} Scenario;

#define IN(w_, h_, tbn, tbd, frn, frd, sarn, sard) \
    { w_, h_, tbn, tbd, frn, frd, sarn, sard }

/* TB/FR/SAR are visual only: the numbers are passed positionally */

static AVFilterLink *new_link(void)
{
    /* the core allocates a FilterLinkInternal (which embeds FilterLink,
       which embeds the public AVFilterLink) and initialises the fifo */
    FilterLinkInternal *li = av_mallocz(sizeof(*li));

    if (!li)
        abort();
    ff_framequeue_init(&li->fifo, NULL);
    return &li->l.pub;
}

/* a minimal FFFilter used as the stand-in source/sink of the test links
   (link_set_out_status / ff_avfilter_link_set_in_status touch link->src and
   link->dst, so the bare test links need valid endpoint contexts) */
static const FFFilter dummy_ffilter = { .p.name = "dummy" };

static void set_input(AVFilterContext *ctx, int i, const ScenInput *in)
{
    AVFilterLink *link = ctx->inputs[i];

    link->w                      = in->w;
    link->h                      = in->h;
    link->time_base.num          = in->tb_num;
    link->time_base.den          = in->tb_den;
    link->sample_aspect_ratio.num = in->sar_num;
    link->sample_aspect_ratio.den = in->sar_den;
    link->format                 = AV_PIX_FMT_YUV420P;
    ff_filter_link(link)->frame_rate.num = in->fr_num;
    ff_filter_link(link)->frame_rate.den = in->fr_den;
}

static void run_scenario(const Scenario *sc)
{
    AVFilterContext *ctx;
    AVFilterContext *src_ctx;
    AVFilterContext *dst_ctx;
    DummyStackContext *priv;
    StackBaseContext *sctx;
    AVFilterLink *outlink;
    int ret, i;

    printf("== %s ==\n", sc->tag);

    ctx = ff_filter_alloc(&sc->ffilter->p, NULL);
    if (!ctx)
        abort();
    src_ctx = ff_filter_alloc(&dummy_ffilter.p, NULL);
    dst_ctx = ff_filter_alloc(&dummy_ffilter.p, NULL);
    if (!src_ctx || !dst_ctx)
        abort();
    priv = ctx->priv;
    sctx = &priv->base;

    /* override the option defaults exactly as av_opt_set would */
    sctx->nb_inputs       = sc->nb_inputs;
    sctx->shortest        = sc->shortest;
    sctx->tile_width      = sc->tile_width;
    sctx->tile_height     = sc->tile_height;
    sctx->nb_grid_columns = sc->grid_cols;
    sctx->nb_grid_rows    = sc->grid_rows;
    /* av_opt_set strdup's string options; av_strtok writes NULs into the
       layout buffer in place, so it must be writable */
    sctx->layout          = sc->layout ? av_strdup(sc->layout) : NULL;
    sctx->fillcolor_str   = av_strdup(sc->fill ? sc->fill : "none");
    if ((sc->layout && !sctx->layout) || !sctx->fillcolor_str)
        abort();

    ret = stack_init(ctx);
    printf("init ret=%d mode=%d nb_inputs=%d fillcolor_enable=%d fillcolor=%d,%d,%d,%d\n",
           ret, sctx->mode, sctx->nb_inputs, sctx->fillcolor_enable,
           sctx->fillcolor[0], sctx->fillcolor[1], sctx->fillcolor[2],
           sctx->fillcolor[3]);
    printf("pads nb=%u", ctx->nb_inputs);
    for (i = 0; i < (int)ctx->nb_inputs; i++)
        printf(" pad%d=%s", i, ctx->input_pads[i].name);
    printf("\n");
    printf("regions_null=%d grid=%d,%d\n", sctx->regions == NULL,
           sctx->nb_grid_columns, sctx->nb_grid_rows);

    if (ret < 0)
        return;

    /* connect the inputs (stack_init appended the pads) */
    if (sc->ninputs != (int)ctx->nb_inputs)
        abort();
    for (i = 0; i < sc->ninputs; i++) {
        ctx->inputs[i] = new_link();
        set_input(ctx, i, &sc->in[i]);
        ctx->inputs[i]->src = src_ctx;
        ctx->inputs[i]->dst = ctx;
    }

    outlink = new_link();
    outlink->src    = ctx;
    outlink->dst    = dst_ctx;
    outlink->format = AV_PIX_FMT_YUV420P;
    ctx->outputs[0] = outlink;

    ret = config_comm_output(outlink);
    printf("config ret=%d\n", ret);
    if (ret < 0) {
        stack_uninit(ctx);
        printf("uninit regions_null=%d fsin_null=%d fs_nb_in=%u\n",
               sctx->regions == NULL, sctx->fs.in == NULL, sctx->fs.nb_in);
        return;
    }
    for (i = 0; i < sctx->nb_inputs; i++)
        printf("region%d=%d,%d,%d,%d\n", i,
               sctx->regions[i].x, sctx->regions[i].y,
               sctx->regions[i].width, sctx->regions[i].height);
    printf("out w=%d h=%d fr=%d/%d sar=%d/%d tb=%d/%d\n",
           outlink->w, outlink->h,
           ff_filter_link(outlink)->frame_rate.num,
           ff_filter_link(outlink)->frame_rate.den,
           outlink->sample_aspect_ratio.num, outlink->sample_aspect_ratio.den,
           outlink->time_base.num, outlink->time_base.den);
    printf("fs nb_in=%u tb=%d/%d sync_level=%u eof=%d frame_ready=%d opaque=%d on_event=%d\n",
           sctx->fs.nb_in, sctx->fs.time_base.num, sctx->fs.time_base.den,
           sctx->fs.sync_level, sctx->fs.eof, sctx->fs.frame_ready,
           sctx->fs.opaque != NULL, sctx->fs.on_event != NULL);
    for (i = 0; i < (int)sctx->fs.nb_in; i++)
        printf("fsin%d before=%d after=%d sync=%u tb=%d/%d state=%d have_next=%d\n",
               i, sctx->fs.in[i].before, sctx->fs.in[i].after, sctx->fs.in[i].sync,
               sctx->fs.in[i].time_base.num, sctx->fs.in[i].time_base.den,
               sctx->fs.in[i].state, sctx->fs.in[i].have_next);

    if (sc->do_activate) {
        for (i = 0; i < sc->ninputs; i++)
            ff_inlink_set_status(ctx->inputs[i], AVERROR_EOF);
        ret = stack_activate(ctx);
        printf("activate ret=%d eof=%d out_status=%d\n",
               ret, sctx->fs.eof, ff_outlink_get_status(outlink));
    }

    stack_uninit(ctx);
    printf("uninit regions_null=%d fsin_null=%d fs_nb_in=%u\n",
           sctx->regions == NULL, sctx->fs.in == NULL, sctx->fs.nb_in);
}


static const Scenario scenarios[] = {
    /* ---------------- hstack ---------------- */
    { "h_basic", &ff_vf_hstack_vaapi, 2, 0, 0, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(320, 480, 1, 25, 25, 1, 1, 1) } },
    { "h_tile", &ff_vf_hstack_vaapi, 2, 0, 0, 240, 0, 0, NULL, NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(320, 480, 1, 25, 25, 1, 1, 1) } },
    { "h_odd", &ff_vf_hstack_vaapi, 2, 0, 0, 100, 0, 0, NULL, NULL, 2, 1,
      { IN(3, 2, 1, 25, 25, 1, 1, 1),
        IN(7, 5, 1, 25, 25, 1, 1, 1) } },
    { "h_three", &ff_vf_hstack_vaapi, 3, 0, 0, 50, 0, 0, NULL, NULL, 3, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1),
        IN(300, 100, 1, 25, 25, 1, 1, 1) } },
    { "h_vfr", &ff_vf_hstack_vaapi, 2, 0, 0, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(320, 480, 1, 25, 30, 1, 1, 1) } },
    { "h_shortest", &ff_vf_hstack_vaapi, 2, 1, 0, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(320, 480, 1, 25, 25, 1, 1, 1) } },
    { "h_mixed_tb", &ff_vf_hstack_vaapi, 2, 0, 0, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(320, 480, 1, 30, 25, 1, 1, 1) } },
    { "h_tb_zero", &ff_vf_hstack_vaapi, 2, 0, 0, 0, 0, 0, NULL, NULL, 2, 0,
      { IN(640, 480, 0, 0, 25, 1, 1, 1),
        IN(320, 480, 0, 0, 25, 1, 1, 1) } },
    { "h_sar", &ff_vf_hstack_vaapi, 2, 0, 0, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 4, 3),
        IN(320, 480, 1, 25, 25, 1, 16, 9) } },
    /* ---------------- vstack ---------------- */
    { "v_basic", &ff_vf_vstack_vaapi, 2, 0, 0, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(640, 320, 1, 25, 25, 1, 1, 1) } },
    { "v_tile", &ff_vf_vstack_vaapi, 2, 0, 320, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(640, 320, 1, 25, 25, 1, 1, 1) } },
    { "v_odd", &ff_vf_vstack_vaapi, 2, 0, 100, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(3, 2, 1, 25, 25, 1, 1, 1),
        IN(7, 5, 1, 25, 25, 1, 1, 1) } },
    { "v_vfr", &ff_vf_vstack_vaapi, 2, 0, 0, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(640, 320, 1, 25, 30, 1, 1, 1) } },
    { "v_shortest", &ff_vf_vstack_vaapi, 2, 1, 0, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(640, 320, 1, 25, 25, 1, 1, 1) } },
    /* ---------------- xstack grid ---------------- */
    { "x_grid", &ff_vf_xstack_vaapi, 4, 0, 0, 0, 2, 2, NULL, NULL, 4, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1),
        IN(100, 200, 1, 25, 25, 1, 1, 1),
        IN(200, 200, 1, 25, 25, 1, 1, 1) } },
    { "x_grid_tile", &ff_vf_xstack_vaapi, 4, 0, 320, 240, 2, 2, NULL, NULL, 4, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1),
        IN(100, 200, 1, 25, 25, 1, 1, 1),
        IN(200, 200, 1, 25, 25, 1, 1, 1) } },
    { "x_grid_1x2", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 2, 1, NULL, NULL, 2, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1) } },
    { "x_grid_vfr", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 2, 1, NULL, NULL, 2, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 30, 1, 1, 1) } },
    { "x_grid_shortest", &ff_vf_xstack_vaapi, 2, 1, 0, 0, 2, 1, NULL, NULL, 2, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1) } },
    /* ---------------- xstack layout ---------------- */
    { "x_layout_basic", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "0_0|w0_0", NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(320, 480, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_offset", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "0_0|w0+10_h0+20", NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(320, 480, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_href", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "0_0|0_h0", NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(320, 480, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_three", &ff_vf_xstack_vaapi, 3, 0, 0, 0, 0, 0, "0_0|w0_0|0_h0", NULL, 3, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1),
        IN(300, 100, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_size", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "0_0_320x240|w0_0", NULL, 2, 1,
      { IN(640, 480, 1, 25, 25, 1, 1, 1),
        IN(320, 480, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_fwdref", &ff_vf_xstack_vaapi, 3, 0, 0, 0, 0, 0, "0_0|w0+h2_0|0_0", NULL, 3, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1),
        IN(50, 50, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_wspace", &ff_vf_xstack_vaapi, 6, 0, 0, 0, 0, 0, "0_0|w 5_0|0_0|0_0|0_0|0_0", NULL, 6, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_wplus", &ff_vf_xstack_vaapi, 6, 0, 0, 0, 0, 0, "0_0|w+5_0|0_0|0_0|0_0|0_0", NULL, 6, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_wtrail", &ff_vf_xstack_vaapi, 6, 0, 0, 0, 0, 0, "0_0|w5x_0|0_0|0_0|0_0|0_0", NULL, 6, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_neg", &ff_vf_xstack_vaapi, 3, 0, 0, 0, 0, 0, "0_0|-1_0|0_0", NULL, 3, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_self", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "w0_0|0_0", NULL, 2, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_range", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "w2_0|0_0", NULL, 2, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_badtok", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "abc_0|0_0", NULL, 2, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_short", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "0", NULL, 2, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_empty", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "", NULL, 2, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_missing", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "0_0", NULL, 2, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_badsize", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "0_0_abc|0_0", NULL, 2, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_doublepipe", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "0_0||0_0", NULL, 2, 1,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_leadingpipe", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "|0_0|0_0", NULL, 2, 1,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_trailingus", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, "0_0_|0_0", NULL, 2, 1,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_ovf_pos", &ff_vf_xstack_vaapi, 3, 0, 0, 0, 0, 0, "0_0|w4294967296_0|0_0", NULL, 3, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_ovf_neg", &ff_vf_xstack_vaapi, 3, 0, 0, 0, 0, 0, "0_0|w-99999999999999999999_0|0_0", NULL, 3, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_ovf_intmin", &ff_vf_xstack_vaapi, 3, 0, 0, 0, 0, 0, "0_0|w2147483648_0|0_0", NULL, 3, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_layout_ovf_h", &ff_vf_xstack_vaapi, 3, 0, 0, 0, 0, 0, "0_0|0_h4294967297_0", NULL, 3, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    /* ---------------- xstack init / fillcolor ---------------- */
    { "x_init_both", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 1, 1, "0_0", NULL, 2, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_init_neither", &ff_vf_xstack_vaapi, 3, 0, 0, 0, 0, 0, NULL, NULL, 3, 0,
      { IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1),
        IN(10, 10, 1, 25, 25, 1, 1, 1) } },
    { "x_init_auto", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 0, 0, NULL, NULL, 2, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1) } },
    { "x_init_fill_none", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 2, 1, NULL, "none", 2, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1) } },
    { "x_init_fill_red", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 2, 1, NULL, "red", 2, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1) } },
    { "x_init_fill_hex", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 2, 1, NULL, "#ff000080", 2, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1) } },
    { "x_init_fill_hex0", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 2, 1, NULL, "0x00ff0080", 2, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1) } },
    { "x_init_fill_alpha", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 2, 1, NULL, "red@0.5", 2, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1) } },
    { "x_init_fill_alpha_hex", &ff_vf_xstack_vaapi, 2, 0, 0, 0, 2, 1, NULL, "blue@0x80", 2, 1,
      { IN(100, 100, 1, 25, 25, 1, 1, 1),
        IN(200, 100, 1, 25, 25, 1, 1, 1) } },
};

int main(void)
{
    av_log_set_callback(log_cb);

    dump_options("hstack_vaapi", hstack_vaapi_options);
    dump_options("vstack_vaapi", vstack_vaapi_options);
    dump_options("xstack_vaapi", xstack_vaapi_options);

    for (size_t i = 0; i < sizeof(scenarios) / sizeof(scenarios[0]); i++)
        run_scenario(&scenarios[i]);

    printf("DONE\n");
    fflush(stdout);
    return 0;
}
