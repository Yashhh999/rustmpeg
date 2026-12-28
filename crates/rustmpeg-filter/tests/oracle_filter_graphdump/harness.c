/*
 * C oracle harness for libavfilter/graphdump.c (FFmpeg release/9.1).
 *
 * The verbatim upstream libavfilter/graphdump.c is #included below (so the
 * file-scope static functions print_link_prop() / avfilter_graph_dump_to_buf()
 * are visible) and compiled against the FFmpeg 9.1 source tree and static
 * build installed in /home/vscode/ffmpeg9-inst (--disable-asm --enable-static,
 * git 08fe207).  Every function of graphdump.c is driven with deterministic
 * inputs and the results are dumped as a line-oriented transcript.
 * Replaying the identical scenario against the Rust port
 * (crates/rustmpeg-filter/src/graphdump.rs) and comparing the transcript
 * byte-for-byte is a bit-exact differential test.
 *
 * Build (paths match the swarm image):
 *
 *   mkdir -p /tmp/opencode/graphdump
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9/libavfilter \
 *       -I/home/vscode/ffmpeg9-inst/include \
 *       -o /tmp/opencode/graphdump/harness \
 *       harness.c \
 *       -L/home/vscode/ffmpeg9-inst/lib \
 *       -lavfilter -lswscale -lavformat -lavcodec -lswresample -lavutil \
 *       -pthread -lm -latomic -lz -lbz2 -lcurl -llzma
 *
 * (The full dependency cone is required: avfiltergraph.o — pulled in for
 * avfilter_graph_alloc() — references avfilter_get_by_name(), which drags
 * allfilters.o and every registered filter into the link, exactly like the
 * other oracle harnesses in this directory; their shorter documented link
 * lines do not actually resolve on this image.)
 *
 * Run: ./harness > ../fixtures/oracle_filter_graphdump.txt
 *
 * The fixture was also verified byte-identical when built with
 * -fsanitize=address,undefined (run with ASAN_OPTIONS=handle_segv=0 to
 * avoid the sanitizer signal handler tripping over the static FFmpeg
 * build), so no exercised path relies on upstream UB.
 *
 * Determinism rules:
 *   - no pointer values are ever printed (ASLR);
 *   - graph->thread_type is zeroed after avfilter_graph_alloc() so no thread
 *     pool is created (the Rust port does not model it either);
 *   - every graph is fully linked (graphdump() dereferences every pad link);
 *   - link properties (format / w / h / sar / sample_rate / ch_layout) are
 *     written directly after avfilter_link(), no negotiation is run.
 *
 * Wire format: one record per line.
 *   VER 9.1                 version header
 *   SEC <name>              section header
 *   DUMP <tag> <0|1> <len>  avfilter_graph_dump() result (1 = non-NULL)
 *   TEXT <tag> <esc>        the dump, '\\' -> "\\\\", '\n' -> "\\n"
 *   D2B <tag> count <len>   avfilter_graph_dump_to_buf() into count-only bp
 *   D2B <tag> real <len>    ... into an unlimited bp
 *   D2B <tag> text <esc>    ... the rendered text
 *   PLP <tag> null <len>    print_link_prop(NULL, link)
 *   PLP <tag> count <ret> <len>   print_link_prop() into count-only bp
 *   PLP <tag> real <ret> <len> <str>  ... into an unlimited bp
 *   DONE                    end marker
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>

#include "libavutil/channel_layout.h"
#include "libavutil/pixdesc.h"
#include "libavutil/rational.h"
#include "libavutil/samplefmt.h"

#include "libavfilter/avfilter.h"
#include "libavfilter/avfilter_internal.h"
#include "libavfilter/filters.h"

/* verbatim upstream source: static functions become visible */
#include "libavfilter/graphdump.c"

#define P(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)
#define SEC(name) P("SEC %s", name)

/* ------------------------------------------------------------ log capture */

static void log_cb(void *avcl, int level, const char *fmt, va_list vl)
{
    char buf[4096];
    (void)avcl;
    vsnprintf(buf, sizeof(buf), fmt, vl);
    printf("LOG %d %s", level, buf);
}

/* ------------------------------------------------------- filter definitions */

static const AVFilterPad v_in1[]  = { { .name = "default", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad v_out1[] = { { .name = "default", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad a_in1[]  = { { .name = "default", .type = AVMEDIA_TYPE_AUDIO } };
static const AVFilterPad a_out1[] = { { .name = "default", .type = AVMEDIA_TYPE_AUDIO } };

static const AVFilterPad v_in2[]  = { { .name = "a", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "b", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad v_out2[] = { { .name = "x", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "y", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad v_in3[]  = { { .name = "i0", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "i1", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "i2", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad v_out3[] = { { .name = "o0", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "o1", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "o2", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad v_in4[]  = { { .name = "i0", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "i1", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "i2", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "i3", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad v_out4[] = { { .name = "o0", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "o1", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "o2", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "o3", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad v_in5[]  = { { .name = "i0", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "i1", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "i2", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "i3", .type = AVMEDIA_TYPE_VIDEO },
                                      { .name = "i4", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad d_in1[]  = { { .name = "default", .type = AVMEDIA_TYPE_DATA } };
static const AVFilterPad d_out1[] = { { .name = "default", .type = AVMEDIA_TYPE_DATA } };
static const AVFilterPad u_in1[]  = { { .name = "default", .type = AVMEDIA_TYPE_UNKNOWN } };
static const AVFilterPad u_out1[] = { { .name = "default", .type = AVMEDIA_TYPE_UNKNOWN } };
static const AVFilterPad mix_in[]  = { { .name = "v", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad mix_out[] = { { .name = "a", .type = AVMEDIA_TYPE_AUDIO } };
static const AVFilterPad l_in1[]  = { { .name = "a_very_long_input_pad_name", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad l_out1[] = { { .name = "another_extremely_long_output_pad", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad s_in1[]  = { { .name = "short", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad s_out1[] = { { .name = "s", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad vs_in1[]  = { { .name = "short", .type = AVMEDIA_TYPE_VIDEO } };
static const AVFilterPad vs_out1[] = { { .name = "s", .type = AVMEDIA_TYPE_VIDEO } };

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

FILTER_DEFINE(vsrc_filter, NULL, 0, v_out1, 1, 0);
FILTER_DEFINE(vnull_filter, v_in1, 1, v_out1, 1, 0);
FILTER_DEFINE(vsink_filter, v_in1, 1, NULL, 0, 0);
FILTER_DEFINE(asrc_filter, NULL, 0, a_out1, 1, 0);
FILTER_DEFINE(anull_filter, a_in1, 1, a_out1, 1, 0);
FILTER_DEFINE(asink_filter, a_in1, 1, NULL, 0, 0);
FILTER_DEFINE(two_in_filter, v_in2, 2, v_out1, 1, 0);
FILTER_DEFINE(split_filter, v_in1, 1, v_out2, 2, 0);
FILTER_DEFINE(three_in_filter, v_in3, 3, v_out1, 1, 0);
FILTER_DEFINE(one_in_three_out_filter, v_in1, 1, v_out3, 3, 0);
FILTER_DEFINE(two_in_two_out_filter, v_in2, 2, v_out2, 2, 0);
FILTER_DEFINE(four_in_filter, v_in4, 4, v_out1, 1, 0);
FILTER_DEFINE(four_out_filter, v_in1, 1, v_out4, 4, 0);
FILTER_DEFINE(five_in_filter, v_in5, 5, v_out1, 1, 0);
FILTER_DEFINE(nop_filter, NULL, 0, NULL, 0, 0);
FILTER_DEFINE(data_filter, d_in1, 1, d_out1, 1, 0);
FILTER_DEFINE(dsrc_filter, NULL, 0, d_out1, 1, 0);
FILTER_DEFINE(dsnk_filter, d_in1, 1, NULL, 0, 0);
FILTER_DEFINE(unk_filter, u_in1, 1, u_out1, 1, 0);
FILTER_DEFINE(usrc_filter, NULL, 0, u_out1, 1, 0);
FILTER_DEFINE(usnk_filter, u_in1, 1, NULL, 0, 0);
FILTER_DEFINE(longname_filter, l_in1, 1, l_out1, 1, 0);
FILTER_DEFINE(mix_filter, mix_in, 1, mix_out, 1, 0);
FILTER_DEFINE(a, v_in1, 1, v_out1, 1, 0);
FILTER_DEFINE(averylongfilternamethatkeepsgoing, v_in1, 1, v_out1, 1, 0);
FILTER_DEFINE(shortname_filter, s_in1, 1, s_out1, 1, 0);
FILTER_DEFINE(shortsrc_filter, NULL, 0, vs_out1, 1, 0);
FILTER_DEFINE(shortsnk_filter, vs_in1, 1, NULL, 0, 0);

/* ---------------------------------------------------------- graph helpers */

/* avfilter_graph_alloc() with thread_type zeroed: the Rust port does not
 * model the graph thread pool, so avfilter_graph_alloc_filter() must not
 * run ff_graph_thread_init() (which logs the machine-dependent
 * "detected N logical cores" line). */
static AVFilterGraph *graph_alloc(void)
{
    AVFilterGraph *g = avfilter_graph_alloc();
    g->thread_type = 0;
    return g;
}

static AVFilterContext *addf(AVFilterGraph *g, const AVFilter *f, const char *name)
{
    AVFilterContext *ctx = avfilter_graph_alloc_filter(g, f, name);
    if (!ctx) {
        fprintf(stderr, "avfilter_graph_alloc_filter failed\n");
        exit(1);
    }
    int r = avfilter_init_str(ctx, NULL);
    if (r < 0) {
        fprintf(stderr, "avfilter_init_str failed %d\n", r);
        exit(1);
    }
    return ctx;
}

static void linkf(AVFilterContext *src, unsigned sp, AVFilterContext *dst, unsigned dp)
{
    int r = avfilter_link(src, sp, dst, dp);
    if (r < 0) {
        fprintf(stderr, "avfilter_link failed %d\n", r);
        exit(1);
    }
}

static void vprops(AVFilterLink *l, int fmt, int w, int h, int sn, int sd)
{
    l->format = fmt;
    l->w = w;
    l->h = h;
    l->sample_aspect_ratio.num = sn;
    l->sample_aspect_ratio.den = sd;
}

static void aprops(AVFilterLink *l, int fmt, int rate, const AVChannelLayout *layout)
{
    l->format = fmt;
    l->sample_rate = rate;
    av_channel_layout_copy(&l->ch_layout, layout);
}

/* ------------------------------------------------------- channel layouts */

static AVChannelCustom custom_map[3] = {
    { .id = AV_CHAN_FRONT_LEFT,    .name = "", .opaque = NULL },
    { .id = AV_CHAN_FRONT_RIGHT,   .name = "", .opaque = NULL },
    { .id = AV_CHAN_LOW_FREQUENCY, .name = "", .opaque = NULL },
};
/* never freed: the links deep-copy it via av_channel_layout_copy() */
static AVChannelLayout lay_custom = {
    .order = AV_CHANNEL_ORDER_CUSTOM, .nb_channels = 3, .u.map = custom_map,
};
/* named custom map: forces the "N channels(X@name + ...)" listing */
static AVChannelCustom named_map[2] = {
    { .id = AV_CHAN_FRONT_LEFT,  .name = "foo", .opaque = NULL },
    { .id = AV_CHAN_FRONT_RIGHT, .name = "bar", .opaque = NULL },
};
static AVChannelLayout lay_named = {
    .order = AV_CHANNEL_ORDER_CUSTOM, .nb_channels = 2, .u.map = named_map,
};
static AVChannelLayout lay_mono, lay_stereo, lay_51, lay_71, lay_fl;
static AVChannelLayout lay_ambi1, lay_ambi2, lay_ambi1x, lay_unspec;

static void init_layouts(void)
{
    av_channel_layout_default(&lay_mono, 1);
    av_channel_layout_default(&lay_stereo, 2);
    av_channel_layout_default(&lay_51, 6);
    av_channel_layout_default(&lay_71, 8);
    av_channel_layout_from_mask(&lay_fl, 0x1); /* FL only: not a named layout */
    lay_ambi1.order = AV_CHANNEL_ORDER_AMBISONIC; lay_ambi1.nb_channels = 4; lay_ambi1.u.mask = 0;
    lay_ambi2.order = AV_CHANNEL_ORDER_AMBISONIC; lay_ambi2.nb_channels = 9; lay_ambi2.u.mask = 0;
    lay_ambi1x.order = AV_CHANNEL_ORDER_AMBISONIC; lay_ambi1x.nb_channels = 5; lay_ambi1x.u.mask = 0x1;
    lay_unspec.order = AV_CHANNEL_ORDER_UNSPEC; lay_unspec.nb_channels = 0; lay_unspec.u.mask = 0;
}

/* --------------------------------------------------------- transcript out */

static void print_escaped(const char *s)
{
    for (const char *p = s; *p; p++) {
        switch (*p) {
        case '\\': fputs("\\\\", stdout); break;
        case '\n': fputs("\\n", stdout); break;
        default:   fputc(*p, stdout);
        }
    }
}

static void dump_graph(const char *tag, AVFilterGraph *g, const char *opts)
{
    char *d = avfilter_graph_dump(g, opts);
    P("DUMP %s %d %zu", tag, d != NULL, d ? strlen(d) : (size_t)0);
    if (d) {
        printf("TEXT %s ", tag);
        print_escaped(d);
        printf("\n");
        av_free(d);
    }
}

static void d2b_test(const char *tag, AVFilterGraph *g)
{
    AVBPrint bp;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_COUNT_ONLY);
    avfilter_graph_dump_to_buf(&bp, g);
    P("D2B %s count %u", tag, bp.len);

    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    avfilter_graph_dump_to_buf(&bp, g);
    char *s = NULL;
    av_bprint_finalize(&bp, &s);
    P("D2B %s real %zu", tag, s ? strlen(s) : (size_t)0);
    printf("D2B %s text ", tag);
    if (s)
        print_escaped(s);
    printf("\n");
    av_free(s);
}

static void plp_test(const char *tag, AVFilterLink *l)
{
    int ret = print_link_prop(NULL, l);
    P("PLP %s null %d", tag, ret);

    AVBPrint bp;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_COUNT_ONLY);
    ret = print_link_prop(&bp, l);
    P("PLP %s count %d %u", tag, ret, bp.len);

    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    ret = print_link_prop(&bp, l);
    char *s = NULL;
    av_bprint_finalize(&bp, &s);
    P("PLP %s real %d %zu %s", tag, ret, s ? strlen(s) : (size_t)0, s ? s : "NULL");
    av_free(s);
}

/* print_link_prop() returns buf->len — the TOTAL buffer length, not the
 * property length (upstream quirk).  With a pre-filled buffer the return
 * value must exceed the property length by the prefix length. */
static void plp_nonempty_test(const char *tag, AVFilterLink *l)
{
    AVBPrint bp;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    av_bprintf(&bp, "PREFIX:");
    int ret = print_link_prop(&bp, l);
    char *s = NULL;
    av_bprint_finalize(&bp, &s);
    P("PLP %s nonempty %d %zu %s", tag, ret, s ? strlen(s) : (size_t)0, s ? s : "NULL");
    av_free(s);
}

/* --------------------------------------------------------------- scenarios */

static void test_empty(void)
{
    SEC("empty");
    AVFilterGraph *g = graph_alloc();
    dump_graph("empty", g, NULL);
    dump_graph("empty.opts", g, "foo=bar:baz=1");
    d2b_test("empty", g);
    avfilter_graph_free(&g);
}

static void test_vchain(void)
{
    SEC("vchain");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *nul = addf(g, &vnull_filter.p, "nul");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    linkf(src, 0, nul, 0);
    linkf(nul, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 4, 3);
    vprops(nul->outputs[0], AV_PIX_FMT_YUV444P, 1280, 720, 1, 1);
    dump_graph("vchain", g, NULL);
    d2b_test("vchain", g);
    plp_test("vchain.l0", src->outputs[0]);
    plp_test("vchain.l1", nul->outputs[0]);
    plp_nonempty_test("vchain.l0", src->outputs[0]);
    avfilter_graph_free(&g);
}

static void test_achain(void)
{
    SEC("achain");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &asrc_filter.p, "asrc");
    AVFilterContext *nul = addf(g, &anull_filter.p, "anull");
    AVFilterContext *snk = addf(g, &asink_filter.p, "asnk");
    linkf(src, 0, nul, 0);
    linkf(nul, 0, snk, 0);
    aprops(src->outputs[0], AV_SAMPLE_FMT_S16, 48000, &lay_stereo);
    aprops(nul->outputs[0], AV_SAMPLE_FMT_FLTP, 44100, &lay_51);
    dump_graph("achain", g, NULL);
    d2b_test("achain", g);
    plp_test("achain.l0", src->outputs[0]);
    plp_test("achain.l1", nul->outputs[0]);
    plp_nonempty_test("achain.l1", nul->outputs[0]);
    avfilter_graph_free(&g);
}

static void test_merge(void)
{
    SEC("merge");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *l = addf(g, &vsrc_filter.p, "left");
    AVFilterContext *r = addf(g, &vsrc_filter.p, "right");
    AVFilterContext *m = addf(g, &two_in_filter.p, "merge");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    linkf(l, 0, m, 0);
    linkf(r, 0, m, 1);
    linkf(m, 0, snk, 0);
    vprops(l->outputs[0], AV_PIX_FMT_YUV420P, 320, 240, 0, 1);
    vprops(r->outputs[0], AV_PIX_FMT_RGB24, 320, 240, 1, 1);
    vprops(m->outputs[0], AV_PIX_FMT_YUV420P, 320, 240, 0, 1);
    dump_graph("merge", g, NULL);
    d2b_test("merge", g);
    plp_test("merge.l0", l->outputs[0]);
    plp_test("merge.l1", r->outputs[0]);
    plp_test("merge.out", m->outputs[0]);
    avfilter_graph_free(&g);
}

static void test_split(void)
{
    SEC("split");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *sp = addf(g, &split_filter.p, "split");
    AVFilterContext *s1 = addf(g, &vsink_filter.p, "s1");
    AVFilterContext *s2 = addf(g, &vsink_filter.p, "s2");
    linkf(src, 0, sp, 0);
    linkf(sp, 0, s1, 0);
    linkf(sp, 1, s2, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(sp->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(sp->outputs[1], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("split", g, NULL);
    d2b_test("split", g);
    avfilter_graph_free(&g);
}

static void test_three_in(void)
{
    SEC("three_in");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *s0 = addf(g, &vsrc_filter.p, "s0");
    AVFilterContext *s1 = addf(g, &vsrc_filter.p, "s1");
    AVFilterContext *s2 = addf(g, &vsrc_filter.p, "s2");
    AVFilterContext *m = addf(g, &three_in_filter.p, "tri");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    linkf(s0, 0, m, 0);
    linkf(s1, 0, m, 1);
    linkf(s2, 0, m, 2);
    linkf(m, 0, snk, 0);
    vprops(s0->outputs[0], AV_PIX_FMT_YUV420P, 16, 16, 1, 1);
    vprops(s1->outputs[0], AV_PIX_FMT_YUV422P, 32, 16, 1, 1);
    vprops(s2->outputs[0], AV_PIX_FMT_YUV444P, 48, 16, 1, 1);
    vprops(m->outputs[0], AV_PIX_FMT_YUV420P, 48, 16, 1, 1);
    dump_graph("three_in", g, NULL);
    d2b_test("three_in", g);
    avfilter_graph_free(&g);
}

static void test_one_in_three_out(void)
{
    SEC("one_in_three_out");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *fan = addf(g, &one_in_three_out_filter.p, "fan");
    AVFilterContext *s0 = addf(g, &vsink_filter.p, "s0");
    AVFilterContext *s1 = addf(g, &vsink_filter.p, "s1");
    AVFilterContext *s2 = addf(g, &vsink_filter.p, "s2");
    linkf(src, 0, fan, 0);
    linkf(fan, 0, s0, 0);
    linkf(fan, 1, s1, 0);
    linkf(fan, 2, s2, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(fan->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(fan->outputs[1], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(fan->outputs[2], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("one_in_three_out", g, NULL);
    d2b_test("one_in_three_out", g);
    avfilter_graph_free(&g);
}

static void test_two_in_two_out(void)
{
    SEC("two_in_two_out");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *a = addf(g, &vsrc_filter.p, "a");
    AVFilterContext *b = addf(g, &vsrc_filter.p, "b");
    AVFilterContext *twin = addf(g, &two_in_two_out_filter.p, "twin");
    AVFilterContext *s0 = addf(g, &vsink_filter.p, "s0");
    AVFilterContext *s1 = addf(g, &vsink_filter.p, "s1");
    linkf(a, 0, twin, 0);
    linkf(b, 0, twin, 1);
    linkf(twin, 0, s0, 0);
    linkf(twin, 1, s1, 0);
    vprops(a->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(b->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(twin->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(twin->outputs[1], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("two_in_two_out", g, NULL);
    d2b_test("two_in_two_out", g);
    avfilter_graph_free(&g);
}

static void test_four_in(void)
{
    SEC("four_in");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *s[4];
    char names[4][8];
    for (int i = 0; i < 4; i++) {
        snprintf(names[i], sizeof(names[i]), "s%d", i);
        s[i] = addf(g, &vsrc_filter.p, names[i]);
    }
    AVFilterContext *m = addf(g, &four_in_filter.p, "four");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    for (int i = 0; i < 4; i++)
        linkf(s[i], 0, m, i);
    linkf(m, 0, snk, 0);
    for (int i = 0; i < 4; i++)
        vprops(s[i]->outputs[0], AV_PIX_FMT_YUV420P, 16 * (i + 1), 16, 1, 1);
    vprops(m->outputs[0], AV_PIX_FMT_YUV420P, 64, 16, 1, 1);
    dump_graph("four_in", g, NULL);
    d2b_test("four_in", g);
    avfilter_graph_free(&g);
}

static void test_four_out(void)
{
    SEC("four_out");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *fan = addf(g, &four_out_filter.p, "fan4");
    AVFilterContext *s[4];
    char names[4][8];
    for (int i = 0; i < 4; i++) {
        snprintf(names[i], sizeof(names[i]), "k%d", i);
        s[i] = addf(g, &vsink_filter.p, names[i]);
    }
    linkf(src, 0, fan, 0);
    for (int i = 0; i < 4; i++)
        linkf(fan, i, s[i], 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    for (int i = 0; i < 4; i++)
        vprops(fan->outputs[i], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("four_out", g, NULL);
    d2b_test("four_out", g);
    avfilter_graph_free(&g);
}

static void test_five_in(void)
{
    SEC("five_in");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *s[5];
    char names[5][8];
    for (int i = 0; i < 5; i++) {
        snprintf(names[i], sizeof(names[i]), "q%d", i);
        s[i] = addf(g, &vsrc_filter.p, names[i]);
    }
    AVFilterContext *m = addf(g, &five_in_filter.p, "five");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    for (int i = 0; i < 5; i++)
        linkf(s[i], 0, m, i);
    linkf(m, 0, snk, 0);
    for (int i = 0; i < 5; i++)
        vprops(s[i]->outputs[0], AV_PIX_FMT_YUV420P, 8 * (i + 1), 8, 1, 1);
    vprops(m->outputs[0], AV_PIX_FMT_YUV420P, 40, 8, 1, 1);
    dump_graph("five_in", g, NULL);
    d2b_test("five_in", g);
    avfilter_graph_free(&g);
}

static void test_nop(void)
{
    SEC("nop");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *nop = addf(g, &nop_filter.p, "nop");
    (void)nop;
    dump_graph("nop", g, NULL);
    d2b_test("nop", g);
    avfilter_graph_free(&g);

    /* a pad-less filter mixed into a normal graph, inserted first */
    AVFilterGraph *g2 = graph_alloc();
    AVFilterContext *n2 = addf(g2, &nop_filter.p, "nop");
    AVFilterContext *src = addf(g2, &vsrc_filter.p, "src");
    AVFilterContext *snk = addf(g2, &vsink_filter.p, "snk");
    (void)n2;
    linkf(src, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("nop.mixed", g2, NULL);
    d2b_test("nop.mixed", g2);
    avfilter_graph_free(&g2);
}

static void test_unknown_fmt(void)
{
    SEC("unknown_fmt");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *nul = addf(g, &vnull_filter.p, "nul");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    linkf(src, 0, nul, 0);
    linkf(nul, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_NONE, 0, 0, 0, 0);
    vprops(nul->outputs[0], AV_PIX_FMT_NONE, 0, 0, 0, 0);
    dump_graph("unknown_fmt", g, NULL);
    d2b_test("unknown_fmt", g);
    plp_test("unknown_fmt.l0", src->outputs[0]);
    avfilter_graph_free(&g);

    AVFilterGraph *g2 = graph_alloc();
    AVFilterContext *asrc = addf(g2, &asrc_filter.p, "asrc");
    AVFilterContext *anul = addf(g2, &anull_filter.p, "anull");
    AVFilterContext *asnk = addf(g2, &asink_filter.p, "asnk");
    linkf(asrc, 0, anul, 0);
    linkf(anul, 0, asnk, 0);
    aprops(asrc->outputs[0], AV_SAMPLE_FMT_NONE, 0, &lay_unspec);
    aprops(anul->outputs[0], AV_SAMPLE_FMT_NONE, 0, &lay_unspec);
    dump_graph("unknown_fmt.audio", g2, NULL);
    d2b_test("unknown_fmt.audio", g2);
    plp_test("unknown_fmt.audio.l0", asrc->outputs[0]);
    avfilter_graph_free(&g2);
}

static void test_data_type(void)
{
    SEC("data_type");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &dsrc_filter.p, "dsrc");
    AVFilterContext *nul = addf(g, &data_filter.p, "dnul");
    AVFilterContext *snk = addf(g, &dsnk_filter.p, "dsnk");
    linkf(src, 0, nul, 0);
    linkf(nul, 0, snk, 0);
    vprops(src->outputs[0], 0, 0, 0, 0, 0);
    vprops(nul->outputs[0], 0, 0, 0, 0, 0);
    dump_graph("data_type", g, NULL);
    d2b_test("data_type", g);
    plp_test("data_type.l0", src->outputs[0]);
    avfilter_graph_free(&g);
}

static void test_unk_type(void)
{
    SEC("unk_type");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &usrc_filter.p, "usrc");
    AVFilterContext *nul = addf(g, &unk_filter.p, "unul");
    AVFilterContext *snk = addf(g, &usnk_filter.p, "usnk");
    linkf(src, 0, nul, 0);
    linkf(nul, 0, snk, 0);
    vprops(src->outputs[0], 0, 0, 0, 0, 0);
    vprops(nul->outputs[0], 0, 0, 0, 0, 0);
    dump_graph("unk_type", g, NULL);
    d2b_test("unk_type", g);
    plp_test("unk_type.l0", src->outputs[0]);
    avfilter_graph_free(&g);
}

static void test_long_names(void)
{
    SEC("long_names");
    /* long instance name + long pad names, short type name */
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "s");
    AVFilterContext *ln = addf(g, &longname_filter.p, "instance_with_a_rather_long_name");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "k");
    linkf(src, 0, ln, 0);
    linkf(ln, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(ln->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("long_names", g, NULL);
    d2b_test("long_names", g);
    avfilter_graph_free(&g);

    /* 1-char type name, long instance name */
    AVFilterGraph *g2 = graph_alloc();
    AVFilterContext *src2 = addf(g2, &vsrc_filter.p, "s");
    AVFilterContext *a1 = addf(g2, &a.p, "a_somewhat_longer_instance_name");
    AVFilterContext *snk2 = addf(g2, &vsink_filter.p, "k");
    linkf(src2, 0, a1, 0);
    linkf(a1, 0, snk2, 0);
    vprops(src2->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(a1->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("long_names.shorttype", g2, NULL);
    d2b_test("long_names.shorttype", g2);
    avfilter_graph_free(&g2);

    /* long type name, 1-char instance name */
    AVFilterGraph *g3 = graph_alloc();
    AVFilterContext *src3 = addf(g3, &vsrc_filter.p, "s");
    AVFilterContext *lg = addf(g3, &averylongfilternamethatkeepsgoing.p, "z");
    AVFilterContext *snk3 = addf(g3, &vsink_filter.p, "k");
    linkf(src3, 0, lg, 0);
    linkf(lg, 0, snk3, 0);
    vprops(src3->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(lg->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("long_names.longtype", g3, NULL);
    d2b_test("long_names.longtype", g3);
    avfilter_graph_free(&g3);

    /* short pad names vs long pad names on the two sides of one filter */
    AVFilterGraph *g4 = graph_alloc();
    AVFilterContext *src4 = addf(g4, &shortsrc_filter.p, "sh");
    AVFilterContext *mid1 = addf(g4, &shortname_filter.p, "mid1");
    AVFilterContext *mid2 = addf(g4, &longname_filter.p, "mid2");
    AVFilterContext *snk4 = addf(g4, &shortsnk_filter.p, "sk");
    linkf(src4, 0, mid1, 0);
    linkf(mid1, 0, mid2, 0);
    linkf(mid2, 0, snk4, 0);
    vprops(src4->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(mid1->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(mid2->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("long_names.pads", g4, NULL);
    d2b_test("long_names.pads", g4);
    avfilter_graph_free(&g4);
}

static void test_empty_name(void)
{
    SEC("empty_name");
    /* a zero-length instance name: lname == 0, the name row is blank */
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *nul = addf(g, &vnull_filter.p, "");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    linkf(src, 0, nul, 0);
    linkf(nul, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(nul->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("empty_name", g, NULL);
    d2b_test("empty_name", g);
    avfilter_graph_free(&g);
}

static void test_fan_in_same_src(void)
{
    SEC("fan_in_same_src");
    /* both inputs of the merge come from the same source filter */
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *sp = addf(g, &split_filter.p, "sp");
    AVFilterContext *m = addf(g, &two_in_filter.p, "m");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    linkf(src, 0, sp, 0);
    linkf(sp, 0, m, 0);
    linkf(sp, 1, m, 1);
    linkf(m, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(sp->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(sp->outputs[1], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(m->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("fan_in_same_src", g, NULL);
    d2b_test("fan_in_same_src", g);
    avfilter_graph_free(&g);
}

static void test_nonascii_name(void)
{
    SEC("nonascii_name");
    /* multi-byte UTF-8 instance names: the name row is padded by BYTES
     * (C %-*s), not by characters */
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *nul = addf(g, &vnull_filter.p, "caf\xC3\xA9");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    linkf(src, 0, nul, 0);
    linkf(nul, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(nul->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("nonascii_name.cafe", g, NULL);
    d2b_test("nonascii_name.cafe", g);
    avfilter_graph_free(&g);

    AVFilterGraph *g2 = graph_alloc();
    AVFilterContext *src2 = addf(g2, &vsrc_filter.p, "src");
    AVFilterContext *nul2 = addf(g2, &vnull_filter.p,
                                 "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E");
    AVFilterContext *snk2 = addf(g2, &vsink_filter.p, "snk");
    linkf(src2, 0, nul2, 0);
    linkf(nul2, 0, snk2, 0);
    vprops(src2->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(nul2->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("nonascii_name.cjk", g2, NULL);
    d2b_test("nonascii_name.cjk", g2);
    avfilter_graph_free(&g2);
}

static void test_mixed_types(void)
{
    SEC("mixed_types");
    /* one filter whose input link is video and output link is audio */
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *mx = addf(g, &mix_filter.p, "mx");
    AVFilterContext *snk = addf(g, &asink_filter.p, "asnk");
    linkf(src, 0, mx, 0);
    linkf(mx, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    aprops(mx->outputs[0], AV_SAMPLE_FMT_S16, 48000, &lay_stereo);
    dump_graph("mixed_types", g, NULL);
    d2b_test("mixed_types", g);
    plp_test("mixed_types.in", src->outputs[0]);
    plp_test("mixed_types.out", mx->outputs[0]);
    avfilter_graph_free(&g);
}

static void test_sar_variants(void)
{
    SEC("sar_variants");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *n1 = addf(g, &vnull_filter.p, "n1");
    AVFilterContext *n2 = addf(g, &vnull_filter.p, "n2");
    AVFilterContext *n3 = addf(g, &vnull_filter.p, "n3");
    AVFilterContext *n4 = addf(g, &vnull_filter.p, "n4");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    linkf(src, 0, n1, 0);
    linkf(n1, 0, n2, 0);
    linkf(n2, 0, n3, 0);
    linkf(n3, 0, n4, 0);
    linkf(n4, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 0, 1);
    vprops(n1->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(n2->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 25, 24);
    vprops(n3->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, -3, 4);
    vprops(n4->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 100, 1);
    dump_graph("sar_variants", g, NULL);
    d2b_test("sar_variants", g);
    plp_test("sar_variants.l2", n2->outputs[0]);
    plp_test("sar_variants.l3", n3->outputs[0]);
    plp_test("sar_variants.l4", n4->outputs[0]);
    avfilter_graph_free(&g);
}

static void test_layouts_native(void)
{
    SEC("layouts_native");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &asrc_filter.p, "src");
    AVFilterContext *n1 = addf(g, &anull_filter.p, "n1");
    AVFilterContext *n2 = addf(g, &anull_filter.p, "n2");
    AVFilterContext *n3 = addf(g, &anull_filter.p, "n3");
    AVFilterContext *n4 = addf(g, &anull_filter.p, "n4");
    AVFilterContext *snk = addf(g, &asink_filter.p, "snk");
    linkf(src, 0, n1, 0);
    linkf(n1, 0, n2, 0);
    linkf(n2, 0, n3, 0);
    linkf(n3, 0, n4, 0);
    linkf(n4, 0, snk, 0);
    aprops(src->outputs[0], AV_SAMPLE_FMT_U8, 8000, &lay_mono);
    aprops(n1->outputs[0], AV_SAMPLE_FMT_S16, 16000, &lay_stereo);
    aprops(n2->outputs[0], AV_SAMPLE_FMT_S32, 22050, &lay_51);
    aprops(n3->outputs[0], AV_SAMPLE_FMT_DBL, 96000, &lay_71);
    aprops(n4->outputs[0], AV_SAMPLE_FMT_FLT, 12345, &lay_fl);
    dump_graph("layouts_native", g, NULL);
    d2b_test("layouts_native", g);
    plp_test("layouts_native.l4", n4->outputs[0]);
    avfilter_graph_free(&g);
}

static void test_layouts_special(void)
{
    SEC("layouts_special");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &asrc_filter.p, "src");
    AVFilterContext *n1 = addf(g, &anull_filter.p, "n1");
    AVFilterContext *n2 = addf(g, &anull_filter.p, "n2");
    AVFilterContext *n3 = addf(g, &anull_filter.p, "n3");
    AVFilterContext *n4 = addf(g, &anull_filter.p, "n4");
    AVFilterContext *n5 = addf(g, &anull_filter.p, "n5");
    AVFilterContext *n6 = addf(g, &anull_filter.p, "n6");
    AVFilterContext *snk = addf(g, &asink_filter.p, "snk");
    linkf(src, 0, n1, 0);
    linkf(n1, 0, n2, 0);
    linkf(n2, 0, n3, 0);
    linkf(n3, 0, n4, 0);
    linkf(n4, 0, n5, 0);
    linkf(n5, 0, n6, 0);
    linkf(n6, 0, snk, 0);
    aprops(src->outputs[0], AV_SAMPLE_FMT_S16P, 48000, &lay_custom);
    aprops(n1->outputs[0], AV_SAMPLE_FMT_S16P, 48000, &lay_named);
    aprops(n2->outputs[0], AV_SAMPLE_FMT_S16P, 48000, &lay_ambi1);
    aprops(n3->outputs[0], AV_SAMPLE_FMT_S16P, 48000, &lay_ambi2);
    aprops(n4->outputs[0], AV_SAMPLE_FMT_S16P, 48000, &lay_ambi1x);
    aprops(n5->outputs[0], AV_SAMPLE_FMT_S16P, 48000, &lay_unspec);
    aprops(n6->outputs[0], AV_SAMPLE_FMT_S16P, 48000, &lay_mono);
    dump_graph("layouts_special", g, NULL);
    d2b_test("layouts_special", g);
    plp_test("layouts_special.l0", src->outputs[0]);
    plp_test("layouts_special.l1", n1->outputs[0]);
    plp_test("layouts_special.l4", n4->outputs[0]);
    plp_test("layouts_special.l5", n5->outputs[0]);
    avfilter_graph_free(&g);
}

static void test_insertion_order(void)
{
    SEC("insertion_order");
    /* filters are dumped in graph->filters[] (insertion) order, not
     * topological order */
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    AVFilterContext *nul = addf(g, &vnull_filter.p, "nul");
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    linkf(src, 0, nul, 0);
    linkf(nul, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(nul->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("insertion_order", g, NULL);
    d2b_test("insertion_order", g);
    avfilter_graph_free(&g);
}

static void test_options(void)
{
    SEC("options");
    AVFilterGraph *g = graph_alloc();
    AVFilterContext *src = addf(g, &vsrc_filter.p, "src");
    AVFilterContext *nul = addf(g, &vnull_filter.p, "nul");
    AVFilterContext *snk = addf(g, &vsink_filter.p, "snk");
    linkf(src, 0, nul, 0);
    linkf(nul, 0, snk, 0);
    vprops(src->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(nul->outputs[0], AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    dump_graph("options.null", g, NULL);
    dump_graph("options.empty", g, "");
    dump_graph("options.str", g, "scale_sws_opts=flags=bicubic");
    avfilter_graph_free(&g);
}

int main(void)
{
    av_log_set_level(AV_LOG_DEBUG);
    av_log_set_callback(log_cb);
    init_layouts();

    P("VER 9.1");
    test_empty();
    test_vchain();
    test_achain();
    test_merge();
    test_split();
    test_three_in();
    test_one_in_three_out();
    test_two_in_two_out();
    test_four_in();
    test_four_out();
    test_five_in();
    test_nop();
    test_unknown_fmt();
    test_data_type();
    test_unk_type();
    test_long_names();
    test_empty_name();
    test_fan_in_same_src();
    test_nonascii_name();
    test_mixed_types();
    test_sar_variants();
    test_layouts_native();
    test_layouts_special();
    test_insertion_order();
    test_options();
    P("DONE");
    return 0;
}
