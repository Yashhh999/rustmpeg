/*
 * C oracle harness for libavfilter/video.c (FFmpeg release/9.1).
 *
 * Compiles the *verbatim* upstream libavfilter/video.c against the FFmpeg
 * 9.1 source tree and static libavutil, drives every function in the file
 * with deterministic inputs and dumps the results.  The stdout blob is the
 * fixture embedded in ../fixtures/oracle_filter_video.txt and replayed
 * against the Rust port by ../oracle_filter_video.rs.
 *
 * Build (paths match the swarm image):
 *
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9/libavutil \
 *       -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
 *       -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
 *       -DHAVE_AV_CONFIG_H -std=c17 \
 *       -o /tmp/opencode/videoharness/oracle \
 *       harness.c /home/vscode/ffmpeg9/libavfilter/video.c \
 *       /home/vscode/ffmpeg9/libavutil/libavutil.a -lm -lpthread -latomic -lz
 *
 * Run: ./oracle > fixture.txt   (no ASLR-dependent output; see the
 * address-dependence policy below)
 *
 * Wire format (one record per line):
 *
 *   VERSION 9.1
 *   PAD <name> <type>
 *   CPUMAXALIGN <n>
 *   BUF2 <tag> <align> <ret> [frame fields]
 *   BUF  <tag> <ret> [frame fields]
 *   NULL <tag> <ret> [frame fields]
 *   HWP  <tag> <ret> [frame fields]
 *   GET  <tag> <ret> [frame fields]
 *   SEQ  <tag> <step> <align> <ret> [frame fields]
 *   REUSE <tag> <same>
 *
 * Frame fields:
 *   fmt=.. w=.. h=.. sar=../.. cs=.. cr=.. am=.. cl=..
 *   ls=..,..,..,.. p0=<size>/<off> p1=.. p2=.. p3=.. zero=<0|1>
 *   [pal0=........ pal1=........ pal255=........]
 *
 * <off> is the decimal data[i] - buf[i]->data offset, or the sentinel `?`.
 *
 * Address-dependence policy (same as the framepool oracle):
 *
 * * data[i] - buf[i]->data for pool align > 16: the reference build's
 *   av_malloc returns 16-byte-aligned bases, so FFALIGN(base, align)
 *   depends on base mod align.  The harness prints `?` there (the Rust
 *   replay prints the same sentinel).  For align <= 16 the offset is
 *   always 0 and is compared.
 * * pool-pointer equality across a free (REUSE) is compared, never the
 *   pointer value itself.
 *
 * CPU pinning: the reference build (--disable-asm) detects no SIMD flags,
 * so av_cpu_max_align() is 8.  The harness calls av_force_cpu_flags(0) to
 * make that deterministic on any host; the Rust replay does the same.
 *
 * Hardware contexts: no hardware device exists on the test host, so the
 * harness fabricates an FFHWFramesContext whose hw_type is a zeroed
 * HWContextType (all callbacks NULL).  av_hwframe_get_buffer() then
 * returns ENOSYS and av_hwframe_get_transfer_buffer() fails through
 * ff_frame_get_video_buffer()'s format/size validation — both paths are
 * deterministic and match the Rust port (which has no hw backends and
 * returns EINVAL).  The hw *success* paths are not differentially
 * observable and are not exercised.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

#include "libavutil/avassert.h"
#include "libavutil/buffer.h"
#include "libavutil/cpu.h"
#include "libavutil/frame.h"
#include "libavutil/framepool.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_internal.h"
#include "libavutil/imgutils.h"
#include "libavutil/mem.h"
#include "libavutil/pixfmt.h"
#include "libavutil/rational.h"

#include "libavfilter/avfilter.h"
#include "libavfilter/avfilter_internal.h"
#include "libavfilter/filters.h"
#include "libavfilter/video.h"

/* ------------------------------------------------------------------ */
/* fabricated hardware frames context                                  */
/* ------------------------------------------------------------------ */

static const HWContextType fake_hw_type = {
    .type = AV_HWDEVICE_TYPE_NONE,
    .name = "fake",
};

static void fake_ctx_free(void *opaque, uint8_t *data)
{
    (void)opaque;
    av_freep(&data);
}

/* An AVBufferRef whose data is a zeroed FFHWFramesContext with p.format
 * set and hw_type pointing at fake_hw_type (frames_get_buffer == NULL). */
static AVBufferRef *make_fake_hwframes(int format)
{
    FFHWFramesContext *ctxi = av_mallocz(sizeof(*ctxi));
    AVBufferRef *ref;
    if (!ctxi)
        return NULL;
    ctxi->p.format = format;
    ctxi->hw_type = &fake_hw_type;
    ref = av_buffer_create((uint8_t *)ctxi, sizeof(*ctxi), fake_ctx_free, NULL, 0);
    if (!ref)
        av_freep(&ctxi);
    return ref;
}

/* ------------------------------------------------------------------ */
/* link construction                                                   */
/* ------------------------------------------------------------------ */

static AVFilterPad video_default_pad = { .name = "default", .type = AVMEDIA_TYPE_VIDEO };

typedef struct {
    int fmt, w, h;
    int sar_num, sar_den;
    int cs, cr, am, cl;
} LinkProps;

static FilterLinkInternal *make_li(const LinkProps *p, AVFilterPad *pad)
{
    FilterLinkInternal *li = av_mallocz(sizeof(*li));
    if (!li)
        return NULL;
    li->l.pub.format = p->fmt;
    li->l.pub.w = p->w;
    li->l.pub.h = p->h;
    li->l.pub.sample_aspect_ratio.num = p->sar_num;
    li->l.pub.sample_aspect_ratio.den = p->sar_den;
    li->l.pub.colorspace = p->cs;
    li->l.pub.color_range = p->cr;
    li->l.pub.alpha_mode = p->am;
    li->l.pub.chroma_location = p->cl;
    li->l.pub.dstpad = pad;
    return li;
}

static void free_li(FilterLinkInternal *li)
{
    if (!li)
        return;
    ff_frame_pool_uninit(&li->frame_pool);
    av_buffer_unref(&li->l.hw_frames_ctx);
    av_freep(&li);
}

/* Wire up in_li->dst->outputs[0] = out_li (the null/hwupload indirection). */
static void wire_dst(FilterLinkInternal *in_li, FilterLinkInternal *out_li)
{
    static AVFilterLink *out_links[1];
    static AVFilterContext dst_ctx;
    memset(&dst_ctx, 0, sizeof(dst_ctx));
    out_links[0] = &out_li->l.pub;
    dst_ctx.outputs = out_links;
    dst_ctx.nb_outputs = 1;
    in_li->l.pub.dst = &dst_ctx;
}

/* ------------------------------------------------------------------ */
/* frame dump                                                          */
/* ------------------------------------------------------------------ */

static void dump_frame_fields(AVFrame *f, int align)
{
    int offsets = align > 0 && align <= 16;
    int allzero = 1;
    printf("fmt=%d w=%d h=%d sar=%d/%d cs=%d cr=%d am=%d cl=%d",
           f->format, f->width, f->height,
           f->sample_aspect_ratio.num, f->sample_aspect_ratio.den,
           f->colorspace, f->color_range, f->alpha_mode, f->chroma_location);
    printf(" ls=%d,%d,%d,%d",
           f->linesize[0], f->linesize[1], f->linesize[2], f->linesize[3]);
    for (int i = 0; i < 4; i++) {
        if (!f->buf[i]) {
            printf(" p%d=-", i);
            continue;
        }
        printf(" p%d=%" PRIu64, i, (uint64_t)f->buf[i]->size);
        if (offsets)
            printf("/%" PRId64, (int64_t)(f->data[i] - f->buf[i]->data));
        else
            printf("/?");
        for (size_t j = 0; j < f->buf[i]->size; j++) {
            if (f->buf[i]->data[j]) {
                allzero = 0;
                break;
            }
        }
        if (!allzero)
            break;
    }
    printf(" zero=%d", allzero);
    if (f->format == AV_PIX_FMT_PAL8 && f->buf[1] && f->data[1]) {
        const uint32_t *pal = (const uint32_t *)f->data[1];
        printf(" pal0=%08" PRIx32 " pal1=%08" PRIx32 " pal255=%08" PRIx32,
               pal[0], pal[1], pal[255]);
    }
}

/* ------------------------------------------------------------------ */
/* record printers                                                     */
/* ------------------------------------------------------------------ */

static void print_buf2(const char *tag, FilterLinkInternal *li, int w, int h, int align)
{
    AVFrame *f = ff_default_get_video_buffer2(&li->l.pub, w, h, align);
    printf("BUF2 %s %d %d", tag, align, f ? 0 : 1);
    if (f) {
        printf(" ");
        dump_frame_fields(f, align);
    }
    printf("\n");
    av_frame_free(&f);
}

static void print_buf(const char *tag, FilterLinkInternal *li, int w, int h)
{
    AVFrame *f = ff_default_get_video_buffer(&li->l.pub, w, h);
    printf("BUF %s %d", tag, f ? 0 : 1);
    if (f) {
        printf(" ");
        dump_frame_fields(f, (int)av_cpu_max_align());
    }
    printf("\n");
    av_frame_free(&f);
}

static void print_null(const char *tag, FilterLinkInternal *in_li,
                       FilterLinkInternal *out_li, int w, int h)
{
    wire_dst(in_li, out_li);
    AVFrame *f = ff_null_get_video_buffer(&in_li->l.pub, w, h);
    printf("NULL %s %d", tag, f ? 0 : 1);
    if (f) {
        printf(" ");
        dump_frame_fields(f, (int)av_cpu_max_align());
    }
    printf("\n");
    av_frame_free(&f);
}

static void print_hwp(const char *tag, FilterLinkInternal *in_li,
                      FilterLinkInternal *out_li, int w, int h)
{
    wire_dst(in_li, out_li);
    AVFrame *f = ff_hwupload_get_video_buffer(&in_li->l.pub, w, h);
    printf("HWP %s %d", tag, f ? 0 : 1);
    if (f) {
        printf(" ");
        dump_frame_fields(f, (int)av_cpu_max_align());
    }
    printf("\n");
    av_frame_free(&f);
}

static void print_seq(const char *tag, int step, FilterLinkInternal *li,
                      int w, int h, int align)
{
    AVFrame *f = ff_default_get_video_buffer2(&li->l.pub, w, h, align);
    printf("SEQ %s %d %d %d", tag, step, align, f ? 0 : 1);
    if (f) {
        printf(" ");
        dump_frame_fields(f, align);
    }
    printf("\n");
    av_frame_free(&f);
}

static void print_reuse(const char *tag, FilterLinkInternal *li, int w, int h, int align)
{
    AVFrame *f1 = ff_default_get_video_buffer2(&li->l.pub, w, h, align);
    const void *p1 = f1 && f1->buf[0] ? f1->buf[0]->data : NULL;
    av_frame_free(&f1);
    AVFrame *f2 = ff_default_get_video_buffer2(&li->l.pub, w, h, align);
    const void *p2 = f2 && f2->buf[0] ? f2->buf[0]->data : NULL;
    printf("REUSE %s %d\n", tag, p1 && p2 && p1 == p2);
    av_frame_free(&f2);
}

/* ------------------------------------------------------------------ */
/* get_buffer.video callbacks for the GET records                      */
/* ------------------------------------------------------------------ */

static AVFrame *sentinel_get_buffer(AVFilterLink *link, int w, int h)
{
    (void)link; (void)w; (void)h;
    AVFrame *f = av_frame_alloc();
    f->format = 42;
    f->width = 7;
    f->height = 9;
    f->sample_aspect_ratio.num = 3;
    f->sample_aspect_ratio.den = 4;
    f->colorspace = 5;
    f->color_range = 2;
    f->alpha_mode = 1;
    f->chroma_location = 6;
    f->linesize[0] = 4;
    f->buf[0] = av_buffer_alloc(4);
    memset(f->buf[0]->data, 0xAA, 4);
    f->data[0] = f->buf[0]->data;
    return f;
}

static AVFrame *null_get_buffer(AVFilterLink *link, int w, int h)
{
    (void)link; (void)w; (void)h;
    return NULL;
}

static AVFilterPad sentinel_pad = {
    .name = "sentinel", .type = AVMEDIA_TYPE_VIDEO,
    .get_buffer = { .video = sentinel_get_buffer },
};
static AVFilterPad nullcb_pad = {
    .name = "nullcb", .type = AVMEDIA_TYPE_VIDEO,
    .get_buffer = { .video = null_get_buffer },
};

/* ------------------------------------------------------------------ */
/* main scenario                                                       */
/* ------------------------------------------------------------------ */

static void buf2_case(const char *base, int fmt, int w, int h,
                      int sar_num, int sar_den, int cs, int cr, int am, int cl,
                      const int *aligns, int naligns)
{
    LinkProps p = { fmt, w, h, sar_num, sar_den, cs, cr, am, cl };
    FilterLinkInternal *li = make_li(&p, &video_default_pad);
    char tag[160];
    for (int i = 0; i < naligns; i++) {
        snprintf(tag, sizeof(tag), "%s_a%d", base, aligns[i]);
        print_buf2(tag, li, w, h, aligns[i]);
    }
    free_li(li);
}

static void one_buf2(const char *tag, int fmt, int w, int h,
                     int sar_num, int sar_den, int cs, int cr, int am, int cl,
                     int align)
{
    LinkProps p = { fmt, w, h, sar_num, sar_den, cs, cr, am, cl };
    FilterLinkInternal *li = make_li(&p, &video_default_pad);
    print_buf2(tag, li, w, h, align);
    free_li(li);
}

int main(void)
{
    av_log_set_level(AV_LOG_QUIET);
    /* Pin av_cpu_max_align() to the reference build's value (8): the
     * --disable-asm oracle build detects no SIMD flags. */
    av_force_cpu_flags(0);

    printf("VERSION 9.1\n");
    printf("PAD %s %d\n",
           ff_video_default_filterpad[0].name, ff_video_default_filterpad[0].type);
    printf("CPUMAXALIGN %zu\n", av_cpu_max_align());

    /* ---- BUF2: alignment sweep on yuv420p 64x48 with link properties ---- */
    {
        static const int aligns[] = {
            1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 17, 24, 32, 48, 64, 128, 256,
        };
        buf2_case("yuv420p_64x48", AV_PIX_FMT_YUV420P, 64, 48,
                  1, 1, 1, 1, 0, 0, aligns, (int)(sizeof(aligns) / sizeof(aligns[0])));
    }

    /* ---- BUF2: formats / geometries ---- */
    one_buf2("rgb24_33x17_a16", AV_PIX_FMT_RGB24, 33, 17, 0, 1, 2, 0, 0, 0, 16);
    one_buf2("rgb24_33x17_a3", AV_PIX_FMT_RGB24, 33, 17, 0, 1, 2, 0, 0, 0, 3);
    one_buf2("gray8_7x5_a8", AV_PIX_FMT_GRAY8, 7, 5, 0, 1, 0, 0, 0, 0, 8);
    one_buf2("nv12_64x48_a16", AV_PIX_FMT_NV12, 64, 48, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("nv12_65x49_a16", AV_PIX_FMT_NV12, 65, 49, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("yuva420p_32x32_a16", AV_PIX_FMT_YUVA420P, 32, 32, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("yuv420p10le_32x32_a16", AV_PIX_FMT_YUV420P10LE, 32, 32, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("gbrp_32x32_a16", AV_PIX_FMT_GBRP, 32, 32, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("pal8_16x16_a16", AV_PIX_FMT_PAL8, 16, 16, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("pal8_16x16_a3", AV_PIX_FMT_PAL8, 16, 16, 0, 1, 0, 0, 0, 0, 3);
    one_buf2("yuv420p_1920x1080_a16", AV_PIX_FMT_YUV420P, 1920, 1080, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("yuv420p_1x1_a16", AV_PIX_FMT_YUV420P, 1, 1, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("yuv420p_63x47_a16", AV_PIX_FMT_YUV420P, 63, 47, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("yuv420p_65x49_a16", AV_PIX_FMT_YUV420P, 65, 49, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("yuv420p_64x48_a16_sar0", AV_PIX_FMT_YUV420P, 64, 48, 0, 0, 0, 0, 0, 0, 16);
    one_buf2("yuv420p_64x48_a16_props", AV_PIX_FMT_YUV420P, 64, 48,
             -3, 7, 2, 2, 1, 5, 16);

    /* ---- BUF2: error paths ---- */
    one_buf2("err_w0", AV_PIX_FMT_YUV420P, 0, 48, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("err_h0", AV_PIX_FMT_YUV420P, 64, 0, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("err_wneg", AV_PIX_FMT_YUV420P, -1, 48, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("err_hneg", AV_PIX_FMT_YUV420P, 64, -1, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("err_fmt_none", AV_PIX_FMT_NONE, 64, 48, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("err_fmt_1000", 1000, 64, 48, 0, 1, 0, 0, 0, 0, 16);
    one_buf2("err_huge", AV_PIX_FMT_YUV420P, 100000, 100000, 0, 1, 0, 0, 0, 0, 16);

    /* ---- BUF2: hardware frames context branches ---- */
    {
        /* hw format matches the link format -> av_hwframe_get_buffer()
         * path, which fails (ENOSYS) -> NULL */
        LinkProps p = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &video_default_pad);
        li->l.hw_frames_ctx = make_fake_hwframes(AV_PIX_FMT_YUV420P);
        print_buf2("hw_match_fail", li, 64, 48, 16);
        free_li(li);
    }
    {
        /* hw format differs from the link format -> falls through to the
         * software frame pool */
        LinkProps p = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &video_default_pad);
        li->l.hw_frames_ctx = make_fake_hwframes(AV_PIX_FMT_RGB24);
        print_buf2("hw_mismatch", li, 64, 48, 16);
        free_li(li);
    }

    /* ---- BUF: default alignment (av_cpu_max_align() == 8) ---- */
    {
        LinkProps p = { AV_PIX_FMT_YUV420P, 64, 48, 1, 1, 1, 1, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &video_default_pad);
        print_buf("def_yuv420p", li, 64, 48);
        free_li(li);
    }
    {
        LinkProps p = { AV_PIX_FMT_RGB24, 33, 17, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &video_default_pad);
        print_buf("def_rgb24", li, 33, 17);
        free_li(li);
    }
    {
        LinkProps p = { AV_PIX_FMT_PAL8, 16, 16, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &video_default_pad);
        print_buf("def_pal8", li, 16, 16);
        free_li(li);
    }

    /* ---- SEQ: per-link pool persistence / reinit ---- */
    {
        LinkProps p = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &video_default_pad);
        print_seq("reuse", 0, li, 64, 48, 16);
        print_seq("reuse", 1, li, 64, 48, 16);
        print_reuse("reuse", li, 64, 48, 16);
        free_li(li);
    }
    {
        LinkProps p = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &video_default_pad);
        print_seq("reinit", 0, li, 64, 48, 16);
        print_seq("reinit", 1, li, 63, 47, 16);   /* same aligned geometry */
        print_seq("reinit", 2, li, 32, 24, 16);   /* different geometry */
        print_seq("reinit", 3, li, 33, 25, 8);    /* different align */
        free_li(li);
    }
    {
        LinkProps p = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &video_default_pad);
        print_seq("reinit_fmt", 0, li, 64, 48, 16);
        /* switch the link format behind the pool's back */
        li->l.pub.format = AV_PIX_FMT_RGB24;
        print_seq("reinit_fmt", 1, li, 64, 48, 16);
        li->l.pub.format = AV_PIX_FMT_NONE;
        print_seq("reinit_fmt", 2, li, 64, 48, 16);
        free_li(li);
    }

    /* ---- NULL: link->dst->outputs[0] indirection ---- */
    {
        LinkProps pin = { AV_PIX_FMT_YUV420P, 64, 48, 1, 1, 1, 1, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_RGB24, 33, 17, 2, 3, 2, 2, 1, 5 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        print_null("null_yuv_to_rgb", in_li, out_li, 64, 48);
        free_li(in_li);
        free_li(out_li);
    }
    {
        LinkProps pin = { AV_PIX_FMT_RGB24, 33, 17, 0, 1, 0, 0, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_GRAY8, 7, 5, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        print_null("null_rgb_to_gray", in_li, out_li, 33, 17);
        free_li(in_li);
        free_li(out_li);
    }
    {
        LinkProps pin = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        print_null("null_same", in_li, out_li, 64, 48);
        free_li(in_li);
        free_li(out_li);
    }
    {
        /* output link carries a matching hw frames context: the default
         * handler takes the hw path and fails (ENOSYS) -> NULL */
        LinkProps pin = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        out_li->l.hw_frames_ctx = make_fake_hwframes(AV_PIX_FMT_YUV420P);
        print_null("null_out_hw", in_li, out_li, 64, 48);
        free_li(in_li);
        free_li(out_li);
    }
    {
        LinkProps pin = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_NONE, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        print_null("null_out_badfmt", in_li, out_li, 64, 48);
        free_li(in_li);
        free_li(out_li);
    }

    /* ---- HWP: hwupload ---- */
    {
        /* no hw context anywhere -> default path on the input link */
        LinkProps pin = { AV_PIX_FMT_YUV420P, 64, 48, 1, 1, 1, 1, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        print_hwp("hwp_nohw", in_li, out_li, 64, 48);
        free_li(in_li);
        free_li(out_li);
    }
    {
        /* both links carry hw contexts -> default path on the input link */
        LinkProps pin = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        in_li->l.hw_frames_ctx = make_fake_hwframes(AV_PIX_FMT_YUV420P);
        out_li->l.hw_frames_ctx = make_fake_hwframes(AV_PIX_FMT_YUV420P);
        print_hwp("hwp_selfhw", in_li, out_li, 64, 48);
        free_li(in_li);
        free_li(out_li);
    }
    {
        /* transfer path: invalid frame format -> EINVAL -> NULL */
        LinkProps pin = { AV_PIX_FMT_NONE, 64, 48, 0, 1, 0, 0, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        out_li->l.hw_frames_ctx = make_fake_hwframes(AV_PIX_FMT_YUV420P);
        print_hwp("hwp_transfer_badfmt", in_li, out_li, 64, 48);
        free_li(in_li);
        free_li(out_li);
    }
    {
        /* transfer path: zero width -> EINVAL -> NULL */
        LinkProps pin = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        out_li->l.hw_frames_ctx = make_fake_hwframes(AV_PIX_FMT_YUV420P);
        print_hwp("hwp_transfer_w0", in_li, out_li, 0, 48);
        free_li(in_li);
        free_li(out_li);
    }
    {
        /* transfer path: zero height -> EINVAL -> NULL */
        LinkProps pin = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        out_li->l.hw_frames_ctx = make_fake_hwframes(AV_PIX_FMT_YUV420P);
        print_hwp("hwp_transfer_h0", in_li, out_li, 64, 0);
        free_li(in_li);
        free_li(out_li);
    }
    {
        /* transfer path: oversized frame -> EINVAL -> NULL */
        LinkProps pin = { AV_PIX_FMT_YUV420P, 100000, 100000, 0, 1, 0, 0, 0, 0 };
        LinkProps pout = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *in_li = make_li(&pin, &video_default_pad);
        FilterLinkInternal *out_li = make_li(&pout, &video_default_pad);
        out_li->l.hw_frames_ctx = make_fake_hwframes(AV_PIX_FMT_YUV420P);
        print_hwp("hwp_transfer_huge", in_li, out_li, 100000, 100000);
        free_li(in_li);
        free_li(out_li);
    }

    /* ---- GET: dstpad->get_buffer.video dispatch ---- */
    {
        LinkProps p = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &video_default_pad);
        AVFrame *f = ff_get_video_buffer(&li->l.pub, 64, 48);
        printf("GET get_nocb %d", f ? 0 : 1);
        if (f) {
            printf(" ");
            dump_frame_fields(f, (int)av_cpu_max_align());
        }
        printf("\n");
        av_frame_free(&f);
        free_li(li);
    }
    {
        LinkProps p = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &sentinel_pad);
        AVFrame *f = ff_get_video_buffer(&li->l.pub, 64, 48);
        printf("GET get_sentinel %d", f ? 0 : 1);
        if (f) {
            printf(" ");
            dump_frame_fields(f, (int)av_cpu_max_align());
        }
        printf("\n");
        av_frame_free(&f);
        free_li(li);
    }
    {
        LinkProps p = { AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0 };
        FilterLinkInternal *li = make_li(&p, &nullcb_pad);
        AVFrame *f = ff_get_video_buffer(&li->l.pub, 64, 48);
        printf("GET get_nullcb %d", f ? 0 : 1);
        if (f) {
            printf(" ");
            dump_frame_fields(f, (int)av_cpu_max_align());
        }
        printf("\n");
        av_frame_free(&f);
        free_li(li);
    }

    return 0;
}
