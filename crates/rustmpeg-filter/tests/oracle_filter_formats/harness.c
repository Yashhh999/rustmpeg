/*
 * C oracle harness for libavfilter/formats.c (FFmpeg release/9.1).
 *
 * The verbatim upstream libavfilter/formats.c (downloaded from
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/formats.c,
 * commit 08fe207, kept next to this file as formats.c) is #included so the
 * harness can drive the file-static merge_pix_fmts / merge_samplerates /
 * merge_channel_layouts / merge_generic / print_* functions and the
 * mergers_video / mergers_audio / negotiate_video / negotiate_audio tables
 * directly.  Everything else is driven through the public formats.h API.
 *
 * Build (from this directory; the binary is kept out of the source tree;
 * paths match the swarm image, FFmpeg 9.1 configured
 * --disable-asm --enable-static --disable-debug):
 *
 *   mkdir -p /tmp/opencode/formats_harness
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9/libavfilter \
 *       -o /tmp/opencode/formats_harness/harness harness.c \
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
 * Run and regenerate the fixture:
 *   /tmp/opencode/formats_harness/harness > ../fixtures/oracle_filter_formats.txt
 *
 * Determinism rules:
 *   - no pointer values are ever printed (ASLR);
 *   - av_log output is captured through av_log_set_callback() and printed
 *     as "LOG <level> <message>" lines (the message's trailing newline is
 *     stripped);
 *   - every list dump prints only integer contents, counts and refcounts.
 *
 * The stdout blob is the ORACLE string embedded in
 * ../oracle_filter_formats.rs; replaying it against the Rust port
 * (crates/rustmpeg-filter/src/formats.rs) and comparing byte-for-byte is a
 * bit-exact differential test.
 */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "formats.c"

/* av_warn_unused_result helpers: use the return value (ENOMEM is impossible
   in practice; abort mirrors av_assert0 on allocation failure). */
#define CHECK(x) do { if ((x) < 0) abort(); } while (0)

/* ------------------------------------------------------------ transcript */

static void log_cb(void *avcl, int level, const char *fmt, va_list vl)
{
    char buf[2048];
    size_t n;
    (void)avcl;
    vsnprintf(buf, sizeof(buf), fmt, vl);
    n = strlen(buf);
    if (n && buf[n - 1] == '\n')
        buf[n - 1] = 0;
    printf("LOG %d %s\n", level, buf);
}

/* --------------------------------------------------------------- helpers */

static void dump_fmts(const char *tag, const AVFilterFormats *f)
{
    unsigned i;
    if (!f) {
        printf("%s (null)\n", tag);
        return;
    }
    printf("%s nb=%u refcount=%u:", tag, f->nb_formats, f->refcount);
    for (i = 0; i < f->nb_formats; i++)
        printf(" %d", f->formats[i]);
    printf("\n");
}

static void dump_cl(const char *tag, const AVFilterChannelLayouts *f)
{
    int i;
    if (!f) {
        printf("%s (null)\n", tag);
        return;
    }
    printf("%s nb=%d all=%d counts=%d refcount=%u:", tag, f->nb_channel_layouts,
           f->all_layouts, f->all_counts, f->refcount);
    for (i = 0; i < f->nb_channel_layouts; i++) {
        char buf[512];
        memset(buf, 0, sizeof(buf));
        av_channel_layout_describe(&f->channel_layouts[i], buf, sizeof(buf));
        printf(" [%s]", buf);
    }
    printf("\n");
}

static void dump_cfg(const char *tag, const AVFilterFormatsConfig *cfg)
{
    printf("%s formats=", tag);
    if (cfg->formats) dump_fmts("f", cfg->formats); else printf("f (null)\n");
    printf("%s samplerates=", tag);
    if (cfg->samplerates) dump_fmts("s", cfg->samplerates); else printf("s (null)\n");
    printf("%s channel_layouts=", tag);
    if (cfg->channel_layouts) dump_cl("c", cfg->channel_layouts); else printf("c (null)\n");
    printf("%s color_spaces=", tag);
    if (cfg->color_spaces) dump_fmts("cs", cfg->color_spaces); else printf("cs (null)\n");
    printf("%s color_ranges=", tag);
    if (cfg->color_ranges) dump_fmts("cr", cfg->color_ranges); else printf("cr (null)\n");
    printf("%s alpha_modes=", tag);
    if (cfg->alpha_modes) dump_fmts("am", cfg->alpha_modes); else printf("am (null)\n");
    printf("%s chroma_locations=", tag);
    if (cfg->chroma_locations) dump_fmts("cl", cfg->chroma_locations); else printf("cl (null)\n");
}

/* Describe a layout list into a freshly allocated string (caller frees). */
static char *cl_describe(const AVFilterChannelLayouts *f, int i)
{
    AVBPrint bp;
    char *ret = NULL;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    av_channel_layout_describe_bprint(&f->channel_layouts[i], &bp);
    av_bprint_finalize(&bp, &ret);
    return ret;
}

static void print_list_via(void (*fn)(AVBPrint *, const void *), const char *tag,
                           const void *list)
{
    AVBPrint bp;
    char *ret = NULL;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    fn(&bp, list);
    av_bprint_finalize(&bp, &ret);
    printf("%s [%s]\n", tag, ret ? ret : "");
    av_free(ret);
}

static AVChannelLayout make_native(uint64_t mask)
{
    AVChannelLayout l = {0};
    if (av_channel_layout_from_mask(&l, mask) < 0)
        l = (AVChannelLayout){0};
    return l;
}

static AVChannelLayout make_custom(int nb, const int *ids)
{
    AVChannelLayout l = {0};
    int i;
    l.order = AV_CHANNEL_ORDER_CUSTOM;
    l.nb_channels = nb;
    l.u.map = av_calloc(nb, sizeof(*l.u.map));
    for (i = 0; i < nb; i++)
        l.u.map[i].id = ids[i];
    return l;
}

static void uninit_custom(AVChannelLayout *l)
{
    av_channel_layout_uninit(l);
}

/* ------------------------------------------------------------ section 1 */
/* name functions */

static void section_names(void)
{
    static const int pix[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24, AV_PIX_FMT_VAAPI,
                               AV_PIX_FMT_NONE, AV_PIX_FMT_NB, -5 };
    static const int smp[] = { AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_NB, -1 };
    int i;
    printf("== names ==\n");
    for (i = 0; i < 6; i++)
        printf("pix_name %d %s\n", pix[i],
               av_get_pix_fmt_name(pix[i]) ? av_get_pix_fmt_name(pix[i]) : "(null)");
    for (i = 0; i < 4; i++)
        printf("smp_name %d %s\n", smp[i],
               av_get_sample_fmt_name(smp[i]) ? av_get_sample_fmt_name(smp[i]) : "(null)");
    for (i = -1; i <= AVCOL_SPC_NB; i++)
        printf("csp_name %d %s\n", i,
               av_color_space_name(i) ? av_color_space_name(i) : "(null)");
    for (i = -1; i <= AVCOL_RANGE_NB; i++)
        printf("range_name %d %s\n", i,
               av_color_range_name(i) ? av_color_range_name(i) : "(null)");
    for (i = -1; i <= AVCHROMA_LOC_NB; i++)
        printf("chroma_name %d %s\n", i,
               av_chroma_location_name(i) ? av_chroma_location_name(i) : "(null)");
    for (i = -1; i <= AVALPHA_MODE_NB; i++)
        printf("alpha_name %d %s\n", i,
               av_alpha_mode_name(i) ? av_alpha_mode_name(i) : "(null)");
}

/* ------------------------------------------------------------ section 2 */
/* list construction */

static void section_make(void)
{
    static const int empty[] = { -1 };
    static const int one[] = { AV_PIX_FMT_YUV420P, -1 };
    static const int many[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, AV_PIX_FMT_RGB24, -1 };
    static const int smp[] = { AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_FLTP, -1 };
    static const int pix[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_NV12, AV_PIX_FMT_NONE };
    static const int rates[] = { 44100, 48000, 96000, -1 };
    AVChannelLayout cls[4];
    AVFilterFormats *f;
    AVFilterChannelLayouts *cl;
    int i;

    printf("== make ==\n");
    dump_fmts("empty", ff_make_format_list(empty));
    dump_fmts("one", ff_make_format_list(one));
    dump_fmts("many", ff_make_format_list(many));
    dump_fmts("smp", ff_make_sample_format_list(smp));
    dump_fmts("pix", ff_make_pixel_format_list(pix));
    dump_fmts("singleton", ff_make_formats_list_singleton(AV_PIX_FMT_YUV444P));

    cls[0] = make_native(AV_CH_LAYOUT_STEREO);
    cls[1] = make_native(AV_CH_LAYOUT_MONO);
    cls[2] = make_custom(2, (const int[]){ AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT });
    cls[3] = (AVChannelLayout){0}; /* terminator */
    cl = ff_make_channel_layout_list(cls);
    dump_cl("cl", cl);
    for (i = 0; i < 3; i++)
        av_channel_layout_uninit(&cls[i]);
    ff_channel_layouts_unref(&cl);

    /* ff_add_format / ff_add_channel_layout */
    f = NULL;
    CHECK(ff_add_format(&f, AV_PIX_FMT_YUV420P));
    CHECK(ff_add_format(&f, AV_PIX_FMT_YUV444P));
    CHECK(ff_add_format(&f, 0x1122334455667788LL)); /* truncated to int */
    dump_fmts("add", f);
    ff_formats_unref(&f);

    cl = NULL;
    cls[0] = make_native(AV_CH_LAYOUT_STEREO);
    CHECK(ff_add_channel_layout(&cl, &cls[0]));
    cls[1] = make_native(AV_CH_LAYOUT_5POINT1);
    CHECK(ff_add_channel_layout(&cl, &cls[1]));
    dump_cl("cladd", cl);
    av_channel_layout_uninit(&cls[0]);
    av_channel_layout_uninit(&cls[1]);
    ff_channel_layouts_unref(&cl);

    dump_fmts("all_video", ff_all_formats(AVMEDIA_TYPE_VIDEO));
    dump_fmts("all_audio", ff_all_formats(AVMEDIA_TYPE_AUDIO));
    dump_fmts("all_unknown", ff_all_formats(AVMEDIA_TYPE_UNKNOWN));
    dump_fmts("all_data", ff_all_formats(AVMEDIA_TYPE_DATA));

    dump_fmts("pixdesc_00", ff_formats_pixdesc_filter(0, 0));
    dump_fmts("pixdesc_planar", ff_formats_pixdesc_filter(AV_PIX_FMT_FLAG_PLANAR, 0));
    dump_fmts("pixdesc_rejplanar", ff_formats_pixdesc_filter(0, AV_PIX_FMT_FLAG_PLANAR));
    dump_fmts("pixdesc_alpha", ff_formats_pixdesc_filter(AV_PIX_FMT_FLAG_ALPHA, 0));
    dump_fmts("pixdesc_hwaccel", ff_formats_pixdesc_filter(AV_PIX_FMT_FLAG_HWACCEL, 0));
    dump_fmts("pixdesc_rgb", ff_formats_pixdesc_filter(AV_PIX_FMT_FLAG_RGB, 0));

    dump_fmts("planar", ff_planar_sample_fmts());
    dump_fmts("all_rates", ff_all_samplerates());
    dump_cl("all_cl", ff_all_channel_layouts());
    dump_cl("all_counts", ff_all_channel_counts());
    dump_fmts("all_csp", ff_all_color_spaces());
    dump_fmts("all_range", ff_all_color_ranges());
    dump_fmts("all_alpha", ff_all_alpha_modes());
    dump_fmts("all_chroma", ff_all_chroma_locations());

    /* ff_pixfmt_is_in */
    printf("is_in %d %d %d\n", ff_pixfmt_is_in(AV_PIX_FMT_YUV420P, many),
           ff_pixfmt_is_in(AV_PIX_FMT_GRAY8, many), ff_pixfmt_is_in(AV_PIX_FMT_NONE, many));
}

/* ------------------------------------------------------------ section 3 */
/* reference counting */

static void section_refs(void)
{
    static const int many[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1 };
    AVFilterFormats *f = ff_make_format_list(many);
    AVFilterFormats *r1 = NULL, *r2 = NULL, *r3 = NULL;
    AVFilterChannelLayouts *cl;
    AVFilterChannelLayouts *c1 = NULL, *c2 = NULL;
    AVChannelLayout stereo = make_native(AV_CH_LAYOUT_STEREO);

    printf("== refs ==\n");
    printf("ref1=%d\n", ff_formats_ref(f, &r1));
    dump_fmts("after_ref1", f);
    printf("r1==f %d\n", r1 == f);
    printf("ref2=%d\n", ff_formats_ref(f, &r2));
    printf("ref3=%d\n", ff_formats_ref(f, &r3));
    dump_fmts("after_ref3", f);

    ff_formats_unref(&r2);
    dump_fmts("after_unref_r2", f);
    printf("r2 null %d\n", r2 == NULL);
    ff_formats_unref(&r1);
    dump_fmts("after_unref_r1", f);
    ff_formats_unref(&r3);
    printf("r3 null %d\n", r3 == NULL);

    /* unref a NULL slot is a no-op */
    ff_formats_unref(&r1);
    printf("r1 null %d\n", r1 == NULL);

    /* changeref (fresh list: f was freed above) */
    f = ff_make_format_list(many);
    CHECK(ff_formats_ref(f, &r1));
    CHECK(ff_formats_ref(f, &r2));
    ff_formats_changeref(&r1, &r3);
    printf("changeref r1 null %d r3==f %d\n", r1 == NULL, r3 == f);
    dump_fmts("after_changeref", f);
    ff_formats_unref(&r2);
    ff_formats_unref(&r3);

    /* channel layouts refs */
    cl = ff_make_channel_layout_list((AVChannelLayout[]){ stereo, {0} });
    printf("clref1=%d\n", ff_channel_layouts_ref(cl, &c1));
    printf("clref2=%d\n", ff_channel_layouts_ref(cl, &c2));
    dump_cl("cl_after_refs", cl);
    {
        AVFilterChannelLayouts *c3 = NULL;
        ff_channel_layouts_changeref(&c1, &c3);
        printf("cl changeref c1 null %d c3==cl %d\n", c1 == NULL, c3 == cl);
        dump_cl("cl_after_changeref", cl);
        ff_channel_layouts_unref(&c3);
    }
    /* note: changeref on a NULL slot is UB in C (derefs *oldref), not tested */
    ff_channel_layouts_unref(&c2);
    ff_channel_layouts_unref(&c1);
    av_channel_layout_uninit(&stereo);
}

/* ------------------------------------------------------------ section 4 */
/* merging: pixel formats / sample formats / generic */

static void merge_case(const char *tag, const int *a_fmts, const int *b_fmts,
                       int media_type, int check)
{
    AVFilterFormats *a = ff_make_format_list(a_fmts);
    AVFilterFormats *b = ff_make_format_list(b_fmts);
    AVFilterFormats *ra = NULL, *rb = NULL;
    int ret;

    CHECK(ff_formats_ref(a, &ra));
    CHECK(ff_formats_ref(b, &rb));
    if (media_type == AVMEDIA_TYPE_VIDEO)
        ret = check ? can_merge_pix_fmts(a, b) : merge_pix_fmts(a, b);
    else if (media_type == AVMEDIA_TYPE_AUDIO)
        ret = check ? can_merge_sample_fmts(a, b) : merge_sample_fmts(a, b);
    else
        ret = check ? can_merge_generic(a, b) : merge_generic(a, b);
    printf("%s ret=%d\n", tag, ret);
    if (!check && ret == 1) {
        /* dump the survivor (ra == rb after a successful merge) */
        dump_fmts("  survivor", ra);
        printf("  ra==a %d ra==b %d\n", ra == a, ra == b);
    }
    /* cleanup: unref through whatever the slots point at now */
    if (ra) ff_formats_unref(&ra);
    if (rb) ff_formats_unref(&rb);
}

static void section_merge_formats(void)
{
    static const int yuv[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1 };
    static const int rgb[] = { AV_PIX_FMT_RGB24, AV_PIX_FMT_BGR24, -1 };
    static const int yuv_rgb[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, AV_PIX_FMT_RGB24, -1 };
    static const int gray[] = { AV_PIX_FMT_GRAY8, -1 };
    static const int yuva[] = { AV_PIX_FMT_YUVA420P, -1 };
    static const int yuv_gray[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_GRAY8, -1 };
    static const int rgb_gray[] = { AV_PIX_FMT_RGB24, AV_PIX_FMT_GRAY8, -1 };
    static const int same[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1 };
    static const int empty[] = { -1 };
    static const int smp_a[] = { AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, -1 };
    static const int smp_b[] = { AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_FLTP, -1 };
    static const int csp_a[] = { AVCOL_SPC_BT709, AVCOL_SPC_UNSPECIFIED, -1 };
    static const int csp_b[] = { AVCOL_SPC_BT709, AVCOL_SPC_FCC, -1 };

    printf("== merge formats ==\n");
    merge_case("pix_intersect", yuv, yuv_rgb, AVMEDIA_TYPE_VIDEO, 0);
    merge_case("pix_disjoint", yuv, rgb, AVMEDIA_TYPE_VIDEO, 0);
    merge_case("pix_same", yuv, same, AVMEDIA_TYPE_VIDEO, 0);
    merge_case("pix_subset", yuv, yuv_rgb, AVMEDIA_TYPE_VIDEO, 1);
    merge_case("pix_empty_a", empty, yuv, AVMEDIA_TYPE_VIDEO, 0);
    merge_case("pix_empty_b", yuv, empty, AVMEDIA_TYPE_VIDEO, 0);
    merge_case("pix_empty_both", empty, empty, AVMEDIA_TYPE_VIDEO, 0);
    /* alpha loss: YUVA+YUV vs YUV+GRAY -> common YUV has no alpha */
    merge_case("pix_alpha_loss", yuva, yuv_gray, AVMEDIA_TYPE_VIDEO, 0);
    merge_case("pix_alpha_keep", yuva, yuva, AVMEDIA_TYPE_VIDEO, 0);
    /* chroma loss: YUV+GRAY vs RGB+GRAY -> common GRAY has 1 component */
    merge_case("pix_chroma_loss", yuv_gray, rgb_gray, AVMEDIA_TYPE_VIDEO, 0);
    merge_case("pix_chroma_keep", yuv, rgb, AVMEDIA_TYPE_VIDEO, 1);
    merge_case("smp_intersect", smp_a, smp_b, AVMEDIA_TYPE_AUDIO, 0);
    merge_case("smp_disjoint", smp_a, rgb /* different values, still ints */, AVMEDIA_TYPE_AUDIO, 0);
    merge_case("smp_empty_a", empty, smp_a, AVMEDIA_TYPE_AUDIO, 0);
    merge_case("smp_empty_b", smp_a, empty, AVMEDIA_TYPE_AUDIO, 0);
    merge_case("smp_empty_both", empty, empty, AVMEDIA_TYPE_AUDIO, 0);
    merge_case("gen_intersect", csp_a, csp_b, AVMEDIA_TYPE_UNKNOWN, 0);
    merge_case("gen_disjoint", yuv, rgb, AVMEDIA_TYPE_UNKNOWN, 0);
    merge_case("gen_empty_a", empty, csp_a, AVMEDIA_TYPE_UNKNOWN, 0);
    merge_case("gen_empty_b", csp_a, empty, AVMEDIA_TYPE_UNKNOWN, 0);
}

/* ------------------------------------------------------------ section 5 */
/* merging: sample rates */

static void section_merge_rates(void)
{
    static const int r1[] = { 44100, 48000, -1 };
    static const int r2[] = { 48000, 96000, -1 };
    static const int r3[] = { 44100, 48000, -1 };
    static const int empty[] = { -1 };
    AVFilterFormats *a, *b, *ra = NULL, *rb = NULL;
    int ret;

    printf("== merge rates ==\n");
    a = ff_make_format_list(r1); b = ff_make_format_list(r2);
    CHECK(ff_formats_ref(a, &ra)); CHECK(ff_formats_ref(b, &rb));
    ret = can_merge_samplerates(a, b); printf("rates_can ret=%d\n", ret);
    ret = merge_samplerates(a, b); printf("rates_merge ret=%d\n", ret);
    dump_fmts("  survivor", ra);
    printf("  ra==a %d ra==b %d\n", ra == a, ra == b);
    ff_formats_unref(&ra); ff_formats_unref(&rb);

    a = ff_make_format_list(r1); b = ff_make_format_list(r3);
    CHECK(ff_formats_ref(a, &ra)); CHECK(ff_formats_ref(b, &rb));
    ret = merge_samplerates(a, b); printf("rates_same ret=%d\n", ret);
    dump_fmts("  survivor", ra);
    ff_formats_unref(&ra); ff_formats_unref(&rb);

    a = ff_make_format_list(empty); b = ff_make_format_list(r1);
    CHECK(ff_formats_ref(a, &ra)); CHECK(ff_formats_ref(b, &rb));
    ret = can_merge_samplerates(a, b); printf("rates_empty_can ret=%d\n", ret);
    ret = merge_samplerates(a, b); printf("rates_empty_merge ret=%d\n", ret);
    dump_fmts("  survivor", ra);
    printf("  ra==a %d ra==b %d\n", ra == a, ra == b);
    ff_formats_unref(&ra); ff_formats_unref(&rb);

    a = ff_make_format_list(r1); b = ff_make_format_list(empty);
    CHECK(ff_formats_ref(a, &ra)); CHECK(ff_formats_ref(b, &rb));
    ret = merge_samplerates(a, b); printf("rates_empty_b ret=%d\n", ret);
    dump_fmts("  survivor", ra);
    printf("  ra==a %d ra==b %d\n", ra == a, ra == b);
    ff_formats_unref(&ra); ff_formats_unref(&rb);

    a = ff_make_format_list(empty); b = ff_make_format_list(empty);
    CHECK(ff_formats_ref(a, &ra)); CHECK(ff_formats_ref(b, &rb));
    ret = merge_samplerates(a, b); printf("rates_empty_both ret=%d\n", ret);
    dump_fmts("  survivor", ra);
    printf("  ra==a %d ra==b %d\n", ra == a, ra == b);
    ff_formats_unref(&ra); ff_formats_unref(&rb);
}

/* ------------------------------------------------------------ section 6 */
/* merging: channel layouts */

static void cl_merge_case(const char *tag, AVFilterChannelLayouts *a,
                          AVFilterChannelLayouts *b, int check)
{
    AVFilterChannelLayouts *ra = NULL, *rb = NULL;
    int ret;
    CHECK(ff_channel_layouts_ref(a, &ra));
    CHECK(ff_channel_layouts_ref(b, &rb));
    ret = check ? can_merge_channel_layouts(a, b) : merge_channel_layouts(a, b);
    printf("%s ret=%d\n", tag, ret);
    if (!check && ret == 1) {
        /* dump the survivor (ra == rb after a successful merge) */
        dump_cl("  survivor", ra);
        printf("  ra==a %d ra==b %d\n", ra == a, ra == b);
    }
    if (ra) ff_channel_layouts_unref(&ra);
    if (rb) ff_channel_layouts_unref(&rb);
}

static void section_merge_cl(void)
{
    AVChannelLayout stereo = make_native(AV_CH_LAYOUT_STEREO);
    AVChannelLayout mono = make_native(AV_CH_LAYOUT_MONO);
    AVChannelLayout surround = make_native(AV_CH_LAYOUT_SURROUND);
    AVChannelLayout cl51 = make_native(AV_CH_LAYOUT_5POINT1);
    AVChannelLayout custom2 = make_custom(2, (const int[]){ AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT });
    AVChannelLayout custom3 = make_custom(3, (const int[]){ AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT, AV_CHAN_FRONT_CENTER });
    AVChannelLayout layouts_a[4], layouts_b[4], layouts_c[4];
    AVFilterChannelLayouts *a, *b;

    printf("== merge channel layouts ==\n");

    /* known-known intersection */
    layouts_a[0] = stereo; layouts_a[1] = mono; layouts_a[2] = (AVChannelLayout){0};
    layouts_b[0] = stereo; layouts_b[1] = surround; layouts_b[2] = (AVChannelLayout){0};
    a = ff_make_channel_layout_list(layouts_a);
    b = ff_make_channel_layout_list(layouts_b);
    cl_merge_case("cl_known_known", a, b, 0);

    /* known-known disjoint */
    layouts_a[0] = mono; layouts_a[1] = (AVChannelLayout){0};
    layouts_b[0] = surround; layouts_b[1] = (AVChannelLayout){0};
    a = ff_make_channel_layout_list(layouts_a);
    b = ff_make_channel_layout_list(layouts_b);
    cl_merge_case("cl_known_disjoint", a, b, 0);

    /* known vs generic count */
    layouts_a[0] = stereo; layouts_a[1] = (AVChannelLayout){0};
    layouts_b[0] = (AVChannelLayout){ .order = AV_CHANNEL_ORDER_UNSPEC, .nb_channels = 2 };
    layouts_b[1] = (AVChannelLayout){0};
    a = ff_make_channel_layout_list(layouts_a);
    b = ff_make_channel_layout_list(layouts_b);
    cl_merge_case("cl_known_generic", a, b, 0);

    /* generic count vs known */
    layouts_a[0] = (AVChannelLayout){ .order = AV_CHANNEL_ORDER_UNSPEC, .nb_channels = 2 };
    layouts_a[1] = (AVChannelLayout){0};
    layouts_b[0] = stereo; layouts_b[1] = (AVChannelLayout){0};
    a = ff_make_channel_layout_list(layouts_a);
    b = ff_make_channel_layout_list(layouts_b);
    cl_merge_case("cl_generic_known", a, b, 0);

    /* generic vs generic */
    layouts_a[0] = (AVChannelLayout){ .order = AV_CHANNEL_ORDER_UNSPEC, .nb_channels = 2 };
    layouts_a[1] = (AVChannelLayout){0};
    layouts_b[0] = (AVChannelLayout){ .order = AV_CHANNEL_ORDER_UNSPEC, .nb_channels = 2 };
    layouts_b[1] = (AVChannelLayout){0};
    a = ff_make_channel_layout_list(layouts_a);
    b = ff_make_channel_layout_list(layouts_b);
    cl_merge_case("cl_generic_generic", a, b, 0);

    /* all_layouts vs concrete */
    layouts_a[0] = stereo; layouts_a[1] = mono; layouts_a[2] = (AVChannelLayout){0};
    a = ff_all_channel_layouts();
    b = ff_make_channel_layout_list(layouts_a);
    cl_merge_case("cl_all_vs_concrete", a, b, 0);

    /* all_counts vs concrete */
    a = ff_all_channel_counts();
    b = ff_make_channel_layout_list(layouts_a);
    cl_merge_case("cl_counts_vs_concrete", a, b, 0);

    /* all_layouts vs concrete with unknown layouts (compaction) */
    layouts_a[0] = stereo; layouts_a[1] = (AVChannelLayout){0};
    layouts_b[0] = (AVChannelLayout){ .order = AV_CHANNEL_ORDER_UNSPEC, .nb_channels = 2 };
    layouts_b[1] = stereo;
    layouts_b[2] = (AVChannelLayout){0};
    a = ff_all_channel_layouts();
    b = ff_make_channel_layout_list(layouts_b);
    cl_merge_case("cl_all_vs_mixed", a, b, 0);

    /* all_layouts vs all-known (check-mode quirk: falls through to MERGE_REF) */
    layouts_a[0] = stereo; layouts_a[1] = mono; layouts_a[2] = (AVChannelLayout){0};
    a = ff_all_channel_layouts();
    b = ff_make_channel_layout_list(layouts_a);
    cl_merge_case("cl_all_vs_allknown_can", a, b, 1);

    /* all_layouts vs all-known (merge) */
    layouts_a[0] = stereo; layouts_a[1] = mono; layouts_a[2] = (AVChannelLayout){0};
    a = ff_all_channel_layouts();
    b = ff_make_channel_layout_list(layouts_a);
    cl_merge_case("cl_all_vs_allknown", a, b, 0);

    /* custom layouts */
    layouts_a[0] = custom2; layouts_a[1] = (AVChannelLayout){0};
    layouts_b[0] = custom2; layouts_b[1] = (AVChannelLayout){0};
    a = ff_make_channel_layout_list(layouts_a);
    b = ff_make_channel_layout_list(layouts_b);
    cl_merge_case("cl_custom_same", a, b, 0);

    layouts_a[0] = custom2; layouts_a[1] = (AVChannelLayout){0};
    layouts_b[0] = custom3; layouts_b[1] = (AVChannelLayout){0};
    a = ff_make_channel_layout_list(layouts_a);
    b = ff_make_channel_layout_list(layouts_b);
    cl_merge_case("cl_custom_diff", a, b, 0);

    /* 5.1 vs generic 6 */
    layouts_a[0] = cl51; layouts_a[1] = (AVChannelLayout){0};
    layouts_b[0] = (AVChannelLayout){ .order = AV_CHANNEL_ORDER_UNSPEC, .nb_channels = 6 };
    layouts_b[1] = (AVChannelLayout){0};
    a = ff_make_channel_layout_list(layouts_a);
    b = ff_make_channel_layout_list(layouts_b);
    cl_merge_case("cl_51_generic6", a, b, 0);

    /* self merge */
    layouts_a[0] = stereo; layouts_a[1] = (AVChannelLayout){0};
    a = ff_make_channel_layout_list(layouts_a);
    b = a;
    printf("cl_self ret=%d\n", merge_channel_layouts(a, b));
    dump_cl("  a", a);
    ff_channel_layouts_unref(&a);

    /* cleanup custom layouts */
    av_channel_layout_uninit(&stereo);
    av_channel_layout_uninit(&mono);
    av_channel_layout_uninit(&surround);
    av_channel_layout_uninit(&cl51);
    av_channel_layout_uninit(&custom2);
    av_channel_layout_uninit(&custom3);
}

/* ------------------------------------------------------------ section 7 */
/* printing */

static void section_print(void)
{
    static const int pix[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24, AV_PIX_FMT_NONE };
    static const int smp[] = { AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_NONE };
    static const int csp[] = { AVCOL_SPC_BT709, AVCOL_SPC_UNSPECIFIED, -1 };
    static const int rng[] = { AVCOL_RANGE_MPEG, AVCOL_RANGE_JPEG, -1 };
    static const int am[] = { AVALPHA_MODE_PREMULTIPLIED, AVALPHA_MODE_STRAIGHT, -1 };
    static const int cl[] = { AVCHROMA_LOC_LEFT, AVCHROMA_LOC_CENTER, -1 };
    static const int rates[] = { 44100, 48000, 96000, -1 };
    AVFilterFormats *f;
    AVFilterChannelLayouts *cll;
    AVChannelLayout layouts[3];

    printf("== print ==\n");
    f = ff_make_pixel_format_list(pix);
    print_list_via(print_get_pix_fmt_name, "print_pix", f);
    ff_formats_unref(&f);
    f = ff_make_sample_format_list(smp);
    print_list_via(print_get_sample_fmt_name, "print_smp", f);
    ff_formats_unref(&f);
    f = ff_make_format_list(csp);
    print_list_via(print_color_space_name, "print_csp", f);
    ff_formats_unref(&f);
    f = ff_make_format_list(rng);
    print_list_via(print_color_range_name, "print_rng", f);
    ff_formats_unref(&f);
    f = ff_make_format_list(am);
    print_list_via(print_alpha_mode_name, "print_am", f);
    ff_formats_unref(&f);
    f = ff_make_format_list(cl);
    print_list_via(print_chroma_location_name, "print_cl", f);
    ff_formats_unref(&f);
    f = ff_make_format_list(rates);
    print_list_via(print_sample_rate, "print_rates", f);
    ff_formats_unref(&f);

    layouts[0] = make_native(AV_CH_LAYOUT_STEREO);
    layouts[1] = make_native(AV_CH_LAYOUT_5POINT1);
    layouts[2] = (AVChannelLayout){0};
    cll = ff_make_channel_layout_list(layouts);
    print_list_via(print_channel_layout_desc, "print_cl_desc", cll);
    ff_channel_layouts_unref(&cll);
    av_channel_layout_uninit(&layouts[0]);
    av_channel_layout_uninit(&layouts[1]);
}

/* ------------------------------------------------------------ section 8 */
/* negotiation tables */

static void section_negotiation(void)
{
    AVFilterLink link = {0};
    const AVFilterNegotiation *neg;
    unsigned i;

    printf("== negotiation ==\n");
    link.type = AVMEDIA_TYPE_VIDEO;
    neg = ff_filter_get_negotiation(&link);
    printf("video neg nb=%u\n", neg->nb_mergers);
    for (i = 0; i < neg->nb_mergers; i++) {
        printf("video merger %u name=%s offset=%u conv=%s conv_off=%u\n", i,
               neg->mergers[i].name, neg->mergers[i].offset,
               neg->mergers[i].conversion_filter ? neg->mergers[i].conversion_filter : "(null)",
               neg->mergers[i].conversion_opts_offset);
    }
    link.type = AVMEDIA_TYPE_AUDIO;
    neg = ff_filter_get_negotiation(&link);
    printf("audio neg nb=%u\n", neg->nb_mergers);
    for (i = 0; i < neg->nb_mergers; i++) {
        printf("audio merger %u name=%s offset=%u conv=%s conv_off=%u\n", i,
               neg->mergers[i].name, neg->mergers[i].offset,
               neg->mergers[i].conversion_filter ? neg->mergers[i].conversion_filter : "(null)",
               neg->mergers[i].conversion_opts_offset);
    }
    link.type = AVMEDIA_TYPE_DATA;
    printf("data neg null=%d\n", ff_filter_get_negotiation(&link) == NULL);

    /* drive the video table's function pointers */
    link.type = AVMEDIA_TYPE_VIDEO;
    neg = ff_filter_get_negotiation(&link);
    {
        static const int a[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1 };
        static const int b[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24, -1 };
        AVFilterFormats *fa = ff_make_format_list(a);
        AVFilterFormats *fb = ff_make_format_list(b);
        AVFilterFormats *ra = NULL, *rb = NULL;
        CHECK(ff_formats_ref(fa, &ra));
        CHECK(ff_formats_ref(fb, &rb));
        /* can_merge through the table (Pixel formats entry) */
        printf("tbl_can_merge_pix ret=%d\n",
               neg->mergers[0].can_merge(fa, fb));
        /* merge through the table */
        printf("tbl_merge_pix ret=%d\n", neg->mergers[0].merge(fa, fb));
        dump_fmts("  survivor", ra);
        printf("  ra==fa %d ra==fb %d\n", ra == fa, ra == fb);
        /* print_list through the table (survivor still alive) */
        print_list_via(neg->mergers[0].print_list, "tbl_print_pix", ra);
        ff_formats_unref(&ra);
        ff_formats_unref(&rb);
        /* generic entry (Color spaces) */
        {
            static const int c[] = { AVCOL_SPC_BT709, -1 };
            static const int d[] = { AVCOL_SPC_BT709, AVCOL_SPC_FCC, -1 };
            AVFilterFormats *fc = ff_make_format_list(c);
            AVFilterFormats *fd = ff_make_format_list(d);
            AVFilterFormats *rc = NULL, *rd = NULL;
            CHECK(ff_formats_ref(fc, &rc));
            CHECK(ff_formats_ref(fd, &rd));
            printf("tbl_can_merge_csp ret=%d\n", neg->mergers[1].can_merge(fc, fd));
            printf("tbl_merge_csp ret=%d\n", neg->mergers[1].merge(fc, fd));
            dump_fmts("  survivor", rc);
            ff_formats_unref(&rc);
            ff_formats_unref(&rd);
        }
    }
    /* drive the audio table's function pointers */
    link.type = AVMEDIA_TYPE_AUDIO;
    neg = ff_filter_get_negotiation(&link);
    {
        static const int r1[] = { 44100, 48000, -1 };
        static const int r2[] = { 48000, 96000, -1 };
        AVFilterFormats *fa = ff_make_format_list(r1);
        AVFilterFormats *fb = ff_make_format_list(r2);
        AVFilterFormats *ra = NULL, *rb = NULL;
        CHECK(ff_formats_ref(fa, &ra));
        CHECK(ff_formats_ref(fb, &rb));
        printf("tbl_can_merge_rates ret=%d\n", neg->mergers[1].can_merge(fa, fb));
        printf("tbl_merge_rates ret=%d\n", neg->mergers[1].merge(fa, fb));
        dump_fmts("  survivor", ra);
        ff_formats_unref(&ra);
        ff_formats_unref(&rb);
        {
            AVChannelLayout l1 = make_native(AV_CH_LAYOUT_STEREO);
            AVChannelLayout l2 = make_native(AV_CH_LAYOUT_STEREO);
            AVChannelLayout la[2] = { l1, {0} };
            AVChannelLayout lb[2] = { l2, {0} };
            AVFilterChannelLayouts *ca = ff_make_channel_layout_list(la);
            AVFilterChannelLayouts *cb = ff_make_channel_layout_list(lb);
            AVFilterChannelLayouts *rc = NULL, *rd = NULL;
            CHECK(ff_channel_layouts_ref(ca, &rc));
            CHECK(ff_channel_layouts_ref(cb, &rd));
            printf("tbl_can_merge_cl ret=%d\n", neg->mergers[0].can_merge(ca, cb));
            printf("tbl_merge_cl ret=%d\n", neg->mergers[0].merge(ca, cb));
            dump_cl("  survivor", rc);
            ff_channel_layouts_unref(&rc);
            ff_channel_layouts_unref(&rd);
            av_channel_layout_uninit(&l1);
            av_channel_layout_uninit(&l2);
        }
        {
            static const int s1[] = { AV_SAMPLE_FMT_S16, -1 };
            static const int s2[] = { AV_SAMPLE_FMT_S16P, -1 };
            AVFilterFormats *fa = ff_make_format_list(s1);
            AVFilterFormats *fb = ff_make_format_list(s2);
            AVFilterFormats *ra = NULL, *rb = NULL;
            CHECK(ff_formats_ref(fa, &ra));
            CHECK(ff_formats_ref(fb, &rb));
            printf("tbl_can_merge_smp ret=%d\n", neg->mergers[2].can_merge(fa, fb));
            printf("tbl_merge_smp ret=%d\n", neg->mergers[2].merge(fa, fb));
            dump_fmts("  survivor", ra);
            ff_formats_unref(&ra);
            ff_formats_unref(&rb);
        }
    }
}

/* ------------------------------------------------------------ section 9 */
/* set_common helpers */

typedef struct TestCtx {
    AVFilterContext ctx;
    AVFilterLink in0, in1, out0, out1;
    AVFilterLink *in_links[2];
    AVFilterLink *out_links[2];
} TestCtx;

static void testctx_init(TestCtx *t, int nb_in, int nb_out, int in_type, int out_type)
{
    memset(t, 0, sizeof(*t));
    t->in0.type = in_type;
    t->in1.type = in_type;
    t->out0.type = out_type;
    t->out1.type = out_type;
    t->in_links[0] = nb_in > 0 ? &t->in0 : NULL;
    t->in_links[1] = nb_in > 1 ? &t->in1 : NULL;
    t->out_links[0] = nb_out > 0 ? &t->out0 : NULL;
    t->out_links[1] = nb_out > 1 ? &t->out1 : NULL;
    t->ctx.inputs = t->in_links;
    t->ctx.outputs = t->out_links;
    t->ctx.nb_inputs = nb_in;
    t->ctx.nb_outputs = nb_out;
}

static void section_set_common(void)
{
    static const int pix[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1 };
    static const int smp[] = { AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, -1 };
    static const int rates[] = { 44100, 48000, -1 };
    static const int csp[] = { AVCOL_SPC_BT709, -1 };
    TestCtx t;
    AVFilterFormats *f;
    AVFilterChannelLayouts *cl;
    AVChannelLayout stereo = make_native(AV_CH_LAYOUT_STEREO);
    AVChannelLayout cls[2];

    printf("== set_common ==\n");

    /* ff_set_common_formats: video context, 1 in + 1 out */
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    f = ff_make_format_list(pix);
    printf("sc_formats ret=%d\n", ff_set_common_formats(&t.ctx, f));
    dump_cfg("in0", &t.in0.outcfg);
    dump_cfg("out0", &t.out0.incfg);
    printf("in0.outcfg.fmts==f %d out0.incfg.fmts==f %d\n",
           t.in0.outcfg.formats == f, t.out0.incfg.formats == f);

    /* second call: slots already set -> list freed (refcount 0) */
    f = ff_make_format_list(pix);
    printf("sc_formats_again ret=%d\n", ff_set_common_formats(&t.ctx, f));

    /* media type filtering: audio list on video context */
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    f = ff_make_format_list(smp);
    printf("sc_smp_on_video ret=%d\n", ff_set_common_formats(&t.ctx, f));
    printf("in0.outcfg.fmts null %d\n", t.in0.outcfg.formats == NULL);

    /* ff_set_common_samplerates: audio context */
    testctx_init(&t, 2, 2, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    f = ff_make_format_list(rates);
    printf("sc_rates ret=%d\n", ff_set_common_samplerates(&t.ctx, f));
    printf("in0 rates==f %d in1 rates==f %d out0 rates==f %d out1 rates==f %d\n",
           t.in0.outcfg.samplerates == f, t.in1.outcfg.samplerates == f,
           t.out0.incfg.samplerates == f, t.out1.incfg.samplerates == f);

    /* NULL input link is skipped */
    testctx_init(&t, 2, 0, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    t.in_links[0] = NULL;
    f = ff_make_format_list(rates);
    printf("sc_rates_null_in ret=%d\n", ff_set_common_samplerates(&t.ctx, f));
    printf("in1 rates==f %d\n", t.in1.outcfg.samplerates == f);

    /* ff_set_common_channel_layouts */
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    cls[0] = stereo; cls[1] = (AVChannelLayout){0};
    cl = ff_make_channel_layout_list(cls);
    printf("sc_cl ret=%d\n", ff_set_common_channel_layouts(&t.ctx, cl));
    printf("in0 cl==cl %d out0 cl==cl %d\n",
           t.in0.outcfg.channel_layouts == cl, t.out0.incfg.channel_layouts == cl);

    /* ff_set_common_channel_layouts on video link: skipped */
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    cl = ff_make_channel_layout_list(cls);
    printf("sc_cl_on_video ret=%d\n", ff_set_common_channel_layouts(&t.ctx, cl));
    printf("in0 cl null %d\n", t.in0.outcfg.channel_layouts == NULL);

    /* from_list / all_* variants */
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    printf("sc_formats_from_list ret=%d\n", ff_set_common_formats_from_list(&t.ctx, pix));
    dump_fmts("in0 fmts", t.in0.outcfg.formats);
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    printf("sc_pix_from_list ret=%d\n", ff_set_pixel_formats_from_list(&t.ctx, pix));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    printf("sc_smp_from_list ret=%d\n", ff_set_sample_formats_from_list(&t.ctx, smp));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    printf("sc_rates_from_list ret=%d\n", ff_set_common_samplerates_from_list(&t.ctx, rates));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    printf("sc_all_rates ret=%d\n", ff_set_common_all_samplerates(&t.ctx));
    dump_fmts("in0 rates", t.in0.outcfg.samplerates);
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    printf("sc_cl_from_list ret=%d\n", ff_set_common_channel_layouts_from_list(&t.ctx, cls));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    printf("sc_all_counts ret=%d\n", ff_set_common_all_channel_counts(&t.ctx));
    dump_cl("in0 cls", t.in0.outcfg.channel_layouts);
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    printf("sc_all_csp ret=%d\n", ff_set_common_all_color_spaces(&t.ctx));
    dump_fmts("in0 csp", t.in0.outcfg.color_spaces);
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    printf("sc_all_range ret=%d\n", ff_set_common_all_color_ranges(&t.ctx));
    dump_fmts("in0 range", t.in0.outcfg.color_ranges);
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    printf("sc_all_alpha ret=%d\n", ff_set_common_all_alpha_modes(&t.ctx));
    dump_fmts("in0 alpha", t.in0.outcfg.alpha_modes);
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    printf("sc_all_chroma ret=%d\n", ff_set_common_all_chroma_locations(&t.ctx));
    dump_fmts("in0 chroma", t.in0.outcfg.chroma_locations);
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    printf("sc_csp_from_list ret=%d\n", ff_set_common_color_spaces_from_list(&t.ctx, csp));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    printf("sc_range_from_list ret=%d\n", ff_set_common_color_ranges_from_list(&t.ctx, csp));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    printf("sc_alpha_from_list ret=%d\n", ff_set_common_alpha_modes_from_list(&t.ctx, csp));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    printf("sc_chroma_from_list ret=%d\n", ff_set_common_chroma_locations_from_list(&t.ctx, csp));

    /* no links at all: list is freed */
    testctx_init(&t, 0, 0, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    f = ff_make_format_list(pix);
    printf("sc_no_links ret=%d\n", ff_set_common_formats(&t.ctx, f));

    av_channel_layout_uninit(&stereo);
}

/* ----------------------------------------------------------- section 10 */
/* set_common_*2 (query_formats2) */

static void section_set_common2(void)
{
    static const int pix[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1 };
    static const int rates[] = { 44100, 48000, -1 };
    static const int csp[] = { AVCOL_SPC_BT709, -1 };
    TestCtx t;
    AVFilterFormatsConfig cfg_in[2], cfg_out[2];
    AVFilterFormatsConfig *cin[2] = { &cfg_in[0], &cfg_in[1] };
    AVFilterFormatsConfig *cout[2] = { &cfg_out[0], &cfg_out[1] };
    AVFilterFormats *f;
    AVFilterChannelLayouts *cl;
    AVChannelLayout stereo = make_native(AV_CH_LAYOUT_STEREO);
    AVChannelLayout cls[2];

    printf("== set_common2 ==\n");
    testctx_init(&t, 2, 2, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    f = ff_make_format_list(pix);
    printf("sc2_formats ret=%d\n", ff_set_common_formats2(&t.ctx, cin, cout, f));
    dump_cfg("cfg_in0", &cfg_in[0]);
    dump_cfg("cfg_out1", &cfg_out[1]);
    printf("cfg_in0.fmts==f %d cfg_out1.fmts==f %d\n",
           cfg_in[0].formats == f, cfg_out[1].formats == f);

    /* pre-set slot is skipped */
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    cfg_in[0].formats = (AVFilterFormats *)0x1; /* non-NULL sentinel */
    f = ff_make_format_list(pix);
    printf("sc2_preset ret=%d\n", ff_set_common_formats2(&t.ctx, cin, cout, f));
    printf("cfg_in0 preset kept %d cfg_in1 set %d\n",
           cfg_in[0].formats == (AVFilterFormats *)0x1, cfg_in[1].formats == f);
    /* restore: the sentinel is not a real list; just leak it */

    testctx_init(&t, 2, 2, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    f = ff_make_format_list(rates);
    printf("sc2_rates ret=%d\n", ff_set_common_samplerates2(&t.ctx, cin, cout, f));
    printf("cfg_in0.sr==f %d cfg_out0.sr==f %d\n",
           cfg_in[0].samplerates == f, cfg_out[0].samplerates == f);

    testctx_init(&t, 2, 2, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    cls[0] = stereo; cls[1] = (AVChannelLayout){0};
    cl = ff_make_channel_layout_list(cls);
    printf("sc2_cl ret=%d\n", ff_set_common_channel_layouts2(&t.ctx, cin, cout, cl));
    printf("cfg_in0.cl==cl %d cfg_out1.cl==cl %d\n",
           cfg_in[0].channel_layouts == cl, cfg_out[1].channel_layouts == cl);

    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_all_rates ret=%d\n", ff_set_common_all_samplerates2(&t.ctx, cin, cout));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_all_csp ret=%d\n", ff_set_common_all_color_spaces2(&t.ctx, cin, cout));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_all_range ret=%d\n", ff_set_common_all_color_ranges2(&t.ctx, cin, cout));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_all_alpha ret=%d\n", ff_set_common_all_alpha_modes2(&t.ctx, cin, cout));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_all_chroma ret=%d\n", ff_set_common_all_chroma_locations2(&t.ctx, cin, cout));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_all_counts ret=%d\n", ff_set_common_all_channel_counts2(&t.ctx, cin, cout));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_formats_from_list ret=%d\n", ff_set_common_formats_from_list2(&t.ctx, cin, cout, pix));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_smp_from_list ret=%d\n", ff_set_sample_formats_from_list2(&t.ctx, cin, cout, pix));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_pix_from_list ret=%d\n", ff_set_pixel_formats_from_list2(&t.ctx, cin, cout, pix));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_rates_from_list ret=%d\n", ff_set_common_samplerates_from_list2(&t.ctx, cin, cout, rates));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_cl_from_list ret=%d\n", ff_set_common_channel_layouts_from_list2(&t.ctx, cin, cout, cls));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_csp_from_list ret=%d\n", ff_set_common_color_spaces_from_list2(&t.ctx, cin, cout, csp));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_range_from_list ret=%d\n", ff_set_common_color_ranges_from_list2(&t.ctx, cin, cout, csp));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_alpha_from_list ret=%d\n", ff_set_common_alpha_modes_from_list2(&t.ctx, cin, cout, csp));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(cfg_in, 0, sizeof(cfg_in));
    memset(cfg_out, 0, sizeof(cfg_out));
    printf("sc2_chroma_from_list ret=%d\n", ff_set_common_chroma_locations_from_list2(&t.ctx, cin, cout, csp));

    av_channel_layout_uninit(&stereo);
}

/* ----------------------------------------------------------- section 11 */
/* ff_default_query_formats */

static void section_default_query(void)
{
    static const int pix[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24, AV_PIX_FMT_NONE };
    static const int smp[] = { AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_NONE };
    TestCtx t;
    FFFilter ff;
    AVFilterLink link;
    AVFilterLink *links[1];
    AVFilterContext ctx;

    printf("== default_query_formats ==\n");

    /* SINGLE_PIXFMT on a video context */
    memset(&t, 0, sizeof(t));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(&ff, 0, sizeof(ff));
    ff.formats_state = FF_FILTER_FORMATS_SINGLE_PIXFMT;
    ff.formats.pix_fmt = AV_PIX_FMT_YUV444P;
    t.ctx.filter = &ff.p;
    printf("dq_single_pix ret=%d\n", ff_default_query_formats(&t.ctx));
    dump_cfg("in0", &t.in0.outcfg);
    printf("in0 fmts nb=%u\n", t.in0.outcfg.formats ? t.in0.outcfg.formats->nb_formats : 999);

    /* SINGLE_SAMPLEFMT on an audio context */
    memset(&t, 0, sizeof(t));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    memset(&ff, 0, sizeof(ff));
    ff.formats_state = FF_FILTER_FORMATS_SINGLE_SAMPLEFMT;
    ff.formats.sample_fmt = AV_SAMPLE_FMT_FLTP;
    t.ctx.filter = &ff.p;
    printf("dq_single_smp ret=%d\n", ff_default_query_formats(&t.ctx));
    dump_cfg("in0", &t.in0.outcfg);

    /* PIXFMT_LIST */
    memset(&t, 0, sizeof(t));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(&ff, 0, sizeof(ff));
    ff.formats_state = FF_FILTER_FORMATS_PIXFMT_LIST;
    ff.formats.pixels_list = pix;
    t.ctx.filter = &ff.p;
    printf("dq_pixlist ret=%d\n", ff_default_query_formats(&t.ctx));
    dump_fmts("in0 fmts", t.in0.outcfg.formats);

    /* SAMPLEFMTS_LIST */
    memset(&t, 0, sizeof(t));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    memset(&ff, 0, sizeof(ff));
    ff.formats_state = FF_FILTER_FORMATS_SAMPLEFMTS_LIST;
    ff.formats.samples_list = smp;
    t.ctx.filter = &ff.p;
    printf("dq_smplist ret=%d\n", ff_default_query_formats(&t.ctx));
    dump_fmts("in0 fmts", t.in0.outcfg.formats);

    /* PASSTHROUGH with video input */
    memset(&t, 0, sizeof(t));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(&ff, 0, sizeof(ff));
    ff.formats_state = FF_FILTER_FORMATS_PASSTHROUGH;
    t.ctx.filter = &ff.p;
    printf("dq_passthrough_video ret=%d\n", ff_default_query_formats(&t.ctx));
    printf("in0 fmts nb=%u (all pix fmts)\n", t.in0.outcfg.formats ? t.in0.outcfg.formats->nb_formats : 999);

    /* PASSTHROUGH with audio input */
    memset(&t, 0, sizeof(t));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    memset(&ff, 0, sizeof(ff));
    ff.formats_state = FF_FILTER_FORMATS_PASSTHROUGH;
    t.ctx.filter = &ff.p;
    printf("dq_passthrough_audio ret=%d\n", ff_default_query_formats(&t.ctx));
    dump_fmts("in0 fmts", t.in0.outcfg.formats);

    /* QUERY_FUNC / QUERY_FUNC2 / unknown state fall through to passthrough */
    memset(&t, 0, sizeof(t));
    testctx_init(&t, 1, 1, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(&ff, 0, sizeof(ff));
    ff.formats_state = FF_FILTER_FORMATS_QUERY_FUNC;
    t.ctx.filter = &ff.p;
    printf("dq_query_func ret=%d\n", ff_default_query_formats(&t.ctx));
    printf("in0 fmts nb=%u\n", t.in0.outcfg.formats ? t.in0.outcfg.formats->nb_formats : 999);

    /* no inputs: uses outputs[0]->type; no outputs: defaults to VIDEO */
    memset(&t, 0, sizeof(t));
    testctx_init(&t, 0, 1, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_AUDIO);
    memset(&ff, 0, sizeof(ff));
    ff.formats_state = FF_FILTER_FORMATS_PASSTHROUGH;
    t.ctx.filter = &ff.p;
    printf("dq_no_inputs ret=%d\n", ff_default_query_formats(&t.ctx));
    printf("out0 fmts nb=%u\n", t.out0.incfg.formats ? t.out0.incfg.formats->nb_formats : 999);

    memset(&t, 0, sizeof(t));
    testctx_init(&t, 0, 0, AVMEDIA_TYPE_VIDEO, AVMEDIA_TYPE_VIDEO);
    memset(&ff, 0, sizeof(ff));
    ff.formats_state = FF_FILTER_FORMATS_PASSTHROUGH;
    t.ctx.filter = &ff.p;
    printf("dq_no_links ret=%d\n", ff_default_query_formats(&t.ctx));

    /* direct context construction (no TestCtx) */
    memset(&ctx, 0, sizeof(ctx));
    memset(&link, 0, sizeof(link));
    memset(&ff, 0, sizeof(ff));
    link.type = AVMEDIA_TYPE_VIDEO;
    links[0] = &link;
    ctx.inputs = links;
    ctx.nb_inputs = 1;
    ff.formats_state = FF_FILTER_FORMATS_SINGLE_PIXFMT;
    ff.formats.pix_fmt = AV_PIX_FMT_YUV420P;
    ctx.filter = &ff.p;
    printf("dq_direct ret=%d\n", ff_default_query_formats(&ctx));
    dump_cfg("link", &link.outcfg);
}

/* ----------------------------------------------------------- section 12 */
/* checks */

static void section_checks(void)
{
    static const int good[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P, -1 };
    static const int dup[] = { AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, -1 };
    static const int empty[] = { -1 };
    static const int csp_reserved[] = { AVCOL_SPC_RESERVED, -1 };
    static const int csp_good[] = { AVCOL_SPC_BT709, AVCOL_SPC_FCC, -1 };
    AVFilterFormats *f;
    AVFilterChannelLayouts *cl;
    AVChannelLayout stereo = make_native(AV_CH_LAYOUT_STEREO);
    AVChannelLayout layouts[4];

    printf("== checks ==\n");
    printf("check_pix_null=%d\n", ff_formats_check_pixel_formats(NULL, NULL));
    f = ff_make_format_list(good);
    printf("check_pix_good=%d\n", ff_formats_check_pixel_formats(NULL, f));
    ff_formats_unref(&f);
    f = ff_make_format_list(dup);
    printf("check_pix_dup=%d\n", ff_formats_check_pixel_formats(NULL, f));
    ff_formats_unref(&f);
    f = ff_make_format_list(empty);
    printf("check_pix_empty=%d\n", ff_formats_check_pixel_formats(NULL, f));
    ff_formats_unref(&f);

    printf("check_smp_null=%d\n", ff_formats_check_sample_formats(NULL, NULL));
    f = ff_make_format_list(good);
    printf("check_smp_good=%d\n", ff_formats_check_sample_formats(NULL, f));
    ff_formats_unref(&f);

    printf("check_rates_null=%d\n", ff_formats_check_sample_rates(NULL, NULL));
    f = ff_make_format_list(empty);
    printf("check_rates_empty=%d\n", ff_formats_check_sample_rates(NULL, f));
    ff_formats_unref(&f);
    f = ff_make_format_list(dup);
    printf("check_rates_dup=%d\n", ff_formats_check_sample_rates(NULL, f));
    ff_formats_unref(&f);

    printf("check_csp_null=%d\n", ff_formats_check_color_spaces(NULL, NULL));
    f = ff_make_format_list(csp_good);
    printf("check_csp_good=%d\n", ff_formats_check_color_spaces(NULL, f));
    ff_formats_unref(&f);
    f = ff_make_format_list(csp_reserved);
    printf("check_csp_reserved=%d\n", ff_formats_check_color_spaces(NULL, f));
    ff_formats_unref(&f);

    printf("check_range_null=%d\n", ff_formats_check_color_ranges(NULL, NULL));
    f = ff_make_format_list(good);
    printf("check_range_good=%d\n", ff_formats_check_color_ranges(NULL, f));
    ff_formats_unref(&f);
    printf("check_alpha_null=%d\n", ff_formats_check_alpha_modes(NULL, NULL));
    printf("check_chroma_null=%d\n", ff_formats_check_chroma_locations(NULL, NULL));

    printf("check_cl_null=%d\n", ff_formats_check_channel_layouts(NULL, NULL));
    cl = ff_all_channel_layouts();
    printf("check_cl_all=%d\n", ff_formats_check_channel_layouts(NULL, cl));
    ff_channel_layouts_unref(&cl);
    cl = ff_all_channel_counts();
    printf("check_cl_counts=%d\n", ff_formats_check_channel_layouts(NULL, cl));
    ff_channel_layouts_unref(&cl);
    layouts[0] = stereo; layouts[1] = (AVChannelLayout){0};
    cl = ff_make_channel_layout_list(layouts);
    printf("check_cl_good=%d\n", ff_formats_check_channel_layouts(NULL, cl));
    ff_channel_layouts_unref(&cl);
    layouts[0] = stereo; layouts[1] = stereo; layouts[2] = (AVChannelLayout){0};
    cl = ff_make_channel_layout_list(layouts);
    printf("check_cl_dup=%d\n", ff_formats_check_channel_layouts(NULL, cl));
    ff_channel_layouts_unref(&cl);
    /* inconsistent generic list: all_layouts=0, all_counts=1 */
    cl = ff_all_channel_counts();
    cl->all_layouts = 0;
    printf("check_cl_inconsistent=%d\n", ff_formats_check_channel_layouts(NULL, cl));
    ff_channel_layouts_unref(&cl);
    /* empty concrete list */
    cl = ff_make_channel_layout_list((AVChannelLayout[]){ {0} });
    printf("check_cl_empty=%d\n", ff_formats_check_channel_layouts(NULL, cl));
    ff_channel_layouts_unref(&cl);
    /* known + compatible generic count -> redundant */
    layouts[0] = stereo;
    layouts[1] = (AVChannelLayout){ .order = AV_CHANNEL_ORDER_UNSPEC, .nb_channels = 2 };
    layouts[2] = (AVChannelLayout){0};
    cl = ff_make_channel_layout_list(layouts);
    printf("check_cl_redundant=%d\n", ff_formats_check_channel_layouts(NULL, cl));
    ff_channel_layouts_unref(&cl);

    av_channel_layout_uninit(&stereo);
}

int main(void)
{
    av_log_set_callback(log_cb);
    section_names();
    section_make();
    section_refs();
    section_merge_formats();
    section_merge_rates();
    section_merge_cl();
    section_print();
    section_negotiation();
    section_set_common();
    section_set_common2();
    section_default_query();
    section_checks();
    printf("DONE\n");
    return 0;
}
