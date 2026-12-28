/*
 * C oracle harness for libavfilter/audio.c (FFmpeg release/9.1).
 *
 * Compiles the *verbatim* upstream libavfilter/audio.c against the FFmpeg
 * 9.1 source tree and static libavutil, drives every function in the file
 * with deterministic inputs and dumps the results.  The stdout blob is the
 * ORACLE string embedded in ../oracle_filter_audio.rs; replaying it against
 * the Rust port is a bit-exact differential test.
 *
 * Build (paths match the swarm image):
 *
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9-inst/include \
 *       -o /tmp/opencode/audioharness/oracle \
 *       harness.c /home/vscode/ffmpeg9/libavfilter/audio.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lz -latomic -pthread
 *
 * Run: ./oracle > fixture.txt   (356 lines, no ASLR-dependent output)
 *
 * Wire format (one record per line):
 *
 *   VERSION 9.1
 *   PAD <name> <type>
 *   SR  <arghex> <ret> <err>
 *   CL  <arghex> <nret-present> <err> <nret> <order> <nch> <mask> <nmap>
 *       [<id>...] [<namehex|->...]
 *   BUF|NULL <tag> <err> [fmt=.. ns=.. sr=.. <order> <nch> <mask> <nmap>
 *       [<id>...] [<namehex|->...] ls=.. next=.. planes=..
 *       p0=<hex> ...]
 *   GET <tag> <err> [same frame dump]
 *
 * All arguments and plane bytes are hex-encoded so the fixture is
 * whitespace-safe.  <namehex|-> is the hex of a non-empty channel name, or
 * "-" for an empty one.
 *
 * Modeling note: AVChannelLayout.u is a union of mask (NATIVE/AMBISONIC)
 * and map (CUSTOM).  For CUSTOM layouts the C harness therefore prints
 * mask = 0, matching the Rust model where mask and map are separate fields
 * (the C pointer value would be ASLR-dependent and is not observable
 * through the public API).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

#include "libavutil/avassert.h"
#include "libavutil/channel_layout.h"
#include "libavutil/common.h"
#include "libavutil/cpu.h"
#include "libavutil/eval.h"
#include "libavutil/framepool.h"
#include "libavutil/frame.h"
#include "libavutil/log.h"
#include "libavutil/samplefmt.h"

#include "libavfilter/audio.h"
#include "libavfilter/avfilter.h"
#include "libavfilter/avfilter_internal.h"
#include "libavfilter/filters.h"

static const char *sr_args[] = {
    "44100",
    "44100.0",
    "44100.5",
    "0",
    "-1",
    "1",
    "1e3",
    "1k",
    "1kB",
    "1dB",
    "abc",
    "",
    "44100abc",
    " 44100",
    "44100 ",
    "0x10",
    "0X10",
    "2147483647",
    "2147483648",
    "1e10",
    "inf",
    "nan",
    "1.5",
    "0.5",
    "1M",
    "1Mi",
    "1B",
    "1G",
    "1Gi",
    "1T",
    "1d",
    "1i",
    "1e",
    "1E",
    "1Z",
    "1z",
    "1Y",
    "1y",
    "1P",
    "1p",
    "1H",
    "1h",
    "1c",
    "1m",
    "1u",
    "1n",
    "1f",
    "1a",
    "1K",
    "1g",
    "1t",
    "+44100",
    ".5",
    "1.",
    "1e+3",
    "1e-3",
    "0b101",
    "010",
    "0o10",
    "1_000",
    "44100\x0a""",
    "\x09""44100",
    "1e309",
    "-1e309",
    "1e-309",
    "1.0e3",
    "00044100",
    "44100.000",
    "  1k",
    "1k ",
    "1KB",
    "1KIB",
    "1ki",
};
typedef struct { const char *arg; int nret_present; } ClCase;
static const ClCase cl_cases[] = {
    { "stereo", 0 },
    { "stereo", 1 },
    { "5.1", 0 },
    { "5.1", 1 },
    { "mono", 0 },
    { "mono", 1 },
    { "FL+FR", 0 },
    { "FL+FR", 1 },
    { "3", 0 },
    { "3", 1 },
    { "0x3", 0 },
    { "0x3", 1 },
    { "6 channels", 0 },
    { "6 channels", 1 },
    { "bogus", 0 },
    { "bogus", 1 },
    { "", 0 },
    { "", 1 },
    { "ambisonic 1", 0 },
    { "ambisonic 1", 1 },
    { "2c", 0 },
    { "2c", 1 },
    { "FL+FR+FC", 0 },
    { "FL+FR+FC", 1 },
    { "7.1", 0 },
    { "7.1", 1 },
    { "0", 0 },
    { "0", 1 },
    { "1 channels", 0 },
    { "1 channels", 1 },
    { "FL", 0 },
    { "FL", 1 },
    { "FR", 0 },
    { "FR", 1 },
    { "FC", 0 },
    { "FC", 1 },
    { "LFE", 0 },
    { "LFE", 1 },
    { "BL", 0 },
    { "BL", 1 },
    { "BR", 0 },
    { "BR", 1 },
    { "BC", 0 },
    { "BC", 1 },
    { "SL", 0 },
    { "SL", 1 },
    { "SR", 0 },
    { "SR", 1 },
    { "TC", 0 },
    { "TC", 1 },
    { "TFL", 0 },
    { "TFL", 1 },
    { "TFR", 0 },
    { "TFR", 1 },
    { "3 channels (FL+FR+FC)", 0 },
    { "3 channels (FL+FR+FC)", 1 },
    { "10 channels", 0 },
    { "10 channels", 1 },
    { "0x7fffffff", 0 },
    { "0x7fffffff", 1 },
    { "0xFFFFFFFFFFFFFFFF", 0 },
    { "0xFFFFFFFFFFFFFFFF", 1 },
    { "63 channels", 0 },
    { "63 channels", 1 },
    { "64 channels", 0 },
    { "64 channels", 1 },
    { "65 channels", 0 },
    { "65 channels", 1 },
    { "FL+FR@name", 0 },
    { "FL+FR@name", 1 },
    { "2 channels", 0 },
    { "2 channels", 1 },
    { "1", 0 },
    { "1", 1 },
    { "2", 0 },
    { "2", 1 },
    { "7", 0 },
    { "7", 1 },
    { "8", 0 },
    { "8", 1 },
    { "9", 0 },
    { "9", 1 },
    { "10", 0 },
    { "10", 1 },
    { "16", 0 },
    { "16", 1 },
    { "32", 0 },
    { "32", 1 },
    { "64", 0 },
    { "64", 1 },
    { "0x1", 0 },
    { "0x1", 1 },
    { "0x2", 0 },
    { "0x2", 1 },
    { "0x4", 0 },
    { "0x4", 1 },
    { "0x8", 0 },
    { "0x8", 1 },
    { "0x10", 0 },
    { "0x10", 1 },
    { "0x20", 0 },
    { "0x20", 1 },
    { "0x40", 0 },
    { "0x40", 1 },
    { "0x80", 0 },
    { "0x80", 1 },
    { "0x100", 0 },
    { "0x100", 1 },
    { "0x200", 0 },
    { "0x200", 1 },
    { "0x400", 0 },
    { "0x400", 1 },
    { "0x800", 0 },
    { "0x800", 1 },
    { "0x1000", 0 },
    { "0x1000", 1 },
    { "0x2000", 0 },
    { "0x2000", 1 },
    { "0x4000", 0 },
    { "0x4000", 1 },
    { "0x8000", 0 },
    { "0x8000", 1 },
    { "0x10000", 0 },
    { "0x10000", 1 },
    { "0x20000", 0 },
    { "0x20000", 1 },
    { "0x40000", 0 },
    { "0x40000", 1 },
    { "0x80000", 0 },
    { "0x80000", 1 },
    { "0x100000", 0 },
    { "0x100000", 1 },
    { "0x200000", 0 },
    { "0x200000", 1 },
    { "0x400000", 0 },
    { "0x400000", 1 },
    { "0x800000", 0 },
    { "0x800000", 1 },
    { "0x1000000", 0 },
    { "0x1000000", 1 },
    { "0x2000000", 0 },
    { "0x2000000", 1 },
    { "0x4000000", 0 },
    { "0x4000000", 1 },
    { "0x8000000", 0 },
    { "0x8000000", 1 },
    { "0x10000000", 0 },
    { "0x10000000", 1 },
    { "0x20000000", 0 },
    { "0x20000000", 1 },
    { "0x40000000", 0 },
    { "0x40000000", 1 },
    { "0x80000000", 0 },
    { "0x80000000", 1 },
    { "0x100000000", 0 },
    { "0x100000000", 1 },
    { "0x200000000", 0 },
    { "0x200000000", 1 },
    { "0x400000000", 0 },
    { "0x400000000", 1 },
    { "0x800000000", 0 },
    { "0x800000000", 1 },
    { "0x1000000000", 0 },
    { "0x1000000000", 1 },
    { "0x2000000000", 0 },
    { "0x2000000000", 1 },
    { "0x4000000000", 0 },
    { "0x4000000000", 1 },
    { "0x8000000000", 0 },
    { "0x8000000000", 1 },
    { "0x10000000000", 0 },
    { "0x10000000000", 1 },
    { "0x20000000000", 0 },
    { "0x20000000000", 1 },
    { "0x40000000000", 0 },
    { "0x40000000000", 1 },
    { "0x80000000000", 0 },
    { "0x80000000000", 1 },
    { "0x100000000000", 0 },
    { "0x100000000000", 1 },
    { "0x200000000000", 0 },
    { "0x200000000000", 1 },
    { "0x400000000000", 0 },
    { "0x400000000000", 1 },
    { "0x800000000000", 0 },
    { "0x800000000000", 1 },
    { "0x1000000000000", 0 },
    { "0x1000000000000", 1 },
    { "0x2000000000000", 0 },
    { "0x2000000000000", 1 },
    { "0x4000000000000", 0 },
    { "0x4000000000000", 1 },
    { "0x8000000000000", 0 },
    { "0x8000000000000", 1 },
    { "0x10000000000000", 0 },
    { "0x10000000000000", 1 },
    { "0x20000000000000", 0 },
    { "0x20000000000000", 1 },
    { "0x40000000000000", 0 },
    { "0x40000000000000", 1 },
    { "0x80000000000000", 0 },
    { "0x80000000000000", 1 },
    { "0x100000000000000", 0 },
    { "0x100000000000000", 1 },
    { "0x200000000000000", 0 },
    { "0x200000000000000", 1 },
    { "0x400000000000000", 0 },
    { "0x400000000000000", 1 },
    { "0x800000000000000", 0 },
    { "0x800000000000000", 1 },
    { "0x1000000000000000", 0 },
    { "0x1000000000000000", 1 },
    { "0x2000000000000000", 0 },
    { "0x2000000000000000", 1 },
    { "0x4000000000000000", 0 },
    { "0x4000000000000000", 1 },
    { "0x8000000000000000", 0 },
    { "0x8000000000000000", 1 },
    { "0xFFFFFFFFFFFFFFFF", 0 },
    { "0xFFFFFFFFFFFFFFFF", 1 },
    { "FL+FR+FC+LFE+BL+BR+BC+SL+SR+TC+TFL+TFR", 0 },
    { "FL+FR+FC+LFE+BL+BR+BC+SL+SR+TC+TFL+TFR", 1 },
    { "ambisonic 0", 0 },
    { "ambisonic 0", 1 },
    { "ambisonic 2", 0 },
    { "ambisonic 2", 1 },
    { "ambisonic 1+FL", 0 },
    { "ambisonic 1+FL", 1 },
    { "ambisonic 1+0x3", 0 },
    { "ambisonic 1+0x3", 1 },
    { "3c", 0 },
    { "3c", 1 },
    { "3C", 0 },
    { "3C", 1 },
    { "3 channels", 0 },
    { "3 channels", 1 },
    { "3 CHANNELS", 0 },
    { "3 CHANNELS", 1 },
    { " 3 channels", 0 },
    { " 3 channels", 1 },
    { "3 channels ", 0 },
    { "3 channels ", 1 },
};
typedef struct { const char *tag; int fmt; int rate; int ns; const char *layout; int order; int nch; uint64_t mask; } BufCase;
static const BufCase buf_cases[] = {
    { "s16_stereo_100", 1, 44100, 100, "stereo", 0, 0, 0 },
    { "s16p_stereo_100", 6, 44100, 100, "stereo", 0, 0, 0 },
    { "fltp_51_33", 8, 48000, 33, "5.1", 0, 0, 0 },
    { "flt_51_33", 3, 48000, 33, "5.1", 0, 0, 0 },
    { "u8_mono_1", 0, 8000, 1, "1 channels", 0, 0, 0 },
    { "u8p_mono_1", 5, 8000, 1, "1 channels", 0, 0, 0 },
    { "dbl_stereo_31", 4, 44100, 31, "stereo", 0, 0, 0 },
    { "dblp_stereo_32", 9, 44100, 32, "stereo", 0, 0, 0 },
    { "s64_stereo_33", 10, 44100, 33, "stereo", 0, 0, 0 },
    { "s64p_stereo_33", 11, 44100, 33, "stereo", 0, 0, 0 },
    { "dsd_stereo_100", 12, 44100, 100, "stereo", 0, 0, 0 },
    { "s32p_51_1", 7, 44100, 1, "5.1", 0, 0, 0 },
    { "s16p_10_33", 6, 44100, 33, "10 channels", 0, 0, 0 },
    { "s16_10_33", 1, 44100, 33, "10 channels", 0, 0, 0 },
    { "fltp_custom_33", 8, 44100, 33, "FL+FR", 0, 0, 0 },
    { "fltp_unspec_33", 8, 44100, 33, "2 channels", 0, 0, 0 },
    { "s16p_stereo_0", 6, 44100, 0, "stereo", 0, 0, 0 },
    { "s16p_stereo_neg", 6, 44100, -1, "stereo", 0, 0, 0 },
    { "s16p_badfmt_100", -1, 44100, 100, "stereo", 0, 0, 0 },
    { "s16p_badfmt2_100", 99, 44100, 100, "stereo", 0, 0, 0 },
    { "s16p_huge_100", 6, 44100, 2147483647, "stereo", 0, 0, 0 },
    { "s16p_stereo_1", 6, 44100, 1, "stereo", 0, 0, 0 },
    { "s16p_stereo_31", 6, 44100, 31, "stereo", 0, 0, 0 },
    { "s16p_stereo_32", 6, 44100, 32, "stereo", 0, 0, 0 },
    { "s16p_stereo_33", 6, 44100, 33, "stereo", 0, 0, 0 },
    { "s16p_51_33", 6, 44100, 33, "5.1", 0, 0, 0 },
    { "s16p_71_33", 6, 44100, 33, "7.1", 0, 0, 0 },
    { "s16p_ambi_33", 6, 44100, 33, "ambisonic 1", 0, 0, 0 },
    { "s16p_3ch_33", 6, 44100, 33, "3 channels", 0, 0, 0 },
    { "s16p_64ch_1", 6, 44100, 1, "64 channels", 0, 0, 0 },
    { "s16p_zeroch_100", 6, 44100, 100, NULL, 0, 0, UINT64_C(0x0000000000000000) },
    { "s16p_hugech_100", 6, 44100, 100, NULL, 0, 2147483647, UINT64_C(0x0000000000000000) },
    { "s16p_hugech2_100", 6, 44100, 100, NULL, 0, 1073741824, UINT64_C(0x0000000000000000) },
};
static const BufCase null_cases[] = {
    { "null_s16p_stereo_100", 6, 44100, 100, "stereo", 0, 0, 0 },
    { "null_fltp_51_33", 8, 48000, 33, "5.1", 0, 0, 0 },
    { "null_s16p_stereo_0", 6, 44100, 0, "stereo", 0, 0, 0 },
};
static const char *get_tags[] = {
    "get_nocb",
    "get_sentinel",
    "get_nullcb",
};

static AVFilterPad test_pad = { .name = "default", .type = AVMEDIA_TYPE_AUDIO };

static AVFrame *sentinel_get_buffer(AVFilterLink *link, int nb_samples)
{
    (void)link; (void)nb_samples;
    AVFrame *f = av_frame_alloc();
    f->format = 42;
    f->nb_samples = 7;
    f->sample_rate = 1234;
    av_channel_layout_default(&f->ch_layout, 1);
    f->linesize[0] = 4;
    f->buf[0] = av_buffer_alloc(4);
    memset(f->buf[0]->data, 0xAA, 4);
    f->data[0] = f->buf[0]->data;
    return f;
}

static AVFrame *null_get_buffer(AVFilterLink *link, int nb_samples)
{
    (void)link; (void)nb_samples;
    return NULL;
}

static AVFilterPad sentinel_pad = { .name = "sentinel", .type = AVMEDIA_TYPE_AUDIO, .get_buffer = { .audio = sentinel_get_buffer } };
static AVFilterPad nullcb_pad   = { .name = "nullcb",   .type = AVMEDIA_TYPE_AUDIO, .get_buffer = { .audio = null_get_buffer } };

static void hexdump(const uint8_t *p, int n)
{
    for (int i = 0; i < n; i++) printf("%02x", p[i]);
}

static void dump_name(const char *nm)
{
    if (nm[0]) { printf(" "); hexdump((const uint8_t *)nm, (int)strlen(nm)); }
    else printf(" -");
}

static void dump_frame(AVFrame *f)
{
    int planar = av_sample_fmt_is_planar(f->format);
    int nch = f->ch_layout.nb_channels;
    int planes = planar ? nch : 1;
    int bps = av_get_bytes_per_sample(f->format);
    int block = bps * (planar ? 1 : nch);
    int n = f->nb_samples * block;
    int nmap = f->ch_layout.order == AV_CHANNEL_ORDER_CUSTOM ? f->ch_layout.nb_channels : 0;

    printf("fmt=%d ns=%d sr=%d %d %d %" PRIu64 " %d",
           f->format, f->nb_samples, f->sample_rate,
           f->ch_layout.order, f->ch_layout.nb_channels,
           (uint64_t)(f->ch_layout.order == AV_CHANNEL_ORDER_CUSTOM ? 0 : f->ch_layout.u.mask), nmap);
    for (int i = 0; i < nmap; i++) printf(" %d", f->ch_layout.u.map[i].id);
    for (int i = 0; i < nmap; i++) dump_name(f->ch_layout.u.map[i].name);
    printf(" ls=%d,%d,%d,%d next=%d planes=%d",
           f->linesize[0], f->linesize[1], f->linesize[2], f->linesize[3],
           f->nb_extended_buf, planes);
    for (int i = 0; i < planes; i++) {
        printf(" p%d=", i);
        hexdump(f->extended_data[i], n);
    }
}

static void setup_link(FilterLinkInternal *li, int fmt, int rate, const AVChannelLayout *l, AVFilterPad *pad)
{
    memset(li, 0, sizeof(*li));
    li->l.pub.format = fmt;
    li->l.pub.sample_rate = rate;
    av_channel_layout_copy(&li->l.pub.ch_layout, l);
    li->l.pub.dstpad = pad;
}

static void do_buf(const BufCase *bc)
{
    AVChannelLayout l;
    if (bc->layout) {
        av_channel_layout_from_string(&l, bc->layout);
    } else {
        memset(&l, 0, sizeof(l));
        l.order = bc->order;
        l.nb_channels = bc->nch;
        l.u.mask = bc->mask;
    }
    FilterLinkInternal li;
    setup_link(&li, bc->fmt, bc->rate, &l, &test_pad);
    AVFrame *f = ff_default_get_audio_buffer(&li.l.pub, bc->ns);
    printf("BUF %s %d", bc->tag, f ? 0 : 1);
    if (f) { printf(" "); dump_frame(f); }
    printf("\n");
    av_frame_free(&f);
    ff_frame_pool_uninit(&li.frame_pool);
    av_channel_layout_uninit(&li.l.pub.ch_layout);
    av_channel_layout_uninit(&l);
}

static void do_null(const BufCase *bc)
{
    AVChannelLayout l;
    if (bc->layout) {
        av_channel_layout_from_string(&l, bc->layout);
    } else {
        memset(&l, 0, sizeof(l));
        l.order = bc->order;
        l.nb_channels = bc->nch;
        l.u.mask = bc->mask;
    }
    static AVFilterLink *out_links[1];
    static FilterLinkInternal out_li;
    static AVFilterContext dst_ctx;
    memset(&out_li, 0, sizeof(out_li));
    out_li.l.pub.format = bc->fmt;
    out_li.l.pub.sample_rate = bc->rate;
    av_channel_layout_copy(&out_li.l.pub.ch_layout, &l);
    out_li.l.pub.dstpad = &test_pad;
    out_links[0] = &out_li.l.pub;
    memset(&dst_ctx, 0, sizeof(dst_ctx));
    dst_ctx.outputs = out_links;
    dst_ctx.nb_outputs = 1;

    FilterLinkInternal li;
    setup_link(&li, bc->fmt, bc->rate, &l, &test_pad);
    li.l.pub.dst = &dst_ctx;
    AVFrame *f = ff_null_get_audio_buffer(&li.l.pub, bc->ns);
    printf("NULL %s %d", bc->tag, f ? 0 : 1);
    if (f) { printf(" "); dump_frame(f); }
    printf("\n");
    av_frame_free(&f);
    ff_frame_pool_uninit(&li.frame_pool);
    ff_frame_pool_uninit(&out_li.frame_pool);
    av_channel_layout_uninit(&li.l.pub.ch_layout);
    av_channel_layout_uninit(&out_li.l.pub.ch_layout);
    av_channel_layout_uninit(&l);
}

static void do_get(const char *tag, int mode)
{
    AVChannelLayout l;
    av_channel_layout_from_string(&l, "stereo");
    FilterLinkInternal li;
    AVFilterPad *pad = mode == 1 ? &sentinel_pad : mode == 2 ? &nullcb_pad : &test_pad;
    setup_link(&li, AV_SAMPLE_FMT_S16P, 44100, &l, pad);
    AVFrame *f = ff_get_audio_buffer(&li.l.pub, 100);
    printf("GET %s %d", tag, f ? 0 : 1);
    if (f) { printf(" "); dump_frame(f); }
    printf("\n");
    av_frame_free(&f);
    ff_frame_pool_uninit(&li.frame_pool);
    av_channel_layout_uninit(&li.l.pub.ch_layout);
    av_channel_layout_uninit(&l);
}

int main(void)
{
    av_log_set_level(AV_LOG_QUIET);
    printf("VERSION 9.1\n");
    printf("PAD %s %d\n", ff_audio_default_filterpad[0].name, ff_audio_default_filterpad[0].type);

    for (size_t i = 0; i < sizeof(sr_args)/sizeof(sr_args[0]); i++) {
        int ret = -12345;
        int err = ff_parse_sample_rate(&ret, sr_args[i], NULL);
        printf("SR ");
        hexdump((const uint8_t *)sr_args[i], (int)strlen(sr_args[i]));
        printf(" %d %d\n", ret, err);
    }
    for (size_t i = 0; i < sizeof(cl_cases)/sizeof(cl_cases[0]); i++) {
        AVChannelLayout ret;
        memset(&ret, 0, sizeof(ret));
        int nret = -1;
        int err = ff_parse_channel_layout(&ret, cl_cases[i].nret_present ? &nret : NULL, cl_cases[i].arg, NULL);
        int nmap = ret.order == AV_CHANNEL_ORDER_CUSTOM ? ret.nb_channels : 0;
        printf("CL ");
        hexdump((const uint8_t *)cl_cases[i].arg, (int)strlen(cl_cases[i].arg));
        printf(" %d %d %d %d %d %" PRIu64 " %d", cl_cases[i].nret_present, err, nret,
               ret.order, ret.nb_channels,
               (uint64_t)(ret.order == AV_CHANNEL_ORDER_CUSTOM ? 0 : ret.u.mask), nmap);
        for (int j = 0; j < nmap; j++) printf(" %d", ret.u.map[j].id);
        for (int j = 0; j < nmap; j++) dump_name(ret.u.map[j].name);
        printf("\n");
        av_channel_layout_uninit(&ret);
    }
    for (size_t i = 0; i < sizeof(buf_cases)/sizeof(buf_cases[0]); i++) do_buf(&buf_cases[i]);
    for (size_t i = 0; i < sizeof(null_cases)/sizeof(null_cases[0]); i++) do_null(&null_cases[i]);
    for (size_t i = 0; i < sizeof(get_tags)/sizeof(get_tags[0]); i++) do_get(get_tags[i], (int)i);
    return 0;
}
