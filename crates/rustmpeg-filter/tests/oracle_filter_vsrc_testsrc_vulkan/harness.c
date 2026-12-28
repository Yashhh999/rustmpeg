/*
 * C oracle harness for libavfilter/vsrc_testsrc_vulkan.c (FFmpeg release/9.1),
 * the color_vulkan video source.
 *
 * The verbatim upstream vsrc_testsrc_vulkan.c is #included below (so the
 * file-scope static functions init_filter / testsrc_vulkan_activate /
 * testsrc_vulkan_config_props / testsrc_vulkan_uninit and the FFFilter
 * descriptor are visible) and compiled against the FFmpeg 9.1 source tree
 * and static build at /home/vscode/ffmpeg9 (configured --disable-asm
 * --enable-static --disable-shared, git 08fe207, CONFIG_VULKAN=0).
 *
 * The reference tree has no Vulkan device and no Vulkan headers, so the
 * libavfilter/vulkan_filter.h + libavutil/vulkan.h type subset is provided
 * by the stub "vulkan_filter.h" next to this file, and every ff_vk_* call
 * is a CPU-side recording stub (harness.c).  The GPU work is not observable
 * on the CPU; the stubs record their arguments (including the exact
 * push-constant payload handed to ff_vk_filter_process_simple) and perform
 * the CPU-side struct bookkeeping the real functions perform.  ff_vk_set_perm
 * is copied verbatim from libavutil/vulkan.c (pure CPU).  The SPIR-V blob
 * ff_color_comp_spv_data is build-generated from libavfilter/vulkan/
 * color.comp.glsl (glslangValidator + tools/spv2h) and absent from the
 * CONFIG_VULKAN=0 tree; a fixed placeholder is used and only its length is
 * observable (passed to the recording ff_vk_shader_link).
 *
 * Every function is driven with deterministic inputs and the results are
 * dumped as a line-oriented transcript.  Replaying the identical scenario
 * against the Rust port (crates/rustmpeg-filter/src/vsrc_testsrc_vulkan.rs)
 * and comparing the transcript byte-for-byte is a bit-exact differential
 * test.
 *
 * Build (paths match the swarm image):
 *   mkdir -p /tmp/opencode/tsrcv_oracle
 *   gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
 *       -I/home/vscode/ffmpeg9/libavfilter -I/home/vscode/ffmpeg9/libavutil \
 *       -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
 *       -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
 *       -DHAVE_AV_CONFIG_H -std=c17 \
 *       harness.c /home/vscode/ffmpeg9/libavfilter/libavfilter.a \
 *       /home/vscode/ffmpeg9/libavformat/libavformat.a \
 *       /home/vscode/ffmpeg9/libavcodec/libavcodec.a \
 *       /home/vscode/ffmpeg9/libswscale/libswscale.a \
 *       /home/vscode/ffmpeg9/libswresample/libswresample.a \
 *       /home/vscode/ffmpeg9/libavutil/libavutil.a \
 *       -lm -lbz2 -lcurl -llzma -lz -latomic -pthread -o harness
 *
 * Run: ./harness > ../fixtures/oracle_filter_vsrc_testsrc_vulkan.txt
 *
 * Determinism rules:
 *   - no pointer values are ever printed (ASLR);
 *   - graph->thread_type is zeroed after avfilter_graph_alloc() so no thread
 *     pool is created;
 *   - the age heap is disabled (age_index = -1) after config;
 *   - frame pixel buffers are filled with a fixed byte pattern and only a
 *     checksum of the logical pixels is printed;
 *   - av_log output is captured through a callback and printed inline as
 *     "LOG <level> <msg>".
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
#include "libavutil/buffer.h"
#include "libavutil/csp.h"
#include "libavutil/frame.h"
#include "libavutil/hwcontext.h"
#include "libavutil/imgutils.h"
#include "libavutil/internal.h"
#include "libavutil/log.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/pixfmt.h"
#include "libavutil/rational.h"

#include "libavfilter/avfilter.h"
#include "libavfilter/avfilter_internal.h"
#include "libavfilter/colorspace.h"
#include "libavfilter/filters.h"
#include "libavfilter/framequeue.h"
#include "libavfilter/video.h"

/* verbatim upstream source: defines the static functions + FFFilter */
#include "vsrc_testsrc_vulkan.c"

#define P(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)
#define SEC(name) P("SEC %s", name)

/* ------------------------------------------------------------ log capture */

static void log_cb(void *avcl, int level, const char *fmt, va_list vl)
{
    char buf[4096];
    (void)avcl;
    vsnprintf(buf, sizeof(buf), fmt, vl);
    /* libavutil/opt.c + libavutil/eval.c internal diagnostics: the Rust
     * util port returns the error code without logging (documented util
     * simplification — "av_log() side effects are not reproduced"), so
     * these are not part of the transcript. */
    if (strstr(buf, "Undefined constant or missing") != NULL
        || strstr(buf, "option value") != NULL
        || strstr(buf, "Error setting option") != NULL
        || strstr(buf, "Setting '") != NULL
        || strstr(buf, "out of range") != NULL
        || strstr(buf, "Cannot find color") != NULL)
        return;
    printf("LOG %d %s", level, buf);
}

/* --------------------------------------------------------- bit utilities */

static uint64_t f64_bits(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* ------------------------------------------------------- Vulkan call log */

#define VKLOG_MAX 8192
typedef enum {
    VKLOG_QF_FIND = 0,
    VKLOG_EXEC_POOL_INIT,
    VKLOG_EXEC_POOL_FREE,
    VKLOG_SHADER_LOAD,
    VKLOG_SHADER_ADD_PUSH_CONST,
    VKLOG_SHADER_ADD_DESC_SET,
    VKLOG_SHADER_LINK,
    VKLOG_SHADER_REGISTER_EXEC,
    VKLOG_SHADER_FREE,
    VKLOG_FILTER_INIT_CONTEXT,
    VKLOG_FILTER_PROCESS_SIMPLE,
    VKLOG_UNINIT,
} VkLogKind;

typedef struct {
    int kind;
    int a, b, c, d;
    uint32_t u;
    uint64_t u64;
    uint32_t lg[3];
    uint8_t push[64];
    int push_len;
} VkLogRec;

static VkLogRec g_log[VKLOG_MAX];
static int g_log_n;

static void log_reset(void) { g_log_n = 0; }

static VkLogRec *log_push(int kind)
{
    VkLogRec *r = NULL;
    if (g_log_n < VKLOG_MAX) {
        memset(&g_log[g_log_n], 0, sizeof(g_log[g_log_n]));
        g_log[g_log_n].kind = kind;
        r = &g_log[g_log_n];
        g_log_n++;
    }
    return r;
}

static void log_dump(const char *tag)
{
    P("%s.log.n=%d", tag, g_log_n);
    for (int i = 0; i < g_log_n; i++) {
        const VkLogRec *r = &g_log[i];
        P("%s.log[%d].kind=%d a=%d b=%d c=%d d=%d u=%u u64=%" PRIu64
          " lg=%u,%u,%u",
          tag, i, r->kind, r->a, r->b, r->c, r->d, r->u, r->u64,
          r->lg[0], r->lg[1], r->lg[2]);
        if (r->push_len > 0) {
            printf("%s.log[%d].push=", tag, i);
            for (int j = 0; j < r->push_len; j++)
                printf("%02x", r->push[j]);
            P("");
        }
    }
}

/* ------------------------------------------------- SPIR-V placeholder blob */

/* The real ff_color_comp_spv_data is generated at build time from
 * libavfilter/vulkan/color.comp.glsl; the CONFIG_VULKAN=0 reference tree
 * does not build it.  Only the length reaches the recording ff_vk_shader_link. */
const unsigned char ff_color_comp_spv_data[] = { 0x03, 0x02, 0x23, 0x07 };
const unsigned int ff_color_comp_spv_len = sizeof(ff_color_comp_spv_data);

/* ------------------------------------------- ff_vk_* recording stubs */

AVVulkanDeviceQueueFamily *ff_vk_qf_find(FFVulkanContext *s,
                                         VkQueueFlagBits flags, int idx)
{
    static AVVulkanDeviceQueueFamily qf = { 0, 1, VK_QUEUE_COMPUTE_BIT, 0 };
    VkLogRec *r;
    (void)s;
    r = log_push(VKLOG_QF_FIND);
    if (r) { r->a = flags; r->b = idx; }
    /* No device: synthesize the deterministic compute queue family a
     * compute-capable device would yield (idx 0, one queue). */
    qf.flags = flags;
    return &qf;
}

int ff_vk_exec_pool_init(FFVulkanContext *s, AVVulkanDeviceQueueFamily *qf,
                         FFVkExecPool *pool, int nb_contexts,
                         int nb_queries, uint32_t query_type, int query_64bit,
                         const void *query_create_pnext)
{
    VkLogRec *r;
    (void)s; (void)qf; (void)nb_queries; (void)query_type;
    (void)query_64bit; (void)query_create_pnext;
    r = log_push(VKLOG_EXEC_POOL_INIT);
    if (r) r->a = nb_contexts;
    pool->idx = 0;
    pool->pool_size = nb_contexts;
    pool->nb_reg_shd = 0;
    return 0;
}

void ff_vk_exec_pool_free(FFVulkanContext *s, FFVkExecPool *pool)
{
    (void)s;
    log_push(VKLOG_EXEC_POOL_FREE);
    pool->pool_size = 0;
    pool->nb_reg_shd = 0;
}

int ff_vk_shader_load(FFVulkanShader *shd, VkShaderStageFlags stage,
                      const char *name, uint32_t lg_size[3], int precompiled)
{
    VkLogRec *r = log_push(VKLOG_SHADER_LOAD);
    if (r) {
        r->a = stage;
        r->u = precompiled;
        r->lg[0] = lg_size[0]; r->lg[1] = lg_size[1]; r->lg[2] = lg_size[2];
    }
    shd->stage = stage;
    shd->name = name;
    shd->precompiled = precompiled;
    shd->lg_size[0] = lg_size[0];
    shd->lg_size[1] = lg_size[1];
    shd->lg_size[2] = lg_size[2];
    return 0;
}

int ff_vk_shader_add_push_const(FFVulkanShader *shd, int offset, int size,
                                VkShaderStageFlags stages)
{
    VkLogRec *r = log_push(VKLOG_SHADER_ADD_PUSH_CONST);
    if (r) { r->a = offset; r->b = size; r->u = stages; }
    if (shd->push_consts_num < FF_VK_MAX_PUSH_CONSTS) {
        shd->push_consts[shd->push_consts_num].stageFlags = stages;
        shd->push_consts[shd->push_consts_num].offset = offset;
        shd->push_consts[shd->push_consts_num].size = size;
        shd->push_consts_num++;
    }
    return 0;
}

void ff_vk_shader_add_descriptor_set(FFVulkanContext *s, FFVulkanShader *shd,
                                     const FFVulkanDescriptorSetBinding *desc,
                                     int nb, int set)
{
    VkLogRec *r = log_push(VKLOG_SHADER_ADD_DESC_SET);
    (void)s;
    if (r) {
        r->a = nb; r->b = set;
        if (nb > 0) {
            r->c = desc[0].type;
            r->d = desc[0].stages;
            r->u = desc[0].elems;
        }
    }
    if (set >= 0 && set < FF_VK_MAX_DESCRIPTOR_SETS) {
        FFVulkanDescriptorSet *ds = &shd->desc_set[set];
        for (int i = 0; i < nb && i < FF_VK_MAX_DESCRIPTOR_BINDINGS; i++) {
            ds->binding[i].binding = i;
            ds->binding[i].descriptorType = desc[i].type;
            ds->binding[i].descriptorCount = desc[i].elems;
            ds->binding[i].stageFlags = desc[i].stages;
            ds->binding[i].pImmutableSamplers = NULL;
            ds->binding_offset[i] = 0;
        }
        ds->nb_bindings = nb;
        ds->singular = 1;
        if (set >= shd->nb_descriptor_sets)
            shd->nb_descriptor_sets = set + 1;
    }
}

int ff_vk_shader_link(FFVulkanContext *s, FFVulkanShader *shd,
                      const void *spv_data, uint32_t spv_len,
                      const char *entry_point)
{
    VkLogRec *r = log_push(VKLOG_SHADER_LINK);
    (void)s; (void)shd; (void)spv_data; (void)entry_point;
    if (r) r->u = spv_len;
    return 0;
}

int ff_vk_shader_register_exec(FFVulkanContext *s, FFVkExecPool *pool,
                               FFVulkanShader *shd)
{
    (void)s; (void)shd;
    log_push(VKLOG_SHADER_REGISTER_EXEC);
    pool->nb_reg_shd = 1;
    return 0;
}

void ff_vk_shader_free(FFVulkanContext *s, FFVulkanShader *shd)
{
    (void)s;
    log_push(VKLOG_SHADER_FREE);
    memset(shd, 0, sizeof(*shd));
}

int ff_vk_filter_init_context(AVFilterContext *avctx, FFVulkanContext *s,
                              AVBufferRef *frames_ref,
                              int width, int height, enum AVPixelFormat sw_format)
{
    VkLogRec *r;
    (void)avctx; (void)frames_ref;
    r = log_push(VKLOG_FILTER_INIT_CONTEXT);
    if (r) { r->a = width; r->b = height; r->c = sw_format; }
    s->output_width = width;
    s->output_height = height;
    s->output_format = sw_format;
    /* The real function builds a Vulkan frames context and stores it in
     * s->frames_ref.  A dummy 1-byte buffer stands in so the av_buffer_ref()
     * in config_props succeeds. */
    av_buffer_unref(&s->frames_ref);
    s->frames_ref = av_buffer_alloc(1);
    if (!s->frames_ref)
        return AVERROR(ENOMEM);
    return 0;
}

int ff_vk_filter_process_simple(FFVulkanContext *vkctx, FFVkExecPool *e,
                                FFVulkanShader *shd, AVFrame *out_f, AVFrame *in_f,
                                VkSampler sampler, uint32_t wgc_z,
                                void *push_src, size_t push_size)
{
    VkLogRec *r = log_push(VKLOG_FILTER_PROCESS_SIMPLE);
    (void)vkctx; (void)e; (void)shd; (void)in_f;
    if (r) {
        r->a = out_f ? 1 : 0;
        r->b = in_f ? 1 : 0;
        r->u64 = sampler;
        r->u = wgc_z;
        r->push_len = push_size <= sizeof(r->push) ? (int)push_size : (int)sizeof(r->push);
        if (push_src && r->push_len > 0)
            memcpy(r->push, push_src, r->push_len);
    }
    return 0;
}

void ff_vk_uninit(FFVulkanContext *s)
{
    log_push(VKLOG_UNINIT);
    av_buffer_unref(&s->frames_ref);
    av_buffer_unref(&s->input_frames_ref);
    s->output_width = 0;
    s->output_height = 0;
    s->output_format = AV_PIX_FMT_NONE;
}

int ff_vk_filter_init(AVFilterContext *avctx)
{
    (void)avctx;
    return 0;
}

/* ff_vk_set_perm — verbatim from libavutil/vulkan.c (release/9.1). */
void ff_vk_set_perm(enum AVPixelFormat pix_fmt, int lut[4], int inv)
{
    switch (pix_fmt) {
    case AV_PIX_FMT_GBRP:
    case AV_PIX_FMT_GBRAP:
    case AV_PIX_FMT_GBRAP10:
    case AV_PIX_FMT_GBRAP12:
    case AV_PIX_FMT_GBRAP14:
    case AV_PIX_FMT_GBRAP16:
    case AV_PIX_FMT_GBRAPF16:
    case AV_PIX_FMT_GBRP10:
    case AV_PIX_FMT_GBRP12:
    case AV_PIX_FMT_GBRP14:
    case AV_PIX_FMT_GBRP16:
    case AV_PIX_FMT_GBRPF16:
    case AV_PIX_FMT_GBRPF32:
    case AV_PIX_FMT_GBRAP32:
    case AV_PIX_FMT_GBRAPF32:
        lut[0] = 1;
        lut[1] = 2;
        lut[2] = 0;
        lut[3] = 3;
        break;
    case AV_PIX_FMT_X2BGR10:
        lut[0] = 0;
        lut[1] = 2;
        lut[2] = 1;
        lut[3] = 3;
        break;
    case AV_PIX_FMT_BGRA:
    case AV_PIX_FMT_BGR0:
        /* Stored in RGBA images, so reverse them */
        lut[0] = 2;
        lut[1] = 1;
        lut[2] = 0;
        lut[3] = 3;
        break;
    default:
        lut[0] = 0;
        lut[1] = 1;
        lut[2] = 2;
        lut[3] = 3;
        break;
    }

    if (inv) {
        int lut_tmp[4] = { lut[0], lut[1], lut[2], lut[3] };
        for (int i = 0; i < 4; i++)
            lut[lut_tmp[i]] = i;
    }

    return;
}

/* ------------------------------------------------------- graph helpers */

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

static AVFilterGraph *graph_alloc(void)
{
    AVFilterGraph *g = avfilter_graph_alloc();
    g->thread_type = 0;
    return g;
}

/* --------------------------------------------------- fake sink filter */

static AVFrame *fake_get_video_buffer(AVFilterLink *link, int w, int h)
{
    AVFrame *f = av_frame_alloc();
    TestSrcVulkanContext *s;
    if (!f)
        return NULL;
    s = link->src->priv;
    /* The real path allocates a GPU image via av_hwframe_get_buffer (the
     * link format is AV_PIX_FMT_VULKAN, a HWACCEL format av_frame_get_buffer
     * rejects).  Allocate a CPU stand-in sized for the software format, then
     * present the frame with the hardware link format. */
    f->format = s->vkctx.output_format;
    f->width  = w;
    f->height = h;
    if (av_frame_get_buffer(f, 0) < 0) {
        av_frame_free(&f);
        return NULL;
    }
    {
        const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(s->vkctx.output_format);
        for (int p = 0; p < AV_NUM_DATA_POINTERS; p++) {
            int ph = h;
            if (!f->data[p])
                continue;
            if (desc && (p == 1 || p == 2) && desc->nb_components > p)
                ph = AV_CEIL_RSHIFT(h, desc->log2_chroma_h);
            memset(f->data[p], 0xAB, f->linesize[p] * (size_t)ph);
        }
    }
    f->format = link->format;
    return f;
}

static const AVFilterPad fake_inputs[] = {
    { .name = "default", .type = AVMEDIA_TYPE_VIDEO,
      .get_buffer.video = fake_get_video_buffer },
};

static const FFFilter fake_filter = {
    .p = { .name = "fake", .inputs = fake_inputs },
    .nb_inputs = 1,
    .nb_outputs = 0,
    .flags_internal = FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS,
};

/* --------------------------------------------------------- dump helpers */

static void dump_q(const char *tag, const char *field, AVRational q)
{
    P("%s.%s=%d/%d", tag, field, q.num, q.den);
}

static void dump_color_data(const char *tag, const TestSrcVulkanPushData *opts)
{
    for (int i = 0; i < 4; i++) {
        printf("%s.color_data[%d]=", tag, i);
        for (int j = 0; j < 4; j++)
            printf("%08x", f32_bits(opts->color_data[i][j]));
        P("");
    }
}

static void dump_frame(const char *tag, const AVFrame *f, int sw_format)
{
    if (!f) {
        P("%s=NULL", tag);
        return;
    }
    P("%s.pts=%" PRId64 " duration=%" PRId64 " flags=%d pict_type=%d "
      "format=%d w=%d h=%d nb_samples=%d sar=%d/%d linesize0=%d data0=%s",
      tag, f->pts, f->duration, f->flags, f->pict_type, f->format,
      f->width, f->height, f->nb_samples,
      f->sample_aspect_ratio.num, f->sample_aspect_ratio.den,
      f->linesize[0], f->data[0] ? "nonnull" : "NULL");
    /* pixel checksum over the logical software-format planes (buffer filled
     * 0xAB); the hardware frame format has no CPU descriptor */
    {
        const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(sw_format);
        uint64_t sum = 0;
        int nb = desc ? desc->nb_components : 0;
        for (int p = 0; p < 4; p++) {
            int pw = f->width, ph = f->height;
            if (desc && (p == 1 || p == 2) && nb > p) {
                pw = AV_CEIL_RSHIFT(f->width, desc->log2_chroma_w);
                ph = AV_CEIL_RSHIFT(f->height, desc->log2_chroma_h);
            }
            if (!f->data[p])
                continue;
            for (int y = 0; y < ph; y++)
                for (int x = 0; x < pw; x++)
                    sum = sum * 131 + f->data[p][y * f->linesize[p] + x];
        }
        P("%s.pixsum=%" PRIu64, tag, sum);
    }
}

static void dump_ctx_state(const char *tag, const TestSrcVulkanContext *s)
{
    P("%s.initialized=%d", tag, s->initialized);
    P("%s.w=%d h=%d pw=%d ph=%d", tag, s->w, s->h, s->pw, s->ph);
    P("%s.color_rgba=%u,%u,%u,%u", tag, s->color_rgba[0], s->color_rgba[1],
      s->color_rgba[2], s->color_rgba[3]);
    P("%s.out_format_string=%s", tag,
      s->out_format_string ? s->out_format_string : "NULL");
    P("%s.out_range=%d", tag, s->out_range);
    P("%s.nb_frame=%u", tag, s->nb_frame);
    dump_q(tag, "time_base", s->time_base);
    dump_q(tag, "frame_rate", s->frame_rate);
    P("%s.pts=%" PRId64 " duration=%" PRId64, tag, s->pts, s->duration);
    dump_q(tag, "sar", s->sar);
    P("%s.draw_once=%d draw_once_reset=%d picref=%s", tag, s->draw_once,
      s->draw_once_reset, s->picref ? "nonnull" : "NULL");
    P("%s.vkctx.output_format=%d output_width=%d output_height=%d frames_ref=%s",
      tag, s->vkctx.output_format, s->vkctx.output_width, s->vkctx.output_height,
      s->vkctx.frames_ref ? "nonnull" : "NULL");
    P("%s.qf=%s", tag, s->qf ? "nonnull" : "NULL");
    if (s->qf)
        P("%s.qf.idx=%d num=%d flags=%u video_caps=%u", tag, s->qf->idx,
          s->qf->num, s->qf->flags, s->qf->video_caps);
    P("%s.e.pool_size=%d nb_reg_shd=%d", tag, s->e.pool_size, s->e.nb_reg_shd);
    P("%s.shd.name=%s precompiled=%d stage=%u lg=%u,%u,%u push_num=%d desc_sets=%d",
      tag, s->shd.name ? s->shd.name : "NULL", s->shd.precompiled, s->shd.stage,
      s->shd.lg_size[0], s->shd.lg_size[1], s->shd.lg_size[2],
      s->shd.push_consts_num, s->shd.nb_descriptor_sets);
    for (int i = 0; i < s->shd.push_consts_num && i < FF_VK_MAX_PUSH_CONSTS; i++)
        P("%s.shd.push[%d]=stage=%u off=%u size=%u", tag, i,
          s->shd.push_consts[i].stageFlags, s->shd.push_consts[i].offset,
          s->shd.push_consts[i].size);
    for (int i = 0; i < s->shd.nb_descriptor_sets && i < FF_VK_MAX_DESCRIPTOR_SETS; i++) {
        const FFVulkanDescriptorSet *ds = &s->shd.desc_set[i];
        P("%s.shd.desc[%d].nb_bindings=%d singular=%d", tag, i, ds->nb_bindings,
          ds->singular);
        for (int j = 0; j < ds->nb_bindings && j < FF_VK_MAX_DESCRIPTOR_BINDINGS; j++)
            P("%s.shd.desc[%d].binding[%d]=binding=%u type=%d count=%u stages=%u",
              tag, i, j, ds->binding[j].binding, ds->binding[j].descriptorType,
              ds->binding[j].descriptorCount, ds->binding[j].stageFlags);
    }
    dump_color_data(tag, &s->opts);
}

static void dump_outlink(const char *tag, AVFilterLink *l)
{
    P("%s.w=%d h=%d format=%d time_base=%d/%d sar=%d/%d frame_rate=%d/%d "
      "hw_frames_ctx=%s status_in=%d status_in_pts=%" PRId64,
      tag, l->w, l->h, l->format, l->time_base.num, l->time_base.den,
      l->sample_aspect_ratio.num, l->sample_aspect_ratio.den,
      ff_filter_link(l)->frame_rate.num, ff_filter_link(l)->frame_rate.den,
      ff_filter_link(l)->hw_frames_ctx ? "nonnull" : "NULL",
      ff_link_internal(l)->status_in, ff_link_internal(l)->status_in_pts);
}

/* ------------------------------------------------------------- sections */

static void dump_avfilter_meta(FILE *f)
{
    const FFFilter *fi = &ff_vsrc_color_vulkan;
    const AVFilter *p = &fi->p;
    fprintf(f, "META.name=%s\n", p->name);
    fprintf(f, "META.desc=%s\n", p->description ? p->description : "NULL");
    fprintf(f, "META.flags=%d\n", p->flags);
    fprintf(f, "META.priv_class=%s\n", p->priv_class ? "set" : "NULL");
    fprintf(f, "META.nb_inputs=%u nb_outputs=%u priv_size=%zu flags_internal=%d\n",
            fi->nb_inputs, fi->nb_outputs, fi->priv_size, fi->flags_internal);
    fprintf(f, "META.init=%s uninit=%s activate=%s preinit=%s\n",
            fi->init ? "set" : "NULL", fi->uninit ? "set" : "NULL",
            fi->activate ? "set" : "NULL", fi->preinit ? "set" : "NULL");
    for (int i = 0; p->inputs && p->inputs[i].name; i++)
        fprintf(f, "META.inpad[%d]=%s type=%d\n", i, p->inputs[i].name,
                p->inputs[i].type);
    for (int i = 0; p->outputs && p->outputs[i].name; i++)
        fprintf(f, "META.outpad[%d]=%s type=%d config_props=%s\n", i,
                p->outputs[i].name, p->outputs[i].type,
                p->outputs[i].config_props ? "set" : "NULL");
    if (p->priv_class) {
        const AVClass *c = p->priv_class;
        fprintf(f, "META.class.class_name=%s\n", c->class_name);
        fprintf(f, "META.class.version=%d category=%d\n", c->version, c->category);
        for (int i = 0; c->option && c->option[i].name; i++) {
            const AVOption *o = &c->option[i];
            fprintf(f, "META.opt[%d].name=%s\n", i, o->name);
            fprintf(f, "META.opt[%d].help=%s\n", i, o->help ? o->help : "NULL");
            fprintf(f, "META.opt[%d].type=%d offset=%zu flags=%d unit=%s\n",
                    i, o->type, o->offset, o->flags, o->unit ? o->unit : "NULL");
            fprintf(f, "META.opt[%d].min.bits=%016" PRIx64 " max.bits=%016" PRIx64 "\n",
                    i, f64_bits(o->min), f64_bits(o->max));
            /* default: the C table's union member per option (see vsrc_testsrc_vulkan.c) */
            if (o->type == AV_OPT_TYPE_STRING || o->type == AV_OPT_TYPE_IMAGE_SIZE ||
                o->type == AV_OPT_TYPE_VIDEO_RATE || o->type == AV_OPT_TYPE_COLOR)
                fprintf(f, "META.opt[%d].default.str=%s\n", i,
                        o->default_val.str ? o->default_val.str : "NULL");
            else if (o->type == AV_OPT_TYPE_RATIONAL)
                fprintf(f, "META.opt[%d].default.dbl.bits=%016" PRIx64 "\n", i,
                        f64_bits(o->default_val.dbl));
            else
                fprintf(f, "META.opt[%d].default.i64=%" PRId64 "\n", i,
                        o->default_val.i64);
        }
    }
}

static void test_meta(void)
{
    SEC("META");
    dump_avfilter_meta(stdout);
}

static void test_perm(void)
{
    SEC("PERM");
    for (int fmt = 0; fmt < AV_PIX_FMT_NB; fmt++) {
        for (int inv = 0; inv <= 1; inv++) {
            int lut[4] = { -1, -1, -1, -1 };
            ff_vk_set_perm(fmt, lut, inv);
            P("perm.fmt=%d inv=%d lut=%d,%d,%d,%d", fmt, inv, lut[0], lut[1],
              lut[2], lut[3]);
        }
    }
    /* named formats of interest */
    {
        const enum AVPixelFormat fmts[] = {
            AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24,
            AV_PIX_FMT_BGR24, AV_PIX_FMT_RGBA, AV_PIX_FMT_BGRA, AV_PIX_FMT_BGR0,
            AV_PIX_FMT_GBRP, AV_PIX_FMT_GBRP10, AV_PIX_FMT_GBRAP,
            AV_PIX_FMT_X2BGR10, AV_PIX_FMT_X2RGB10, AV_PIX_FMT_GRAY8,
            AV_PIX_FMT_NONE,
        };
        for (int i = 0; i < (int)(sizeof(fmts) / sizeof(fmts[0])); i++) {
            int lut[4] = { -1, -1, -1, -1 };
            ff_vk_set_perm(fmts[i], lut, 0);
            P("perm.named.fmt=%d name=%s lut=%d,%d,%d,%d", fmts[i],
              av_get_pix_fmt_name(fmts[i]), lut[0], lut[1], lut[2], lut[3]);
        }
    }
}

/* Build a color_vulkan graph (src -> fake sink), configured.  Returns 0 on
 * success and stores the contexts/links.  args may be NULL. */
typedef struct {
    AVFilterGraph *graph;
    AVFilterContext *src;
    AVFilterContext *snk;
    AVFilterLink *outlink;
} Graph;

static void graph_free(Graph *g);

static int graph_build(Graph *g, const char *args)
{
    int ret;
    memset(g, 0, sizeof(*g));
    g->graph = graph_alloc();
    g->src = avfilter_graph_alloc_filter(g->graph, &ff_vsrc_color_vulkan.p, "src");
    g->snk = avfilter_graph_alloc_filter(g->graph, &fake_filter.p, "snk");
    if (!g->src || !g->snk) {
        graph_free(g);
        return AVERROR(ENOMEM);
    }
    ret = avfilter_init_str(g->src, args);
    if (ret < 0) {
        graph_free(g);
        return ret;
    }
    ret = avfilter_init_str(g->snk, NULL);
    if (ret < 0) {
        graph_free(g);
        return ret;
    }
    ret = avfilter_link(g->src, 0, g->snk, 0);
    if (ret < 0) {
        graph_free(g);
        return ret;
    }
    g->outlink = g->src->outputs[0];
    g->outlink->format = AV_PIX_FMT_VULKAN;
    ret = config_links(g->snk);
    if (ret < 0) {
        graph_free(g);
        return ret;
    }
    return 0;
}

static void graph_free(Graph *g)
{
    if (g->src)
        avfilter_free(g->src);
    if (g->snk)
        avfilter_free(g->snk);
    if (g->graph)
        avfilter_graph_free(&g->graph);
    memset(g, 0, sizeof(*g));
}

static void test_config(void)
{
    static const char *const args[] = {
        NULL,
        "",
        "color=red",
        "color=#00ff0080",
        "color=0x11223344",
        "color=none",
        "size=64x48",
        "size=1920x1080",
        "size=0x0",
        "size=-1x48",
        "rate=30",
        "rate=30000/1001",
        "rate=0",
        "sar=4/3",
        "sar=1",
        "duration=1",
        "duration=500000",
        "duration=-1",
        "format=yuv444p",
        "format=rgb24",
        "format=gbrp10le",
        "format=gray",
        "format=rgba",
        "format=yuv420p10le",
        "format=invalid",
        "out_range=full",
        "out_range=limited",
        "out_range=mpeg",
        "out_range=tv",
        "out_range=pc",
        "out_range=jpeg",
        "out_range=1",
        "out_range=2",
        "out_range=3",
        "color=red:size=64x48:rate=30:format=yuv444p:out_range=limited",
        "color=blue:size=32x16:rate=25:sar=16/9:format=gbrp:out_range=full",
        "foo=bar",
        "red",
        "64x48",
        "size=64x48:size=32x32",
        "color=red:color=blue",
    };
    SEC("CONFIG");
    for (int i = 0; i < (int)(sizeof(args) / sizeof(args[0])); i++) {
        Graph g;
        int ret = graph_build(&g, args[i]);
        P("cfg[%d].args=%s ret=%d", i, args[i] ? args[i] : "NULL", ret);
        if (ret >= 0) {
            TestSrcVulkanContext *s = g.src->priv;
            dump_outlink("cfg.outlink", g.outlink);
            dump_ctx_state("cfg", s);
            log_dump("cfg");
        }
        graph_free(&g);
    }
}

/* Direct init_filter driver: build a bare context with a plain private
 * struct (no option system), call init_filter, dump the state. */
static void test_init(void)
{
    static const struct {
        const char *name;
        int fmt;
        int range;
        uint8_t rgba[4];
    } cases[] = {
        { "yuv444p-black-unspec", AV_PIX_FMT_YUV444P, AVCOL_RANGE_UNSPECIFIED, { 0, 0, 0, 255 } },
        { "yuv444p-red-unspec", AV_PIX_FMT_YUV444P, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "yuv444p-red-mpeg", AV_PIX_FMT_YUV444P, AVCOL_RANGE_MPEG, { 255, 0, 0, 255 } },
        { "yuv444p-red-jpeg", AV_PIX_FMT_YUV444P, AVCOL_RANGE_JPEG, { 255, 0, 0, 255 } },
        { "yuv444p-white-mpeg", AV_PIX_FMT_YUV444P, AVCOL_RANGE_MPEG, { 255, 255, 255, 255 } },
        { "yuv444p-green-mpeg", AV_PIX_FMT_YUV444P, AVCOL_RANGE_MPEG, { 0, 255, 0, 255 } },
        { "yuv444p-blue-mpeg", AV_PIX_FMT_YUV444P, AVCOL_RANGE_MPEG, { 0, 0, 255, 255 } },
        { "yuv444p-gray50-mpeg", AV_PIX_FMT_YUV444P, AVCOL_RANGE_MPEG, { 128, 128, 128, 255 } },
        { "yuv444p-alpha", AV_PIX_FMT_YUV444P, AVCOL_RANGE_UNSPECIFIED, { 1, 2, 3, 4 } },
        { "yuv420p-red-mpeg", AV_PIX_FMT_YUV420P, AVCOL_RANGE_MPEG, { 255, 0, 0, 255 } },
        { "yuv420p10le-red-mpeg", AV_PIX_FMT_YUV420P10LE, AVCOL_RANGE_MPEG, { 255, 0, 0, 255 } },
        { "yuv444p16le-red-mpeg", AV_PIX_FMT_YUV444P16LE, AVCOL_RANGE_MPEG, { 255, 0, 0, 255 } },
        { "rgb24-red", AV_PIX_FMT_RGB24, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "rgb24-white", AV_PIX_FMT_RGB24, AVCOL_RANGE_UNSPECIFIED, { 255, 255, 255, 255 } },
        { "bgr24-red", AV_PIX_FMT_BGR24, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "rgba-red", AV_PIX_FMT_RGBA, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "bgra-red", AV_PIX_FMT_BGRA, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "argb-red", AV_PIX_FMT_ARGB, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "abgr-red", AV_PIX_FMT_ABGR, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "bgr0-red", AV_PIX_FMT_BGR0, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "rgb0-red", AV_PIX_FMT_RGB0, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "gbrp-red", AV_PIX_FMT_GBRP, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "gbrp10le-red", AV_PIX_FMT_GBRP10LE, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "gbrp16le-red", AV_PIX_FMT_GBRP16LE, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "gbrap-red", AV_PIX_FMT_GBRAP, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "gray-red", AV_PIX_FMT_GRAY8, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "gray-alpha", AV_PIX_FMT_GRAY8, AVCOL_RANGE_UNSPECIFIED, { 10, 20, 30, 40 } },
        { "gray16le-red", AV_PIX_FMT_GRAY16LE, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "ya8-alpha", AV_PIX_FMT_YA8, AVCOL_RANGE_UNSPECIFIED, { 10, 20, 30, 40 } },
        { "rgb48le-red", AV_PIX_FMT_RGB48LE, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "rgba64le-red", AV_PIX_FMT_RGBA64LE, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "x2rgb10le-red", AV_PIX_FMT_X2RGB10LE, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "x2bgr10le-red", AV_PIX_FMT_X2BGR10LE, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "nv12-red", AV_PIX_FMT_NV12, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "p010le-red", AV_PIX_FMT_P010LE, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "yuvj444p-red", AV_PIX_FMT_YUVJ444P, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "pal8-red", AV_PIX_FMT_PAL8, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "monow-red", AV_PIX_FMT_MONOWHITE, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "rgb8-red", AV_PIX_FMT_RGB8, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
        { "bgr4-red", AV_PIX_FMT_BGR4, AVCOL_RANGE_UNSPECIFIED, { 255, 0, 0, 255 } },
    };
    SEC("INIT");
    for (int i = 0; i < (int)(sizeof(cases) / sizeof(cases[0])); i++) {
        TestSrcVulkanContext s;
        AVFilterContext ctx;
        memset(&s, 0, sizeof(s));
        memset(&ctx, 0, sizeof(ctx));
        s.vkctx.output_format = cases[i].fmt;
        s.color_rgba[0] = cases[i].rgba[0];
        s.color_rgba[1] = cases[i].rgba[1];
        s.color_rgba[2] = cases[i].rgba[2];
        s.color_rgba[3] = cases[i].rgba[3];
        s.out_range = cases[i].range;
        s.w = 64; s.h = 48;
        ctx.priv = &s;
        log_reset();
        int ret = init_filter(&ctx, TESTSRC_COLOR);
        P("init[%d].%s.fmt=%d range=%d ret=%d", i, cases[i].name, cases[i].fmt,
          cases[i].range, ret);
        dump_ctx_state("init", &s);
        log_dump("init");
    }
}

/* activate driver: the graph is built+configured, then activate is called
 * repeatedly with frame_wanted_out forced (the scheduler normally does). */
static void dump_frame_from_sink(Graph *g, const char *tag)
{
    AVFilterLink *inlink = g->snk->inputs[0];
    FFFrameQueue *fq = &ff_link_internal(inlink)->fifo;
    TestSrcVulkanContext *s = g->src->priv;
    /* ff_framequeue_take() asserts (av_assert1) a non-empty queue; the
     * --disable-debug build compiles the assert out, so guard explicitly. */
    if (ff_framequeue_queued_frames(fq) == 0) {
        P("%s=NULL", tag);
        return;
    }
    AVFrame *f = ff_framequeue_take(fq);
    dump_frame(tag, f, s->vkctx.output_format);
    av_frame_free(&f);
}

static void test_activate(void)
{
    SEC("ACTIVATE");

    /* A1: default color mode (draw_once=1), 5 frames at rate 60. */
    {
        Graph g;
        int ret = graph_build(&g, "size=64x48:rate=60");
        P("act.a1.build=%d", ret);
        if (ret < 0)
            return;
        TestSrcVulkanContext *s = g.src->priv;
        for (int i = 0; i < 5; i++) {
            ff_link_internal(g.outlink)->frame_wanted_out = 1;
            log_reset();
            ret = testsrc_vulkan_activate(g.src);
            P("act.a1[%d].ret=%d", i, ret);
            dump_frame_from_sink(&g, "act.a1.frame");
            P("act.a1[%d].pts=%" PRId64 " nb_frame=%u picref=%s", i, s->pts,
              s->nb_frame, s->picref ? "nonnull" : "NULL");
            log_dump("act.a1");
        }
        dump_outlink("act.a1.outlink", g.outlink);
        dump_ctx_state("act.a1", s);
        graph_free(&g);
    }

    /* A2: frame_wanted_out = 0 -> FFERROR_NOT_READY. */
    {
        Graph g;
        int ret = graph_build(&g, "size=64x48");
        TestSrcVulkanContext *s = g.src->priv;
        ff_link_internal(g.outlink)->frame_wanted_out = 0;
        ret = testsrc_vulkan_activate(g.src);
        P("act.a2.notready=%d", ret);
        P("act.a2.pts=%" PRId64 " nb_frame=%u", s->pts, s->nb_frame);
        graph_free(&g);
    }

    /* A3: duration EOF. rate=1000000, duration=3 -> EOF at pts 3. */
    {
        Graph g;
        int ret = graph_build(&g, "size=64x48:rate=1000000");
        TestSrcVulkanContext *s = g.src->priv;
        av_opt_set_int(g.src->priv, "duration", 3, 0);
        for (int i = 0; i < 6; i++) {
            ff_link_internal(g.outlink)->frame_wanted_out = 1;
            log_reset();
            ret = testsrc_vulkan_activate(g.src);
            P("act.a3[%d].ret=%d", i, ret);
            dump_frame_from_sink(&g, "act.a3.frame");
            P("act.a3[%d].pts=%" PRId64 " nb_frame=%u status_in=%d status_pts=%" PRId64,
              i, s->pts, s->nb_frame, ff_link_internal(g.outlink)->status_in,
              ff_link_internal(g.outlink)->status_in_pts);
            log_dump("act.a3");
        }
        graph_free(&g);
    }

    /* A4: draw_once_reset re-renders the cached picture. */
    {
        Graph g;
        int ret = graph_build(&g, "size=64x48:rate=60");
        TestSrcVulkanContext *s = g.src->priv;
        ff_link_internal(g.outlink)->frame_wanted_out = 1;
        ret = testsrc_vulkan_activate(g.src);
        P("act.a4.first=%d", ret);
        s->draw_once_reset = 1;
        ff_link_internal(g.outlink)->frame_wanted_out = 1;
        log_reset();
        ret = testsrc_vulkan_activate(g.src);
        P("act.a4.reset=%d", ret);
        dump_frame_from_sink(&g, "act.a4.frame");
        log_dump("act.a4");
        graph_free(&g);
    }

    /* A5: draw_once=0 (only reachable by overriding the mode; the public
     * color_vulkan mode always sets draw_once=1) renders every frame. */
    {
        Graph g;
        int ret = graph_build(&g, "size=64x48:rate=60");
        TestSrcVulkanContext *s = g.src->priv;
        /* force init first */
        ff_link_internal(g.outlink)->frame_wanted_out = 1;
        ret = testsrc_vulkan_activate(g.src);
        P("act.a5.init=%d", ret);
        dump_frame_from_sink(&g, "act.a5.frame0");
        s->draw_once = 0;
        for (int i = 1; i <= 3; i++) {
            ff_link_internal(g.outlink)->frame_wanted_out = 1;
            log_reset();
            ret = testsrc_vulkan_activate(g.src);
            P("act.a5[%d].ret=%d", i, ret);
            dump_frame_from_sink(&g, "act.a5.frame");
            P("act.a5[%d].pts=%" PRId64 " nb_frame=%u picref=%s", i, s->pts,
              s->nb_frame, s->picref ? "nonnull" : "NULL");
            log_dump("act.a5");
        }
        graph_free(&g);
    }

    /* A6: duration=-1 (default) never EOFs; duration=0 EOFs immediately. */
    {
        Graph g;
        int ret = graph_build(&g, "size=64x48:rate=25");
        TestSrcVulkanContext *s = g.src->priv;
        av_opt_set_int(g.src->priv, "duration", 0, 0);
        ff_link_internal(g.outlink)->frame_wanted_out = 1;
        ret = testsrc_vulkan_activate(g.src);
        P("act.a6.dur0.ret=%d", ret);
        P("act.a6.dur0.pts=%" PRId64 " status_in=%d status_pts=%" PRId64,
          s->pts, ff_link_internal(g.outlink)->status_in,
          ff_link_internal(g.outlink)->status_in_pts);
        dump_frame_from_sink(&g, "act.a6.frame");
        graph_free(&g);
    }

    /* A7: negative duration (default -1, applied by av_opt_set_defaults;
     * the string "duration=-1" is rejected by the DURATION range check) ->
     * no EOF, 3 frames. */
    {
        Graph g;
        int ret = graph_build(&g, "size=64x48:rate=25");
        TestSrcVulkanContext *s = g.src->priv;
        if (ret < 0)
            return;
        for (int i = 0; i < 3; i++) {
            ff_link_internal(g.outlink)->frame_wanted_out = 1;
            ret = testsrc_vulkan_activate(g.src);
            P("act.a7[%d].ret=%d", i, ret);
            dump_frame_from_sink(&g, "act.a7.frame");
        }
        P("act.a7.pts=%" PRId64 " nb_frame=%u", s->pts, s->nb_frame);
        graph_free(&g);
    }
}

static void test_uninit(void)
{
    SEC("UNINIT");
    Graph g;
    int ret = graph_build(&g, "size=64x48:rate=60");
    TestSrcVulkanContext *s = g.src->priv;
    /* render one frame so picref is allocated */
    ff_link_internal(g.outlink)->frame_wanted_out = 1;
    ret = testsrc_vulkan_activate(g.src);
    P("uninit.activate=%d", ret);
    dump_frame_from_sink(&g, "uninit.frame");
    P("uninit.before.picref=%s initialized=%d frames_ref=%s",
      s->picref ? "nonnull" : "NULL", s->initialized,
      s->vkctx.frames_ref ? "nonnull" : "NULL");
    log_reset();
    testsrc_vulkan_uninit(g.src);
    P("uninit.after.picref=%s initialized=%d frames_ref=%s e.pool_size=%d "
      "shd.push_num=%d vkctx.output_format=%d",
      s->picref ? "nonnull" : "NULL", s->initialized,
      s->vkctx.frames_ref ? "nonnull" : "NULL", s->e.pool_size,
      s->shd.push_consts_num, s->vkctx.output_format);
    log_dump("uninit");
    graph_free(&g);
}

int main(void)
{
    av_log_set_callback(log_cb);
    av_log_set_level(AV_LOG_DEBUG);
    test_meta();
    test_perm();
    test_config();
    test_init();
    test_activate();
    test_uninit();
    P("DONE");
    return 0;
}
