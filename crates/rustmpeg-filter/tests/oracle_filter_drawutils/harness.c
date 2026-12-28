/*
 * Oracle harness for libavfilter/drawutils.c (FFmpeg release/9.1).
 *
 * The verbatim upstream drawutils.c (downloaded from
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/drawutils.c)
 * is compiled together with this harness against the FFmpeg 9.1 static
 * libavutil/libavfilter installed in /home/vscode/ffmpeg9-inst.
 *
 * Build (from this directory; the binary is kept out of the source tree):
 *   mkdir -p /tmp/opencode/drawutils
 *   gcc -O2 -fwrapv -ffp-contract=off -DHAVE_BIGENDIAN=0 \
 *       -I/home/vscode/ffmpeg9-inst/include \
 *       -I/home/vscode/ffmpeg9-inst/include/libavfilter -I. \
 *       -o /tmp/opencode/drawutils/harness harness.c drawutils.c \
 *       -L/home/vscode/ffmpeg9-inst/lib -lavfilter -lavutil -lm -lz -latomic -pthread
 *
 * Run and regenerate the fixture (the fixture is the hex of the text):
 *   /tmp/opencode/drawutils/harness > /tmp/opencode/drawutils/oracle.txt
 *   python3 -c 'import sys; sys.stdout.write(open("/tmp/opencode/drawutils/oracle.txt","rb").read().hex()+"\n")' \
 *       > ../fixtures/oracle_filter_drawutils.hex
 *
 * Output format (one case per three lines):
 *   CASE <kind> <name>
 *   IN <hex of the exact bytes the Rust side reconstructs as input>
 *   OUT <hex of the exact bytes the Rust side must produce>
 *
 * All multi-byte integers and f64 are native (little-endian x86-64).
 *
 * Common "draw spec" (20 bytes, used by most kinds):
 *   i32 format, i32 csp, i32 range, i32 alpha, u32 flags
 *
 * Kinds and wire formats:
 *   rgbamap        in: i32 fmt                       out: i32 ret, u8 map[4]
 *   ayuvmap        in: i32 fmt                       out: i32 ret, u8 map[4]
 *   rgbamap_abort  in: i32 fmt                       out: (empty; C aborts via av_assert0)
 *   ayuvmap_abort  in: i32 fmt                       out: (empty)
 *   init           in: draw spec                     out: i32 ret, then if ret >= 0:
 *   initlink       in: draw spec (via AVFilterLink)       i32 format, u32 nb_planes,
 *                                                       i32 pixelstep[4], u8 hsub[4],
 *                                                       u8 vsub[4], u8 hsub_max,
 *                                                       u8 vsub_max, i32 range,
 *                                                       u32 flags, i32 csp, i32 alpha,
 *                                                       f64 rgb2yuv[9]
 *   color          in: draw spec, u8 rgba[4]         out: i32 ret, then if ret >= 0
 *                                                       u8 color[68] (rgba[4] + comp[4][16])
 *   copyrect       in: draw spec, i32 dst_x,dst_y,src_x,src_y,w,h,
 *                  i32 src_ls[4], i32 dst_ls[4], u32 nb_planes,
 *                  per plane { u32 src_len, src bytes, u32 dst_len, dst bytes }
 *                                               out: i32 ret, per plane { u32 dst_len, dst bytes }
 *   fillrect       in: draw spec, u8 rgba[4], i32 dst_x,dst_y,w,h,
 *                  i32 dst_ls[4], u32 nb_planes,
 *                  per plane { u32 dst_len, dst bytes }
 *                                               out: i32 ret, per plane { u32 dst_len, dst bytes }
 *   blendrect      in: draw spec, u8 rgba[4], i32 dst_w,dst_h,x0,y0,w,h,
 *                  i32 dst_ls[4], u32 nb_planes,
 *                  per plane { u32 dst_len, dst bytes }
 *                                               out: i32 ret, per plane { u32 dst_len, dst bytes }
 *   blendmask      in: draw spec, u8 rgba[4], i32 dst_w,dst_h,
 *                  mask_w,mask_h,l2depth, u32 endianness, i32 x0,y0,
 *                  i32 dst_ls[4], u32 nb_planes, u32 mask_len, mask bytes,
 *                  per plane { u32 dst_len, dst bytes }, i32 mask_ls
 *                                               out: i32 ret, per plane { u32 dst_len, dst bytes }
 *   roundsub       in: draw spec, i32 sub_dir,round_dir,value
 *                                               out: i32 ret, i32 result
 *   supported      in: u32 flags                   out: u32 count, i32 fmts[count]
 *
 * The map kinds run the C call in a forked child: av_assert0() aborts
 * (SIGABRT) for formats whose component map violates the invariants
 * (e.g. yuyv422, gray, rgb565), which is real upstream behaviour.  Those
 * cases are emitted with the *_abort kind and an empty OUT; the Rust test
 * asserts the port panics (av_assert0 -> panic!).
 */

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/wait.h>

#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
#include <libavutil/pixdesc.h>
#include <libavutil/csp.h>
#include <libavutil/mem.h>

#include "drawutils.h"
#include "formats.h"
#include "avfilter.h"

/* ------------------------------------------------------------------ output */

static void print_hex(const uint8_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
        printf("%02x", p[i]);
}

static void emit(const char *kind, const char *name,
                 const void *in, size_t in_len,
                 const void *out, size_t out_len)
{
    printf("CASE %s %s\nIN ", kind, name);
    print_hex((const uint8_t *)in, in_len);
    printf("\nOUT ");
    print_hex((const uint8_t *)out, out_len);
    printf("\n");
}

/* ------------------------------------------------------------- deterministic RNG */

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static uint64_t rng_next(void)
{
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_fill(uint8_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
        p[i] = (uint8_t)rng_next();
}

/* ------------------------------------------------------------- byte buffer */

struct buf {
    uint8_t *p;
    size_t len, cap;
};

static void buf_init(struct buf *b) { b->p = NULL; b->len = b->cap = 0; }

static void buf_free(struct buf *b) { free(b->p); b->p = NULL; b->len = b->cap = 0; }

static void buf_reserve(struct buf *b, size_t extra)
{
    if (b->len + extra > b->cap) {
        size_t cap = b->cap ? b->cap * 2 : 256;
        while (cap < b->len + extra)
            cap *= 2;
        b->p = realloc(b->p, cap);
        b->cap = cap;
    }
}

static void buf_u8(struct buf *b, uint8_t v)  { buf_reserve(b, 1); b->p[b->len++] = v; }
static void buf_u32(struct buf *b, uint32_t v){ buf_reserve(b, 4); memcpy(b->p + b->len, &v, 4); b->len += 4; }
static void buf_i32(struct buf *b, int32_t v) { buf_u32(b, (uint32_t)v); }
static void buf_f64(struct buf *b, double v)  { buf_reserve(b, 8); memcpy(b->p + b->len, &v, 8); b->len += 8; }

static void buf_bytes(struct buf *b, const void *p, size_t n)
{
    buf_reserve(b, n);
    memcpy(b->p + b->len, p, n);
    b->len += n;
}

/* ------------------------------------------------------------- draw spec */

static void emit_draw_spec(struct buf *b, int format, int csp, int range,
                           int alpha, unsigned flags)
{
    buf_i32(b, format);
    buf_i32(b, csp);
    buf_i32(b, range);
    buf_i32(b, alpha);
    buf_u32(b, flags);
}

/* A plane buffer: len bytes, linesize ls. */
struct plane {
    uint8_t *data;
    size_t len;
    int ls;
};

static void plane_init(struct plane *p, int ls, int rows)
{
    p->ls = ls;
    p->len = (size_t)ls * (size_t)rows + 32;
    p->data = malloc(p->len);
    rng_fill(p->data, p->len);
}

static void plane_free(struct plane *p) { free(p->data); p->data = NULL; p->len = 0; }

static void emit_plane_in(struct buf *b, const struct plane *p)
{
    buf_u32(b, (uint32_t)p->len);
    buf_bytes(b, p->data, p->len);
}

static void emit_plane_out(struct buf *b, const struct plane *p)
{
    buf_u32(b, (uint32_t)p->len);
    buf_bytes(b, p->data, p->len);
}

/* ------------------------------------------------------------- map cases */

static void case_map(const char *kind, const char *abort_kind, int fmt, int which)
{
    struct buf in, out;
    buf_init(&in);
    buf_init(&out);
    buf_i32(&in, fmt);

    int pfd[2];
    if (pipe(pfd)) { perror("pipe"); exit(1); }
    pid_t pid = fork();
    if (pid == 0) {
        close(pfd[0]);
        uint8_t map[4] = { 0xAA, 0xBB, 0xCC, 0xDD };
        int r = which ? ff_fill_ayuv_map(map, fmt) : ff_fill_rgba_map(map, fmt);
        uint8_t tmp[8];
        memcpy(tmp, &r, 4);
        memcpy(tmp + 4, map, 4);
        ssize_t ignored = write(pfd[1], tmp, 8);
        (void)ignored;
        _exit(0);
    }
    close(pfd[1]);
    uint8_t tmp[8] = { 0 };
    size_t got = 0;
    while (got < 8) {
        ssize_t n = read(pfd[0], tmp + got, 8 - got);
        if (n <= 0)
            break;
        got += (size_t)n;
    }
    int st = 0;
    waitpid(pid, &st, 0);
    close(pfd[0]);

    char name[64];
    snprintf(name, sizeof(name), "fmt%d", fmt);
    if (WIFSIGNALED(st)) {
        emit(abort_kind, name, in.p, in.len, NULL, 0);
    } else {
        buf_bytes(&out, tmp, 8);
        emit(kind, name, in.p, in.len, out.p, out.len);
    }
    buf_free(&in);
    buf_free(&out);
}

/* ------------------------------------------------------------- init cases */

static void case_init(const char *kind, int format, int csp, int range,
                      int alpha, unsigned flags)
{
    struct buf in, out;
    buf_init(&in);
    buf_init(&out);
    emit_draw_spec(&in, format, csp, range, alpha, flags);

    FFDrawContext draw;
    int ret;
    if (strcmp(kind, "initlink") == 0) {
        AVFilterLink link;
        memset(&link, 0, sizeof(link));
        link.format     = format;
        link.colorspace = csp;
        link.color_range = range;
        link.alpha_mode = alpha;
        ret = ff_draw_init_from_link(&draw, &link, flags);
    } else {
        ret = ff_draw_init2(&draw, format, csp, range, alpha, flags);
    }
    buf_i32(&out, ret);
    if (ret >= 0) {
        buf_i32(&out, draw.format);
        buf_u32(&out, draw.nb_planes);
        for (int i = 0; i < 4; i++) buf_i32(&out, draw.pixelstep[i]);
        for (int i = 0; i < 4; i++) buf_u8(&out, draw.hsub[i]);
        for (int i = 0; i < 4; i++) buf_u8(&out, draw.vsub[i]);
        buf_u8(&out, draw.hsub_max);
        buf_u8(&out, draw.vsub_max);
        buf_i32(&out, draw.range);
        buf_u32(&out, draw.flags);
        buf_i32(&out, draw.csp);
        buf_i32(&out, draw.alpha);
        for (int i = 0; i < 9; i++) buf_f64(&out, draw.rgb2yuv[i / 3][i % 3]);
    }
    char name[64];
    snprintf(name, sizeof(name), "fmt%d_csp%d_rng%d_a%d_f%u", format, csp, range, alpha, flags);
    emit(kind, name, in.p, in.len, out.p, out.len);
    buf_free(&in);
    buf_free(&out);
}

/* ------------------------------------------------------------- color cases */

static void case_color(int format, int csp, int range, int alpha,
                       unsigned flags, const uint8_t rgba[4])
{
    struct buf in, out;
    buf_init(&in);
    buf_init(&out);
    emit_draw_spec(&in, format, csp, range, alpha, flags);
    buf_bytes(&in, rgba, 4);

    FFDrawContext draw;
    int ret = ff_draw_init2(&draw, format, csp, range, alpha, flags);
    buf_i32(&out, ret);
    if (ret >= 0) {
        FFDrawColor color;
        uint8_t tmp[68];
        ff_draw_color(&draw, &color, rgba);
        memcpy(tmp, color.rgba, 4);
        for (int p = 0; p < 4; p++)
            for (int i = 0; i < 16; i++)
                tmp[4 + p * 16 + i] = color.comp[p].u8[i];
        buf_bytes(&out, tmp, 68);
    }
    char name[64];
    snprintf(name, sizeof(name), "fmt%d_csp%d_rng%d_a%d_f%u_%02x%02x%02x%02x",
             format, csp, range, alpha, flags, rgba[0], rgba[1], rgba[2], rgba[3]);
    emit("color", name, in.p, in.len, out.p, out.len);
    buf_free(&in);
    buf_free(&out);
}

/* ------------------------------------------------------------- geometry */

/* linesize for plane p of an image of width w (generous padding). */
static int plane_ls(const FFDrawContext *draw, int p, int w)
{
    int hsub = draw->hsub[p];
    int ps = draw->pixelstep[p];
    return (((w + (1 << hsub) - 1) >> hsub) * (ps > 0 ? ps : 1)) + 8 + (int)(rng_next() % 8);
}

static void case_copyrect(int format, int csp, int range, int alpha, unsigned flags,
                          int dst_x, int dst_y, int src_x, int src_y, int w, int h)
{
    FFDrawContext draw;
    int ret = ff_draw_init2(&draw, format, csp, range, alpha, flags);
    if (ret < 0)
        return;

    struct buf in, out;
    buf_init(&in);
    buf_init(&out);
    emit_draw_spec(&in, format, csp, range, alpha, flags);
    buf_i32(&in, dst_x); buf_i32(&in, dst_y);
    buf_i32(&in, src_x); buf_i32(&in, src_y);
    buf_i32(&in, w); buf_i32(&in, h);

    int src_ls[4] = { 0 }, dst_ls[4] = { 0 };
    int nb = (int)draw.nb_planes;
    int max_y = src_y > dst_y ? src_y : dst_y;
    for (int p = 0; p < 4; p++) {
        src_ls[p]  = plane_ls(&draw, p, w + src_x);
        dst_ls[p]  = plane_ls(&draw, p, w + dst_x);
    }
    for (int i = 0; i < 4; i++) buf_i32(&in, src_ls[i]);
    for (int i = 0; i < 4; i++) buf_i32(&in, dst_ls[i]);
    buf_u32(&in, (uint32_t)nb);

    struct plane src[4], dst[4];
    for (int p = 0; p < nb; p++) {
        int vsub = draw.vsub[p];
        int rows = ((max_y + h + (1 << vsub) - 1) >> vsub) + 1;
        plane_init(&src[p], src_ls[p], rows);
        plane_init(&dst[p], dst_ls[p], rows);
        emit_plane_in(&in, &src[p]);
        emit_plane_in(&in, &dst[p]);
    }

    uint8_t *src_p[4], *dst_p[4];
    for (int p = 0; p < 4; p++) { src_p[p] = p < nb ? src[p].data : NULL; dst_p[p] = p < nb ? dst[p].data : NULL; }
    ff_copy_rectangle2(&draw, dst_p, dst_ls, src_p, src_ls, dst_x, dst_y, src_x, src_y, w, h);

    buf_i32(&out, ret);
    for (int p = 0; p < nb; p++)
        emit_plane_out(&out, &dst[p]);

    char name[64];
    snprintf(name, sizeof(name), "fmt%d_%dx%d_at%d,%d_from%d,%d", format, w, h, dst_x, dst_y, src_x, src_y);
    emit("copyrect", name, in.p, in.len, out.p, out.len);

    for (int p = 0; p < nb; p++) { plane_free(&src[p]); plane_free(&dst[p]); }
    buf_free(&in);
    buf_free(&out);
}

static void case_fillrect(int format, int csp, int range, int alpha, unsigned flags,
                          const uint8_t rgba[4], int dst_x, int dst_y, int w, int h)
{
    FFDrawContext draw;
    int ret = ff_draw_init2(&draw, format, csp, range, alpha, flags);
    if (ret < 0)
        return;

    struct buf in, out;
    buf_init(&in);
    buf_init(&out);
    emit_draw_spec(&in, format, csp, range, alpha, flags);
    buf_bytes(&in, rgba, 4);
    buf_i32(&in, dst_x); buf_i32(&in, dst_y);
    buf_i32(&in, w); buf_i32(&in, h);

    int dst_ls[4] = { 0 };
    int nb = (int)draw.nb_planes;
    for (int p = 0; p < 4; p++)
        dst_ls[p] = plane_ls(&draw, p, w + dst_x);
    for (int i = 0; i < 4; i++) buf_i32(&in, dst_ls[i]);
    buf_u32(&in, (uint32_t)nb);

    struct plane dst[4];
    for (int p = 0; p < nb; p++) {
        int vsub = draw.vsub[p];
        int rows = ((dst_y + h + (1 << vsub) - 1) >> vsub) + 1;
        plane_init(&dst[p], dst_ls[p], rows);
        emit_plane_in(&in, &dst[p]);
    }

    FFDrawColor color;
    ff_draw_color(&draw, &color, rgba);
    uint8_t *dst_p[4];
    for (int p = 0; p < 4; p++) dst_p[p] = p < nb ? dst[p].data : NULL;
    ff_fill_rectangle(&draw, &color, dst_p, dst_ls, dst_x, dst_y, w, h);

    buf_i32(&out, ret);
    for (int p = 0; p < nb; p++)
        emit_plane_out(&out, &dst[p]);

    char name[64];
    snprintf(name, sizeof(name), "fmt%d_%dx%d_at%d,%d_%02x%02x%02x%02x",
             format, w, h, dst_x, dst_y, rgba[0], rgba[1], rgba[2], rgba[3]);
    emit("fillrect", name, in.p, in.len, out.p, out.len);

    for (int p = 0; p < nb; p++) plane_free(&dst[p]);
    buf_free(&in);
    buf_free(&out);
}

static void case_blendrect(int format, int csp, int range, int alpha, unsigned flags,
                           const uint8_t rgba[4], int dst_w, int dst_h,
                           int x0, int y0, int w, int h)
{
    FFDrawContext draw;
    int ret = ff_draw_init2(&draw, format, csp, range, alpha, flags);
    if (ret < 0)
        return;

    struct buf in, out;
    buf_init(&in);
    buf_init(&out);
    emit_draw_spec(&in, format, csp, range, alpha, flags);
    buf_bytes(&in, rgba, 4);
    buf_i32(&in, dst_w); buf_i32(&in, dst_h);
    buf_i32(&in, x0); buf_i32(&in, y0);
    buf_i32(&in, w); buf_i32(&in, h);

    int dst_ls[4] = { 0 };
    int nb = (int)draw.nb_planes;
    for (int p = 0; p < 4; p++)
        dst_ls[p] = plane_ls(&draw, p, dst_w);
    for (int i = 0; i < 4; i++) buf_i32(&in, dst_ls[i]);
    buf_u32(&in, (uint32_t)nb);

    struct plane dst[4];
    for (int p = 0; p < nb; p++) {
        int vsub = draw.vsub[p];
        int rows = ((y0 + h + (1 << vsub) - 1) >> vsub) + 1;
        if (rows < 4) rows = 4;
        plane_init(&dst[p], dst_ls[p], rows);
        emit_plane_in(&in, &dst[p]);
    }

    FFDrawColor color;
    ff_draw_color(&draw, &color, rgba);
    uint8_t *dst_p[4];
    for (int p = 0; p < 4; p++) dst_p[p] = p < nb ? dst[p].data : NULL;
    ff_blend_rectangle(&draw, &color, dst_p, dst_ls, dst_w, dst_h, x0, y0, w, h);

    buf_i32(&out, ret);
    for (int p = 0; p < nb; p++)
        emit_plane_out(&out, &dst[p]);

    char name[64];
    snprintf(name, sizeof(name), "fmt%d_%dx%d_%d,%d_%dx%d_%02x%02x%02x%02x",
             format, dst_w, dst_h, x0, y0, w, h, rgba[0], rgba[1], rgba[2], rgba[3]);
    emit("blendrect", name, in.p, in.len, out.p, out.len);

    for (int p = 0; p < nb; p++) plane_free(&dst[p]);
    buf_free(&in);
    buf_free(&out);
}

static void case_blendmask(int format, int csp, int range, int alpha, unsigned flags,
                           const uint8_t rgba[4], int dst_w, int dst_h,
                           int mask_w, int mask_h, int l2depth, unsigned endianness,
                           int x0, int y0)
{
    FFDrawContext draw;
    int ret = ff_draw_init2(&draw, format, csp, range, alpha, flags);
    if (ret < 0)
        return;

    struct buf in, out;
    buf_init(&in);
    buf_init(&out);
    emit_draw_spec(&in, format, csp, range, alpha, flags);
    buf_bytes(&in, rgba, 4);
    buf_i32(&in, dst_w); buf_i32(&in, dst_h);
    buf_i32(&in, mask_w); buf_i32(&in, mask_h);
    buf_i32(&in, l2depth);
    buf_u32(&in, endianness);
    buf_i32(&in, x0); buf_i32(&in, y0);

    int dst_ls[4] = { 0 };
    int nb = (int)draw.nb_planes;
    for (int p = 0; p < 4; p++)
        dst_ls[p] = plane_ls(&draw, p, dst_w);
    for (int i = 0; i < 4; i++) buf_i32(&in, dst_ls[i]);
    buf_u32(&in, (uint32_t)nb);

    /* mask: generous linesize, rows cover ym0 + mask_h */
    int mask_ls = mask_w + 8 + (int)(rng_next() % 8);
    int ym0 = y0 < 0 ? -y0 : 0;
    int mask_rows = ym0 + mask_h + 1;
    struct plane mask;
    plane_init(&mask, mask_ls, mask_rows);
    emit_plane_in(&in, &mask);

    struct plane dst[4];
    for (int p = 0; p < nb; p++) {
        int vsub = draw.vsub[p];
        int rows = ((y0 + mask_h + (1 << vsub) - 1) >> vsub) + 1;
        if (rows < 4) rows = 4;
        plane_init(&dst[p], dst_ls[p], rows);
        emit_plane_in(&in, &dst[p]);
    }
    /* mask linesize last (keeps the RNG call order stable) */
    buf_i32(&in, mask_ls);

    FFDrawColor color;
    ff_draw_color(&draw, &color, rgba);
    uint8_t *dst_p[4];
    for (int p = 0; p < 4; p++) dst_p[p] = p < nb ? dst[p].data : NULL;
    ff_blend_mask(&draw, &color, dst_p, dst_ls, dst_w, dst_h,
                  mask.data, mask_ls, mask_w, mask_h, l2depth, endianness, x0, y0);

    buf_i32(&out, ret);
    for (int p = 0; p < nb; p++)
        emit_plane_out(&out, &dst[p]);

    char name[64];
    snprintf(name, sizeof(name), "fmt%d_%dx%d_%dx%d_l2d%d_e%u_%d,%d_%02x%02x%02x%02x",
             format, dst_w, dst_h, mask_w, mask_h, l2depth, endianness, x0, y0,
             rgba[0], rgba[1], rgba[2], rgba[3]);
    emit("blendmask", name, in.p, in.len, out.p, out.len);

    plane_free(&mask);
    for (int p = 0; p < nb; p++) plane_free(&dst[p]);
    buf_free(&in);
    buf_free(&out);
}

/* ------------------------------------------------------------- roundsub */

static void case_roundsub(int format, int csp, int range, int alpha, unsigned flags,
                          int sub_dir, int round_dir, int value)
{
    struct buf in, out;
    buf_init(&in);
    buf_init(&out);
    emit_draw_spec(&in, format, csp, range, alpha, flags);
    buf_i32(&in, sub_dir); buf_i32(&in, round_dir); buf_i32(&in, value);

    FFDrawContext draw;
    int ret = ff_draw_init2(&draw, format, csp, range, alpha, flags);
    buf_i32(&out, ret);
    if (ret >= 0) {
        int r = ff_draw_round_to_sub(&draw, sub_dir, round_dir, value);
        buf_i32(&out, r);
    }
    char name[64];
    snprintf(name, sizeof(name), "fmt%d_s%d_r%d_v%d", format, sub_dir, round_dir, value);
    emit("roundsub", name, in.p, in.len, out.p, out.len);
    buf_free(&in);
    buf_free(&out);
}

/* ------------------------------------------------------------- supported */

static void case_supported(unsigned flags)
{
    struct buf in, out;
    buf_init(&in);
    buf_init(&out);
    buf_u32(&in, flags);
    AVFilterFormats *fmts = ff_draw_supported_pixel_formats(flags);
    buf_u32(&out, fmts ? fmts->nb_formats : 0);
    if (fmts)
        for (unsigned i = 0; i < fmts->nb_formats; i++)
            buf_i32(&out, fmts->formats[i]);
    /* ff_add_format allocates; free the list the same way formats.c does */
    if (fmts) {
        av_free(fmts->formats);
        av_free(fmts);
    }
    char name[32];
    snprintf(name, sizeof(name), "f%u", flags);
    emit("supported", name, in.p, in.len, out.p, out.len);
    buf_free(&in);
    buf_free(&out);
}

/* ------------------------------------------------------------- main */

#define FMT_YUV420P 0
#define FMT_YUYV422 1
#define FMT_RGB24 2
#define FMT_BGR24 3
#define FMT_YUV422P 4
#define FMT_YUV444P 5
#define FMT_YUV410P 6
#define FMT_YUV411P 7
#define FMT_GRAY8 8
#define FMT_MONOWHITE 9
#define FMT_PAL8 11
#define FMT_YUVJ420P 12
#define FMT_YUVJ422P 13
#define FMT_YUVJ444P 14
#define FMT_UYVY422 15
#define FMT_BGR8 17
#define FMT_RGB565LE 37
#define FMT_RGB555LE 39
#define FMT_YUV440P 31
#define FMT_YUVA420P 33
#define FMT_RGB48LE 35
#define FMT_YUV420P16LE 45
#define FMT_YUV422P16LE 47
#define FMT_YUV444P16LE 49
#define FMT_GBRP 71
#define FMT_YUVA422P 78
#define FMT_YUVA444P 79
#define FMT_GBRAP 111
#define FMT_GBRP16LE 77
#define FMT_NV12 23
#define FMT_NV21 24
#define FMT_NV16 101
#define FMT_P010LE 158
#define FMT_Y210LE 192
#define FMT_YA8 56
#define FMT_YA16LE 110
#define FMT_RGBA 26
#define FMT_BGRA 28
#define FMT_ARGB 25
#define FMT_ABGR 27
#define FMT_RGBA64LE 105
#define FMT_RGB444LE 52
#define FMT_BGR565LE 41
#define FMT_BGR444LE 54
#define FMT_GRAY16LE 30
#define FMT_YUV420P10LE 62
#define FMT_YUV422P10LE 64
#define FMT_YUV444P10LE 68
#define FMT_GBRP10LE 75
#define FMT_GBRAP10LE 163
#define FMT_XYZ12LE 99
#define FMT_VAAPI 44
#define FMT_BGR4 21
#define FMT_YUVJ411P 138
#define FMT_YUVJ440P 32

int main(void)
{
    /* ---- map cases: every descriptor, both directions ---- */
    for (int f = 0; f < AV_PIX_FMT_NB; f++) {
        if (!av_pix_fmt_desc_get(f))
            continue;
        case_map("rgbamap", "rgbamap_abort", f, 0);
        case_map("ayuvmap", "ayuvmap_abort", f, 1);
    }

    /* ---- init: every descriptor with defaults ---- */
    for (int f = 0; f < AV_PIX_FMT_NB; f++) {
        if (!av_pix_fmt_desc_get(f))
            continue;
        case_init("init", f, 2 /*UNSPECIFIED*/, 0 /*UNSPECIFIED*/, 0 /*UNSPECIFIED*/, 0);
    }

    /* ---- init: csp / range / alpha / flags matrix on interesting formats ---- */
    {
        const int fmts[] = { FMT_YUV420P, FMT_RGB24, FMT_YUV420P10LE, FMT_GRAY16LE,
                             FMT_YUVA420P, FMT_PAL8, FMT_MONOWHITE, FMT_VAAPI,
                             FMT_XYZ12LE, FMT_BGR4, FMT_YUYV422, FMT_GBRP, FMT_YUVJ420P };
        const int csps[] = { 2 /*UNSPEC*/, 0 /*RGB*/, 1 /*BT709*/, 6 /*SMPTE170M*/,
                             9 /*BT2020_NCL*/, 8 /*YCGCO*/, 14 /*ICTCP*/, 18 /*NB*/,
                             100, -1 };
        const int ranges[] = { 0 /*UNSPEC*/, 1 /*MPEG*/, 2 /*JPEG*/, 3, -1 };
        for (unsigned fi = 0; fi < sizeof(fmts) / sizeof(fmts[0]); fi++)
            for (unsigned ci = 0; ci < sizeof(csps) / sizeof(csps[0]); ci++)
                for (unsigned ri = 0; ri < sizeof(ranges) / sizeof(ranges[0]); ri++)
                    case_init("init", fmts[fi], csps[ci], ranges[ri], 0, 0);
        for (int a = 0; a <= 3; a++)
            for (unsigned fl = 0; fl <= 2; fl++)
                case_init("init", FMT_YUV420P, 2, 0, a, fl);
        /* init_from_link */
        for (unsigned fi = 0; fi < 3; fi++) {
            const int lf[] = { FMT_YUV420P, FMT_RGB24, FMT_GRAY16LE };
            for (unsigned ci = 0; ci < 4; ci++) {
                const int lc[] = { 2, 0, 1, 9 };
                for (unsigned ri = 0; ri < 3; ri++) {
                    const int lr[] = { 0, 1, 2 };
                    case_init("initlink", lf[fi], lc[ci], lr[ri], 0, 0);
                }
            }
        }
    }

    /* ---- color ---- */
    {
        const int fmts[] = { FMT_YUV420P, FMT_YUV422P, FMT_YUV444P, FMT_YUVJ420P,
                             FMT_YUV440P, FMT_YUV411P, FMT_YUV410P, FMT_NV12, FMT_NV21,
                             FMT_NV16, FMT_P010LE, FMT_Y210LE,
                             FMT_RGB24, FMT_BGR24, FMT_RGBA, FMT_BGRA, FMT_ARGB, FMT_ABGR,
                             FMT_GRAY8, FMT_GRAY16LE, FMT_YA8, FMT_YA16LE,
                             FMT_YUVA420P, FMT_YUVA444P, FMT_YUV420P10LE, FMT_YUV422P10LE,
                             FMT_YUV444P16LE, FMT_GBRP, FMT_GBRAP, FMT_GBRP16LE,
                             FMT_RGB48LE, FMT_RGBA64LE, FMT_UYVY422, FMT_YUYV422,
                             FMT_RGB565LE, FMT_RGB555LE, FMT_RGB444LE, FMT_BGR565LE,
                             FMT_BGR444LE, FMT_YUV420P16LE, FMT_YUVA420P, FMT_GBRP10LE,
                             FMT_GBRAP10LE, FMT_YUVJ411P, FMT_YUVJ440P, FMT_YUVJ422P,
                             FMT_YUVJ444P };
        const uint8_t rgbas[][4] = {
            { 0, 0, 0, 0 }, { 255, 255, 255, 255 }, { 1, 2, 3, 4 },
            { 128, 64, 32, 200 }, { 255, 0, 0, 128 }, { 0, 255, 0, 1 },
            { 17, 34, 51, 68 }, { 255, 255, 0, 0 }, { 255, 0, 255, 254 },
        };
        for (unsigned fi = 0; fi < sizeof(fmts) / sizeof(fmts[0]); fi++)
            for (int a = 0; a <= 2; a++)
                for (unsigned ri = 0; ri < sizeof(rgbas) / sizeof(rgbas[0]); ri++)
                    case_color(fmts[fi], 2, 0, a, 0, rgbas[ri]);
        /* csp / range matrix */
        {
            const int csps[] = { 2, 0, 1, 6, 9, 8, 4, 7, 5, 14 };
            const int ranges[] = { 0, 1, 2 };
            const int cf[] = { FMT_YUV420P, FMT_RGB24 };
            for (unsigned fi = 0; fi < 2; fi++)
                for (unsigned ci = 0; ci < sizeof(csps) / sizeof(csps[0]); ci++)
                    for (unsigned ri = 0; ri < sizeof(ranges) / sizeof(ranges[0]); ri++)
                        for (int a = 0; a <= 2; a += 2)
                            case_color(cf[fi], csps[ci], ranges[ri], a, 0, rgbas[3]);
        }
    }

    /* ---- geometry cases ---- */
    /* Shared format list: planar/semiplanar/packed, 8/10/16-bit,
       subsampling 0/1/2, alpha, gray.  Each format gets representative
       cases; dedicated matrices cover the geometry edge cases. */
    const int gfmts[] = { FMT_YUV420P, FMT_YUV422P, FMT_YUV444P, FMT_YUVJ420P,
                          FMT_YUV440P, FMT_YUV411P, FMT_YUV410P, FMT_NV12, FMT_NV21,
                          FMT_RGB24, FMT_BGR24, FMT_RGBA, FMT_BGRA, FMT_ARGB, FMT_ABGR,
                          FMT_GRAY8, FMT_GRAY16LE, FMT_YA8, FMT_YA16LE,
                          FMT_YUVA420P, FMT_YUVA444P, FMT_YUV420P10LE, FMT_YUV444P16LE,
                          FMT_GBRP, FMT_GBRAP, FMT_RGB48LE, FMT_RGBA64LE,
                          FMT_UYVY422, FMT_YUYV422, FMT_RGB565LE, FMT_RGB555LE,
                          FMT_RGB444LE, FMT_BGR565LE, FMT_BGR444LE, FMT_NV16,
                          FMT_P010LE, FMT_Y210LE };
    const unsigned ngfmts = sizeof(gfmts) / sizeof(gfmts[0]);

    /* ---- copyrect ---- */
    {
        for (unsigned fi = 0; fi < ngfmts; fi++) {
            case_copyrect(gfmts[fi], 2, 0, 0, 0, 0, 0, 0, 0, 16, 16);
            case_copyrect(gfmts[fi], 2, 0, 0, 0, 2, 3, 1, 1, 13, 11);
        }
        const int geoms[][6] = {
            /* w, h, dst_x, dst_y, src_x, src_y */
            { 16, 16, 0, 0, 0, 0 }, { 13, 11, 2, 3, 1, 1 }, { 8, 8, 0, 0, 4, 4 },
            { 1, 1, 0, 0, 0, 0 }, { 17, 9, 1, 0, 0, 2 }, { 5, 3, 7, 9, 2, 1 },
            { 32, 24, 0, 0, 0, 0 },
        };
        const int gf[] = { FMT_YUV420P, FMT_RGB24, FMT_YUVA420P };
        for (unsigned fi = 0; fi < 3; fi++)
            for (unsigned gi = 0; gi < sizeof(geoms) / sizeof(geoms[0]); gi++)
                case_copyrect(gf[fi], 2, 0, 0, 0,
                              geoms[gi][2], geoms[gi][3], geoms[gi][4], geoms[gi][5],
                              geoms[gi][0], geoms[gi][1]);
    }

    /* ---- fillrect ---- */
    {
        const uint8_t rgbas[][4] = {
            { 255, 0, 0, 255 }, { 0, 255, 0, 128 }, { 1, 2, 3, 4 }, { 255, 255, 255, 255 },
        };
        for (unsigned fi = 0; fi < ngfmts; fi++) {
            case_fillrect(gfmts[fi], 2, 0, 0, 0, rgbas[fi % 4], 0, 0, 16, 16);
            case_fillrect(gfmts[fi], 2, 0, 0, 0, rgbas[(fi + 1) % 4], 2, 3, 13, 11);
        }
        const int geoms[][4] = {
            /* w, h, dst_x, dst_y */
            { 16, 16, 0, 0 }, { 13, 11, 2, 3 }, { 1, 1, 0, 0 },
            { 17, 9, 1, 0 }, { 32, 24, 0, 0 }, { 5, 3, 7, 9 },
        };
        const int gf[] = { FMT_YUV420P, FMT_RGBA, FMT_YUV410P };
        for (unsigned fi = 0; fi < 3; fi++)
            for (unsigned gi = 0; gi < sizeof(geoms) / sizeof(geoms[0]); gi++)
                for (unsigned ri = 0; ri < 2; ri++)
                    case_fillrect(gf[fi], 2, 0, 0, 0, rgbas[ri],
                                  geoms[gi][2], geoms[gi][3], geoms[gi][0], geoms[gi][1]);
    }

    /* ---- blendrect ---- */
    {
        const uint8_t rgbas[][4] = {
            { 255, 0, 0, 255 }, { 0, 255, 0, 128 }, { 1, 2, 3, 4 },
            { 255, 255, 255, 255 }, { 10, 20, 30, 0 }, { 200, 100, 50, 1 },
        };
        for (unsigned fi = 0; fi < ngfmts; fi++) {
            case_blendrect(gfmts[fi], 2, 0, 0, 0, rgbas[fi % 6], 16, 16, 4, 4, 8, 8);
            case_blendrect(gfmts[fi], 2, 0, 0, 0, rgbas[(fi + 1) % 6], 16, 16, -4, -4, 8, 8);
        }
        const int geoms[][6] = {
            /* dst_w, dst_h, x0, y0, w, h */
            { 32, 32, 4, 4, 8, 8 }, { 32, 32, 0, 0, 32, 32 }, { 32, 32, -4, -4, 8, 8 },
            { 32, 32, 28, 28, 8, 8 }, { 32, 32, -8, -8, 16, 16 }, { 32, 32, 0, 0, 0, 0 },
            { 32, 32, 40, 40, 8, 8 }, { 33, 31, 3, 5, 7, 9 }, { 1, 1, 0, 0, 1, 1 },
            { 32, 32, -16, -16, 32, 32 },
        };
        const int gf[] = { FMT_YUV420P, FMT_RGBA };
        for (unsigned fi = 0; fi < 2; fi++)
            for (unsigned gi = 0; gi < sizeof(geoms) / sizeof(geoms[0]); gi++)
                for (unsigned ri = 0; ri < 2; ri++)
                    case_blendrect(gf[fi], 2, 0, 0, 0, rgbas[ri],
                                   geoms[gi][0], geoms[gi][1], geoms[gi][2], geoms[gi][3],
                                   geoms[gi][4], geoms[gi][5]);
        /* alpha-processing flag variants on a few formats */
        for (unsigned fi = 0; fi < 4; fi++) {
            const int af[] = { FMT_YUVA420P, FMT_RGBA, FMT_YA8, FMT_YUV420P };
            for (unsigned fl = 0; fl <= 1; fl++)
                for (int a = 0; a <= 2; a++)
                    case_blendrect(af[fi], 2, 0, a, fl, rgbas[1], 16, 16, 4, 4, 8, 8);
        }
    }

    /* ---- blendmask ---- */
    {
        const uint8_t rgbas[][4] = {
            { 255, 0, 0, 255 }, { 0, 255, 0, 128 }, { 1, 2, 3, 4 },
        };
        /* every format: one geometry, l2depth cycling through 0..3 */
        for (unsigned fi = 0; fi < ngfmts; fi++)
            case_blendmask(gfmts[fi], 2, 0, 0, 0, rgbas[fi % 3], 16, 16, 8, 8,
                           (int)(fi % 4), (unsigned)(fi & 1), 4, 4);
        /* geometry x l2depth matrix on a few formats */
        const int geoms[][6] = {
            /* dst_w, dst_h, x0, y0, w, h  (mask is w x h) */
            { 32, 32, 4, 4, 8, 8 }, { 32, 32, 0, 0, 32, 32 }, { 32, 32, -4, -4, 8, 8 },
            { 32, 32, 28, 28, 8, 8 }, { 32, 32, -8, -8, 16, 16 }, { 33, 31, 3, 5, 7, 9 },
            { 1, 1, 0, 0, 1, 1 },
        };
        const int gf[] = { FMT_YUV420P, FMT_RGBA };
        for (unsigned fi = 0; fi < 2; fi++)
            for (unsigned gi = 0; gi < sizeof(geoms) / sizeof(geoms[0]); gi++)
                for (int l2d = 0; l2d <= 3; l2d++)
                    case_blendmask(gf[fi], 2, 0, 0, 0, rgbas[(fi + gi) % 3],
                                   geoms[gi][0], geoms[gi][1], geoms[gi][4], geoms[gi][5],
                                   l2d, (unsigned)(gi & 1), geoms[gi][2], geoms[gi][3]);
        /* alpha flag variants */
        for (unsigned fi = 0; fi < 3; fi++) {
            const int af[] = { FMT_YUVA420P, FMT_RGBA, FMT_YA8 };
            for (unsigned fl = 0; fl <= 1; fl++)
                case_blendmask(af[fi], 2, 0, 0, fl, rgbas[1], 16, 16, 8, 8, 3, 0, 4, 4);
        }
    }

    /* ---- roundsub ---- */
    {
        const int fmts[] = { FMT_YUV420P, FMT_YUV410P, FMT_YUV422P, FMT_YUV444P,
                             FMT_GRAY8, FMT_NV12, FMT_YUV440P };
        const int values[] = { 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, -1, -8 };
        for (unsigned fi = 0; fi < sizeof(fmts) / sizeof(fmts[0]); fi++)
            for (int sd = 0; sd <= 1; sd++)
                for (int rd = -1; rd <= 1; rd++)
                    for (unsigned vi = 0; vi < sizeof(values) / sizeof(values[0]); vi++)
                        case_roundsub(fmts[fi], 2, 0, 0, 0, sd, rd, values[vi]);
    }

    /* ---- supported ---- */
    case_supported(0);
    case_supported(1);

    return 0;
}
