/*
 * Oracle harness for the verbatim libavcodec/scpr3.c (FFmpeg release/9.1).
 *
 * Build:  gcc -O2 -fwrapv -I . harness.c -o harness
 * Run:    ./harness > dump.txt
 *
 * scpr3.c is #included verbatim (it is #included by scpr.c upstream); the
 * stub headers provide the minimal FFmpeg surface it needs:
 *   avcodec.h    - AVCodecContext / AVFrame / av_frame_copy / AVERROR_INVALIDDATA
 *   bytestream.h - GetByteContext + checked bytestream2_* readers
 *   libavutil/qsort.h (verbatim), libavutil/macros.h (stub)
 *
 * The harness drives every scpr3.c function directly (bypassing the
 * AVCodecContext / AVFrame plumbing of scpr.c's decode_frame) over a
 * deterministic case matrix and dumps a pipe-separated transcript that
 * the Rust test replays byte-for-byte:
 *
 *   SCENARIO|name                     scenario marker
 *   RESETPM                           persistent models zeroed (reset_pm)
 *   SETPM|state                       persistent PixelModel3 := state (full hex)
 *   RENEW|kind|nsym|cntsum|blob       blob = freqs(2*nsym u16) cnts(nsym u16)
 *                                       dectab(32 u8), concatenated hex
 *   UNIT|code|bufid|pos|full|ret|value|rc_code|rc_code1|state
 *   VALUE|kind|max|code|bufid|pos|full|ret|value|rc_code|rc_code1|state
 *   STATIC1|val|ret|state             (also STATIC2 / STATIC3)
 *   ADAPT45|max|rccode|c|ret|value|a|b|c2|state
 *   ADAPT6|code|ret|value|a|b|state
 *   UPDM56|value|ret|state  UPDM67|ret|state  UPDM45|value|ret|state
 *   UPDM26|value|a4|ret|state  UPDM12|val|ret|state  UPDM14|val|ret|state
 *   UPDM15|val|ret|state  UPDM23|val|ret|state  UPDM37|value|ret|state
 *   RESCALE_DEC|ret|state  INCR|a|state  ADDDEC|sym|f1|f2|ret|state
 *   GROW|state  CALCSUM|state  CALCSUM5|state  RESCALE|totfr|state
 *   RUNI|ptype|run|x|y|clr|ls|w|h|bpc|lx|ly|cx|cx1|pat|ret|x2|y2|lx2|ly2|cx2|cx12|dst
 *   RUNP|ptype|run|x|y|clr|ls|pls|w|h|bpc|sx1|sx2|bx|by|cx|cx1|pat|ret|bx2|by2|cx2|cx12|dst
 *   DI|w|h|bpc|ls|pat|pktlen|pkt|fulldump|ret|rc_code|rc_code1|mhash|cur
 *   DP|w|h|bpc|ls|pls|pat|pktlen|pkt|fulldump|renew|ret|rc_code|rc_code1|mhash|cur
 *
 * `state` is the full model state as hex when `full=1`, otherwise the
 * FNV-1a-64 hash of that same field-by-field byte stream (16 hex digits).
 * `cur` is the full frame plane hex when `fulldump=1`, otherwise its
 * FNV-1a-64 hash.  All numeric fields are emitted as their numeric value
 * (endian-independent); u8 arrays are emitted byte-wise.
 *
 * The DP-successful packets in the "dp-ok" scenario were found by an
 * offline LCG search (see README.md) and are replayed verbatim here.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "scpr.h"
#include "scpr3.c"

/* ------------------------------------------------------------------ */
/* deterministic generators                                            */
/* ------------------------------------------------------------------ */

static uint64_t rng_state;

static void rng_seed(uint64_t seed)
{
    rng_state = seed;
}

static uint32_t rng_next(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 32);
}

/* ------------------------------------------------------------------ */
/* FNV-1a 64 (field-by-field, little-endian bytes)                     */
/* ------------------------------------------------------------------ */

static uint64_t fnv_h;

static void fnv_init(void)
{
    fnv_h = 1469598103934665603ULL;
}

static void fnv_bytes(const uint8_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        fnv_h ^= p[i];
        fnv_h *= 1099511628211ULL;
    }
}

static void fnv_u8(uint8_t v)
{
    fnv_bytes(&v, 1);
}

static void fnv_u16(uint16_t v)
{
    uint8_t b[2] = { (uint8_t)(v & 0xFF), (uint8_t)(v >> 8) };
    fnv_bytes(b, 2);
}

static void fnv_u32(uint32_t v)
{
    uint8_t b[4] = { (uint8_t)(v & 0xFF), (uint8_t)(v >> 8),
                     (uint8_t)(v >> 16), (uint8_t)(v >> 24) };
    fnv_bytes(b, 4);
}

/* ------------------------------------------------------------------ */
/* hex emitters                                                        */
/* ------------------------------------------------------------------ */

static void fhex_u8(FILE *f, const uint8_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
        fprintf(f, "%02x", p[i]);
}

static void fhex_u16(FILE *f, const uint16_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
        fprintf(f, "%04x", p[i]);
}

static void fhex_u32(FILE *f, uint32_t v)
{
    fprintf(f, "%08x", v);
}

static void fhex_u32_array(FILE *f, const uint32_t *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
        fprintf(f, "%08x", p[i]);
}

/* ------------------------------------------------------------------ */
/* model state dump / hash                                             */
/* ------------------------------------------------------------------ */

static void dump_pm3(FILE *f, const PixelModel3 *m)
{
    fprintf(f, "%02x%02x%02x%02x", m->type, m->length, m->maxpos, m->fshift);
    fprintf(f, "%04x", m->size);
    fhex_u32(f, m->cntsum);
    fhex_u8(f, m->symbols, 256);
    fhex_u16(f, m->freqs, 256);
    fhex_u16(f, m->freqs1, 256);
    fhex_u16(f, m->cnts, 256);
    fhex_u8(f, m->dectab, 32);
}

static void hash_pm3(const PixelModel3 *m)
{
    fnv_u8(m->type);
    fnv_u8(m->length);
    fnv_u8(m->maxpos);
    fnv_u8(m->fshift);
    fnv_u16(m->size);
    fnv_u32(m->cntsum);
    fnv_bytes(m->symbols, 256);
    for (int i = 0; i < 256; i++)
        fnv_u16(m->freqs[i]);
    for (int i = 0; i < 256; i++)
        fnv_u16(m->freqs1[i]);
    for (int i = 0; i < 256; i++)
        fnv_u16(m->cnts[i]);
    fnv_bytes(m->dectab, 32);
}

#define DUMP_MODEL(name, N)                                                     \
    static void dump_##name(FILE *f, const name *m)                             \
    {                                                                           \
        fhex_u32(f, m->cntsum);                                                 \
        for (int r = 0; r < 2; r++)                                             \
            fhex_u16(f, m->freqs[r], N);                                        \
        fhex_u16(f, m->cnts, N);                                                \
        fhex_u8(f, m->dectab, 32);                                              \
    }                                                                           \
    static void hash_##name(const name *m)                                      \
    {                                                                           \
        fnv_u32(m->cntsum);                                                     \
        for (int r = 0; r < 2; r++)                                             \
            for (int i = 0; i < N; i++)                                         \
                fnv_u16(m->freqs[r][i]);                                        \
        for (int i = 0; i < N; i++)                                             \
            fnv_u16(m->cnts[i]);                                                \
        fnv_bytes(m->dectab, 32);                                               \
    }

DUMP_MODEL(RunModel3, 256)
DUMP_MODEL(FillModel3, 5)
DUMP_MODEL(OpModel3, 6)
DUMP_MODEL(SxyModel3, 16)
DUMP_MODEL(MVModel3, 512)

static void hash_models(const SCPRContext *s)
{
    fnv_init();
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4096; j++)
            hash_pm3(&s->pixel_model3[i][j]);
    for (int i = 0; i < 6; i++)
        hash_RunModel3(&s->run_model3[i]);
    hash_RunModel3(&s->range_model3);
    hash_RunModel3(&s->count_model3);
    hash_FillModel3(&s->fill_model3);
    for (int i = 0; i < 4; i++)
        hash_SxyModel3(&s->sxy_model3[i]);
    for (int i = 0; i < 2; i++)
        hash_MVModel3(&s->mv_model3[i]);
    for (int i = 0; i < 6; i++)
        hash_OpModel3(&s->op_model3[i]);
    fnv_u32(s->rc.code);
    fnv_u32(s->rc.range);
    fnv_u32(s->rc.code1);
    for (uint32_t i = 0; i < s->nbcount; i++)
        fnv_u32(s->blocks[i]);
}

/* ------------------------------------------------------------------ */
/* persistent state                                                    */
/* ------------------------------------------------------------------ */

static SCPRContext s;
static AVCodecContext avctx;
static AVFrame last_frame, cur_frame;
static uint8_t *last_buf, *cur_buf;
static size_t buf_cap;
static int cur_w, cur_h, cur_bpc, cur_ls, cur_pls;

static PixelModel3 pm;
static RunModel3 vm;
static MVModel3 vmmv;
static FillModel3 vfill;
static OpModel3 vop;
static SxyModel3 vsxy;

#define NGB 12
static uint8_t gb_bufs[NGB][256];

static void init_gb_bufs(void)
{
    /* LCG buffers first ... */
    for (int b = 2; b < NGB; b++) {
        if (b == 5)
            continue;
        rng_seed(1000 + (uint64_t)b);
        for (int i = 0; i < 256; i++)
            gb_bufs[b][i] = (uint8_t)rng_next();
    }
    /* ... then the fixed patterns override (0,1,3,5,6,7,8,9,11). */
    for (int i = 0; i < 256; i++) {
        gb_bufs[0][i] = 0x00;
        gb_bufs[1][i] = (uint8_t)i;
        gb_bufs[3][i] = 0xFF;
        gb_bufs[6][i] = 0x05;
        gb_bufs[7][i] = (uint8_t)(i * 7);
        gb_bufs[8][i] = (uint8_t)(i & 1);
        gb_bufs[9][i] = (uint8_t)((i & 1) ? 0x00 : 0xFF);
        gb_bufs[11][i] = 0x80;
    }
    static const uint8_t interesting[16] = {
        0x00, 0x01, 0x7F, 0x80, 0xFF, 0xFE, 0x55, 0xAA,
        0x00, 0x01, 0x7F, 0x80, 0xFF, 0xFE, 0x55, 0xAA,
    };
    for (int i = 0; i < 256; i++)
        gb_bufs[5][i] = interesting[i & 15];
}

/* pixel buffer patterns */
static void fill_pat(uint8_t *buf, size_t cap, int pat)
{
    if (pat == 0) {
        memset(buf, 0, cap);
    } else if (pat == 1) {
        memset(buf, 0xA5, cap);
    } else if (pat == 2) {
        rng_seed(3);
        for (size_t i = 0; i < cap; i++)
            buf[i] = (uint8_t)rng_next();
    } else {
        for (size_t i = 0; i < cap; i++)
            buf[i] = (uint8_t)i;
    }
}

static void ensure_ctx(int w, int h, int bpc, int ls, int pls)
{
    if (cur_w == w && cur_h == h && cur_bpc == bpc && cur_ls == ls &&
        cur_pls == pls && last_buf && cur_buf)
        return;
    free(last_buf);
    free(cur_buf);
    free(s.blocks);
    memset(&s, 0, sizeof(s));
    memset(&avctx, 0, sizeof(avctx));
    avctx.width = w;
    avctx.height = h;
    avctx.bits_per_coded_sample = bpc;
    avctx.priv_data = &s;
    s.nbx = (uint32_t)(w + 15) / 16;
    s.nby = (uint32_t)(h + 15) / 16;
    s.nbcount = s.nbx * s.nby;
    s.blocks = calloc(s.nbcount, sizeof(uint32_t));
    buf_cap = (size_t)(ls > pls ? ls : pls) * h * 4;
    last_buf = malloc(buf_cap);
    cur_buf = malloc(buf_cap);
    last_frame.data[0] = last_buf;
    last_frame.linesize[0] = ls * 4;
    last_frame.width = w;
    last_frame.height = h;
    cur_frame.data[0] = cur_buf;
    cur_frame.linesize[0] = ls * 4;
    cur_frame.width = w;
    cur_frame.height = h;
    s.current_frame = &cur_frame;
    s.last_frame = &last_frame;
    cur_w = w;
    cur_h = h;
    cur_bpc = bpc;
    cur_ls = ls;
    cur_pls = pls;
}

static void reset_pm(void)
{
    memset(&pm, 0, sizeof(pm));
    memset(&vm, 0, sizeof(vm));
    memset(&vmmv, 0, sizeof(vmmv));
    memset(&vfill, 0, sizeof(vfill));
    memset(&vop, 0, sizeof(vop));
    memset(&vsxy, 0, sizeof(vsxy));
    /* The replay tracks the persistent model state record-by-record;
     * every reset (including the mid-scenario ones) must be visible. */
    printf("RESETPM\n");
}

/* Record the full persistent PixelModel3 state so the replay can
 * reproduce the harness's manual `pm.` setup blocks verbatim. */
static void emit_setpm(void)
{
    printf("SETPM|");
    dump_pm3(stdout, &pm);
    printf("\n");
}

/* ------------------------------------------------------------------ */
/* generic state emit (full hex or FNV hash)                           */
/* ------------------------------------------------------------------ */

static void emit_pm(int full)
{
    if (full) {
        dump_pm3(stdout, &pm);
    } else {
        fnv_init();
        hash_pm3(&pm);
        printf("%016llx", (unsigned long long)fnv_h);
    }
}

static void emit_renew(const char *kind, uint32_t nsym, uint32_t cntsum,
                       const uint16_t *freqs, const uint16_t *cnts,
                       const uint8_t *dectab)
{
    printf("RENEW|%s|%u|%u|", kind, nsym, cntsum);
    for (uint32_t r = 0; r < 2; r++)
        fhex_u16(stdout, freqs + r * nsym, nsym);
    fhex_u16(stdout, cnts, nsym);
    fhex_u8(stdout, dectab, 32);
    printf("\n");
}

/* ------------------------------------------------------------------ */
/* UNIT / VALUE ops                                                    */
/* ------------------------------------------------------------------ */

static void do_unit(uint32_t code, int bufid, int pos, int full)
{
    uint32_t value = 0;
    s.rc.code = code;
    s.rc.code1 = 0;
    s.rc.range = 0;
    bytestream2_init(&s.gb, gb_bufs[bufid] + pos, 256 - pos);
    int ret = decode_unit3(&s, &pm, code & 0xFFF, &value);
    printf("UNIT|%u|%d|%d|%d|%d|%u|%u|%u|", code, bufid, pos, full, ret,
           value, s.rc.code, s.rc.code1);
    emit_pm(full);
    printf("\n");
}

static void do_value(const char *kind, uint32_t max, uint32_t code,
                     int bufid, int pos, int full)
{
    uint32_t value = 0;
    uint32_t *cntsum;
    uint16_t *freqs1, *freqs2, *cnts;
    uint8_t *dectab;
    int is_mv = strcmp(kind, "mv") == 0;
    int is_fill = strcmp(kind, "fill") == 0;
    int is_op = strcmp(kind, "op") == 0;
    int is_sxy = strcmp(kind, "sxy") == 0;
    if (is_mv) {
        cntsum = &vmmv.cntsum; freqs1 = vmmv.freqs[0]; freqs2 = vmmv.freqs[1];
        cnts = vmmv.cnts; dectab = vmmv.dectab;
    } else if (is_fill) {
        cntsum = &vfill.cntsum; freqs1 = vfill.freqs[0]; freqs2 = vfill.freqs[1];
        cnts = vfill.cnts; dectab = vfill.dectab;
    } else if (is_op) {
        cntsum = &vop.cntsum; freqs1 = vop.freqs[0]; freqs2 = vop.freqs[1];
        cnts = vop.cnts; dectab = vop.dectab;
    } else if (is_sxy) {
        cntsum = &vsxy.cntsum; freqs1 = vsxy.freqs[0]; freqs2 = vsxy.freqs[1];
        cnts = vsxy.cnts; dectab = vsxy.dectab;
    } else {
        cntsum = &vm.cntsum; freqs1 = vm.freqs[0]; freqs2 = vm.freqs[1];
        cnts = vm.cnts; dectab = vm.dectab;
    }
    s.rc.code = code;
    s.rc.code1 = 0;
    s.rc.range = 0;
    bytestream2_init(&s.gb, gb_bufs[bufid] + pos, 256 - pos);
    int ret = decode_value3(&s, max, cntsum, freqs1, freqs2, cnts, dectab, &value);
    printf("VALUE|%s|%u|%u|%d|%d|%d|%d|%u|%u|%u|", kind, max, code, bufid,
           pos, full, ret, value, s.rc.code, s.rc.code1);
    if (is_mv) {
        if (full) dump_MVModel3(stdout, &vmmv);
        else { fnv_init(); hash_MVModel3(&vmmv); printf("%016llx", (unsigned long long)fnv_h); }
    } else if (is_fill) {
        if (full) dump_FillModel3(stdout, &vfill);
        else { fnv_init(); hash_FillModel3(&vfill); printf("%016llx", (unsigned long long)fnv_h); }
    } else if (is_op) {
        if (full) dump_OpModel3(stdout, &vop);
        else { fnv_init(); hash_OpModel3(&vop); printf("%016llx", (unsigned long long)fnv_h); }
    } else if (is_sxy) {
        if (full) dump_SxyModel3(stdout, &vsxy);
        else { fnv_init(); hash_SxyModel3(&vsxy); printf("%016llx", (unsigned long long)fnv_h); }
    } else {
        if (full) dump_RunModel3(stdout, &vm);
        else { fnv_init(); hash_RunModel3(&vm); printf("%016llx", (unsigned long long)fnv_h); }
    }
    printf("\n");
}

/* ------------------------------------------------------------------ */
/* direct model ops (all on pm)                                        */
/* ------------------------------------------------------------------ */

static void do_static1(uint32_t val)
{
    int ret = decode_static1(&pm, val);
    printf("STATIC1|%u|%d|", val, ret);
    emit_pm(1);
    printf("\n");
}

static void do_static2(uint32_t val)
{
    int ret = decode_static2(&pm, val);
    printf("STATIC2|%u|%d|", val, ret);
    emit_pm(1);
    printf("\n");
}

static void do_static3(uint32_t val)
{
    int ret = decode_static3(&pm, val);
    printf("STATIC3|%u|%d|", val, ret);
    emit_pm(1);
    printf("\n");
}

static void do_adapt45(uint32_t max, uint32_t rccode, uint32_t c)
{
    uint32_t value = 0;
    uint16_t a = 0, b = 0;
    uint32_t c2 = c;
    int ret = decode_adaptive45(&pm, rccode, &value, &a, &b, &c2, (int)max);
    printf("ADAPT45|%u|%u|%u|%d|%u|%u|%u|%u|", max, rccode, c, ret, value,
           a, b, c2);
    emit_pm(1);
    printf("\n");
}

static void do_adapt6(uint32_t code)
{
    uint32_t value = 0;
    uint16_t a = 0, b = 0;
    int ret = decode_adaptive6(&pm, code, &value, &a, &b);
    printf("ADAPT6|%u|%d|%u|%u|%u|", code, ret, value, a, b);
    emit_pm(1);
    printf("\n");
}

static void do_updm56(uint32_t value)
{
    int ret = update_model5_to_6(&pm, value);
    printf("UPDM56|%u|%d|", value, ret);
    emit_pm(1);
    printf("\n");
}

static void do_updm67(void)
{
    int ret = update_model6_to_7(&pm);
    printf("UPDM67|%d|", ret);
    emit_pm(1);
    printf("\n");
}

static void do_updm45(uint32_t value)
{
    int ret = update_model4_to_5(&pm, value);
    printf("UPDM45|%u|%d|", value, ret);
    emit_pm(1);
    printf("\n");
}

static void do_updm26(uint32_t value, uint32_t a4)
{
    int ret = update_model2_to_6(&pm, value, (int)a4);
    printf("UPDM26|%u|%u|%d|", value, a4, ret);
    emit_pm(1);
    printf("\n");
}

static void do_updm12(uint32_t val)
{
    int ret = update_model1_to_2(&pm, val);
    printf("UPDM12|%u|%d|", val, ret);
    emit_pm(1);
    printf("\n");
}

static void do_updm14(uint32_t val)
{
    int ret = update_model1_to_4(&pm, val);
    printf("UPDM14|%u|%d|", val, ret);
    emit_pm(1);
    printf("\n");
}

static void do_updm15(uint32_t val)
{
    int ret = update_model1_to_5(&pm, val);
    printf("UPDM15|%u|%d|", val, ret);
    emit_pm(1);
    printf("\n");
}

static void do_updm23(uint32_t val)
{
    int ret = update_model2_to_3(&pm, val);
    printf("UPDM23|%u|%d|", val, ret);
    emit_pm(1);
    printf("\n");
}

static void do_updm37(uint32_t value)
{
    int ret = update_model3_to_7(&pm, value);
    printf("UPDM37|%u|%d|", value, ret);
    emit_pm(1);
    printf("\n");
}

static void do_rescale_dec(void)
{
    rescale_dec(&pm);
    printf("RESCALE_DEC|0|");
    emit_pm(1);
    printf("\n");
}

static void do_incr(uint32_t a)
{
    incr_cntdec(&pm, (int)a);
    printf("INCR|%u|", a);
    emit_pm(1);
    printf("\n");
}

static void do_adddec(uint32_t sym, uint32_t f1, uint32_t f2)
{
    int ret = add_dec(&pm, sym, f1, f2);
    printf("ADDDEC|%u|%u|%u|%d|", sym, f1, f2, ret);
    emit_pm(1);
    printf("\n");
}

static void do_grow(void)
{
    grow_dec(&pm);
    printf("GROW|");
    emit_pm(1);
    printf("\n");
}

static void do_calcsum(void)
{
    calc_sum(&pm);
    printf("CALCSUM|");
    emit_pm(1);
    printf("\n");
}

static void do_calcsum5(void)
{
    calc_sum5(&pm);
    printf("CALCSUM5|");
    emit_pm(1);
    printf("\n");
}

static void do_rescale(uint32_t totfr)
{
    rescale(&pm, &totfr);
    printf("RESCALE|%u|", totfr);
    emit_pm(1);
    printf("\n");
}

/* ------------------------------------------------------------------ */
/* RUNI / RUNP ops                                                     */
/* ------------------------------------------------------------------ */

static void do_runi(uint32_t ptype, int run, int x, int y, uint32_t clr,
                    int ls, int w, int h, int bpc, uint32_t lx, uint32_t ly,
                    int cx, int cx1, int pat)
{
    size_t cap = (size_t)ls * h;
    uint32_t *dst = malloc(cap * sizeof(uint32_t));
    for (size_t i = 0; i < cap; i++)
        dst[i] = (uint32_t)((pat == 0) ? 0 : (pat == 1) ? 0xA5A5A5A5u
                                                        : (pat == 2) ? (uint32_t)(i * 2654435761u)
                                                                     : (uint32_t)i * 0x01010101u);
    int backstep = ls - w;
    int off = -ls - 1;
    avctx.width = w;
    avctx.height = h;
    avctx.bits_per_coded_sample = bpc;
    /* save inputs (decode_run_i mutates x,y,lx,ly,cx,cx1) */
    int xi = x, yi = y, cxi = cx, cx1i = cx1;
    uint32_t lxi = lx, lyi = ly;
    int ret = decode_run_i(&avctx, ptype, run, &x, &y, clr, dst, ls,
                           &lx, &ly, (uint32_t)backstep, off, &cx, &cx1);
    printf("RUNI|%u|%d|%d|%d|%u|%d|%d|%d|%d|%u|%u|%d|%d|%d|%d|%d|%u|%u|%d|%d|%d|",
           ptype, run, xi, yi, clr, ls, w, h, bpc, lxi, lyi, cxi, cx1i, pat,
           ret, x, y, lx, ly, cx, cx1);
    fhex_u32_array(stdout, dst, cap);
    printf("\n");
    free(dst);
}

static void do_runp(uint32_t ptype, int run, int x, int y, uint32_t clr,
                    int ls, int pls, int w, int h, int bpc, int sx1, int sx2,
                    uint32_t bx, uint32_t by, int cx, int cx1, int pat)
{
    size_t cap = (size_t)(ls > pls ? ls : pls) * h;
    uint32_t *dst = malloc(cap * sizeof(uint32_t));
    uint32_t *prev = malloc(cap * sizeof(uint32_t));
    for (size_t i = 0; i < cap; i++) {
        uint32_t v = (uint32_t)((pat == 0) ? 0 : (pat == 1) ? 0xA5A5A5A5u
                                                            : (pat == 2) ? (uint32_t)(i * 2654435761u)
                                                                         : (uint32_t)i * 0x01010101u);
        dst[i] = v;
        prev[i] = v ^ 0x5A5A5A5Au;
    }
    int backstep = ls - w;
    avctx.width = w;
    avctx.height = h;
    avctx.bits_per_coded_sample = bpc;
    uint32_t bxi = bx, byi = by;
    int cxi = cx, cx1i = cx1;
    int ret = decode_run_p(&avctx, ptype, run, x, y, clr, dst, prev, ls,
                           pls, &bx, &by, (uint32_t)backstep, sx1, sx2, &cx, &cx1);
    printf("RUNP|%u|%d|%d|%d|%u|%d|%d|%d|%d|%d|%d|%d|%u|%u|%d|%d|%d|%d|%u|%u|%d|%d|",
           ptype, run, x, y, clr, ls, pls, w, h, bpc, sx1, sx2, bxi, byi,
           cxi, cx1i, pat, ret, bx, by, cx, cx1);
    fhex_u32_array(stdout, dst, cap);
    printf("\n");
    free(dst);
    free(prev);
}

/* ------------------------------------------------------------------ */
/* DI / DP ops                                                         */
/* ------------------------------------------------------------------ */

static void emit_frame(const uint8_t *buf, size_t cap, int fulldump)
{
    if (fulldump) {
        fhex_u32_array(stdout, (const uint32_t *)buf, cap / 4);
    } else {
        fnv_init();
        fnv_bytes(buf, cap);
        printf("%016llx", (unsigned long long)fnv_h);
    }
}

static void do_di(int w, int h, int bpc, int ls, int pat, const uint8_t *pkt,
                  int len, int fulldump)
{
    ensure_ctx(w, h, bpc, ls, ls);
    fill_pat(cur_buf, (size_t)ls * h * 4, pat);
    bytestream2_init(&s.gb, pkt, len);
    int ret = decompress_i3(&avctx, (uint32_t *)cur_buf, ls);
    printf("DI|%d|%d|%d|%d|%d|%d|", w, h, bpc, ls, pat, len);
    fhex_u8(stdout, pkt, (size_t)len);
    printf("|%d|%d|%u|%u|", fulldump, ret, s.rc.code, s.rc.code1);
    hash_models(&s);
    printf("%016llx|", (unsigned long long)fnv_h);
    emit_frame(cur_buf, (size_t)ls * h * 4, fulldump);
    printf("\n");
}

static void do_dp_renew(int w, int h, int bpc, int ls, int pls, int pat,
                        const uint8_t *pkt, int len, int fulldump, int renew);

static void do_dp(int w, int h, int bpc, int ls, int pls, int pat,
                  const uint8_t *pkt, int len, int fulldump)
{
    do_dp_renew(w, h, bpc, ls, pls, pat, pkt, len, fulldump, 0);
}

static void do_dp_renew(int w, int h, int bpc, int ls, int pls, int pat,
                        const uint8_t *pkt, int len, int fulldump, int renew)
{
    ensure_ctx(w, h, bpc, ls, pls);
    if (renew)
        reinit_tables3(&s);
    fill_pat(last_buf, (size_t)(ls > pls ? ls : pls) * h * 4, pat);
    fill_pat(cur_buf, (size_t)(ls > pls ? ls : pls) * h * 4, pat);
    bytestream2_init(&s.gb, pkt, len);
    int ret = decompress_p3(&avctx, (uint32_t *)cur_buf, ls, (uint32_t *)last_buf, pls);
    printf("DP|%d|%d|%d|%d|%d|%d|%d|", w, h, bpc, ls, pls, pat, len);
    fhex_u8(stdout, pkt, (size_t)len);
    printf("|%d|%d|%d|%u|%u|", fulldump, renew, ret, s.rc.code, s.rc.code1);
    hash_models(&s);
    printf("%016llx|", (unsigned long long)fnv_h);
    emit_frame(cur_buf, (size_t)ls * h * 4, fulldump);
    printf("\n");
}

/* ------------------------------------------------------------------ */
/* DP-successful packets (offline LCG search, see README.md)           */
/* ------------------------------------------------------------------ */

#include "dp_ok_pkts.h"
#include "di_ok_pkts.h"

/* ------------------------------------------------------------------ */
/* main                                                                */
/* ------------------------------------------------------------------ */

int main(void)
{
    init_gb_bufs();
    reset_pm();
    ensure_ctx(16, 16, 24, 16, 16);

    /* ================= RENEW ================= */
    {
        RunModel3 m;
        memset(&m, 0, sizeof(m));
        renew_table3(256, &m.cntsum, m.freqs[0], m.freqs[1], m.cnts, m.dectab);
        emit_renew("run", 256, m.cntsum, m.freqs[0], m.cnts, m.dectab);
        renew_table3(256, &m.cntsum, m.freqs[0], m.freqs[1], m.cnts, m.dectab);
        emit_renew("count", 256, m.cntsum, m.freqs[0], m.cnts, m.dectab);
        renew_table3(256, &m.cntsum, m.freqs[0], m.freqs[1], m.cnts, m.dectab);
        emit_renew("range", 256, m.cntsum, m.freqs[0], m.cnts, m.dectab);
    }
    {
        FillModel3 m;
        memset(&m, 0, sizeof(m));
        renew_table3(5, &m.cntsum, m.freqs[0], m.freqs[1], m.cnts, m.dectab);
        emit_renew("fill", 5, m.cntsum, m.freqs[0], m.cnts, m.dectab);
    }
    {
        OpModel3 m;
        memset(&m, 0, sizeof(m));
        renew_table3(6, &m.cntsum, m.freqs[0], m.freqs[1], m.cnts, m.dectab);
        emit_renew("op", 6, m.cntsum, m.freqs[0], m.cnts, m.dectab);
    }
    {
        SxyModel3 m;
        memset(&m, 0, sizeof(m));
        renew_table3(16, &m.cntsum, m.freqs[0], m.freqs[1], m.cnts, m.dectab);
        emit_renew("sxy", 16, m.cntsum, m.freqs[0], m.cnts, m.dectab);
    }
    {
        MVModel3 m;
        memset(&m, 0, sizeof(m));
        renew_table3(512, &m.cntsum, m.freqs[0], m.freqs[1], m.cnts, m.dectab);
        emit_renew("mv", 512, m.cntsum, m.freqs[0], m.cnts, m.dectab);
    }

    /* ================= UNIT scenarios ================= */
    printf("SCENARIO|ramp\n");
    reset_pm();
    rng_seed(0x1234);
    for (int i = 0; i < 200; i++)
        do_unit(rng_next(), 1, i < 256 ? i : 0, (i % 2) == 0 || i == 199);

    printf("SCENARIO|repeat5\n");
    reset_pm();
    rng_seed(0x5678);
    for (int i = 0; i < 150; i++)
        do_unit(rng_next(), 6, 0, (i % 2) == 0 || i == 149);

    printf("SCENARIO|alt\n");
    reset_pm();
    rng_seed(0x9ABC);
    for (int i = 0; i < 100; i++)
        do_unit(rng_next(), 8, 0, (i % 2) == 0 || i == 99);

    printf("SCENARIO|type7long\n");
    reset_pm();
    rng_seed(0xDEF0);
    for (int i = 0; i < 260; i++)
        do_unit(rng_next(), 1, i < 256 ? i : 0, 0);
    for (int i = 0; i < 400; i++)
        do_unit(rng_next(), 2, 0, (i % 10) == 0 || i == 399);

    /* ================= VALUE scenarios ================= */
    printf("SCENARIO|value_run\n");
    reset_pm();
    rng_seed(0x1111);
    for (int i = 0; i < 300; i++)
        do_value("run", 255, rng_next(), 2, 0, (i % 3) == 0 || i == 299);

    printf("SCENARIO|value_mv\n");
    reset_pm();
    rng_seed(0x2222);
    for (int i = 0; i < 100; i++)
        do_value("mv", 511, rng_next(), 4, 0, (i % 2) == 0 || i == 99);

    printf("SCENARIO|value_fill\n");
    reset_pm();
    rng_seed(0x3333);
    for (int i = 0; i < 40; i++)
        do_value("fill", 4, rng_next(), 5, 0, (i % 4) == 0 || i == 39);

    printf("SCENARIO|value_op\n");
    reset_pm();
    rng_seed(0x4444);
    for (int i = 0; i < 40; i++)
        do_value("op", 5, rng_next(), 7, 0, (i % 4) == 0 || i == 39);

    printf("SCENARIO|value_sxy\n");
    reset_pm();
    rng_seed(0x5555);
    for (int i = 0; i < 40; i++)
        do_value("sxy", 15, rng_next(), 10, 0, (i % 4) == 0 || i == 39);

    printf("SCENARIO|value_count\n");
    reset_pm();
    rng_seed(0x6666);
    for (int i = 0; i < 40; i++)
        do_value("count", 255, rng_next(), 3, 0, (i % 4) == 0 || i == 39);

    printf("SCENARIO|value_range\n");
    reset_pm();
    rng_seed(0x7777);
    for (int i = 0; i < 40; i++)
        do_value("range", 255, rng_next(), 11, 0, (i % 4) == 0 || i == 39);

    /* ================= direct model ops ================= */
    printf("SCENARIO|direct\n");
    reset_pm();
    for (uint32_t v = 0; v < 16; v++)
        do_static1(v);
    do_static1(3);
    do_updm45(9);
    do_updm56(9);
    do_updm67();
    reset_pm();
    for (uint32_t v = 0; v < 70; v++)
        do_static2(v);
    do_static2(5);
    do_updm26(5, 32);
    do_updm26(5, 64);
    do_updm23(7);
    reset_pm();
    for (uint32_t v = 0; v < 260; v++)
        do_static3(v);
    do_static3(5);
    do_updm37(5);
    reset_pm();
    pm.type = 4; pm.size = 3; pm.maxpos = 1;
    pm.symbols[0] = 1; pm.symbols[1] = 2; pm.symbols[2] = 3;
    pm.freqs[0] = 50; pm.freqs[1] = 50; pm.freqs[2] = 50;
    emit_setpm();
    for (uint32_t i = 0; i < 20; i++)
        do_adapt45(4, rng_next() & 0xFFF, 200);
    pm.type = 5; pm.size = 10; pm.maxpos = 3; pm.cntsum = 600;
    for (int i = 0; i < 10; i++) pm.symbols[i] = (uint8_t)(i * 3);
    for (int i = 0; i < 10; i++) pm.freqs[i] = 50;
    emit_setpm();
    for (uint32_t i = 0; i < 20; i++)
        do_adapt45(16, rng_next() & 0xFFF, 600);
    reset_pm();
    pm.type = 6; pm.length = 32; pm.size = 5; pm.fshift = 3; pm.maxpos = 2;
    for (int i = 0; i < 5; i++) {
        pm.symbols[i] = (uint8_t)(i * 7);
        pm.freqs[2 * i] = 100; pm.freqs[2 * i + 1] = (uint16_t)(50 * i);
        pm.cnts[i] = 50;
    }
    emit_setpm();
    for (uint32_t i = 0; i < 30; i++)
        do_adapt6(rng_next() & 0xFFF);
    reset_pm();
    pm.type = 6; pm.length = 64; pm.size = 40; pm.fshift = 2;
    for (int i = 0; i < 40; i++) {
        pm.symbols[i] = (uint8_t)(i * 5);
        pm.freqs[2 * i] = 60; pm.freqs[2 * i + 1] = (uint16_t)(30 * i);
        pm.cnts[i] = 30;
    }
    emit_setpm();
    do_updm67();
    reset_pm();
    pm.type = 6; pm.length = 32; pm.size = 30; pm.fshift = 3;
    for (int i = 0; i < 30; i++) {
        pm.symbols[i] = (uint8_t)i;
        pm.freqs[2 * i] = 100; pm.freqs[2 * i + 1] = (uint16_t)(100 * i);
        pm.cnts[i] = 50;
    }
    emit_setpm();
    do_incr(5); do_incr(0); do_incr(29);
    do_rescale_dec();
    do_adddec(200, 300, 700);
    do_adddec(201, 300, 700);
    do_grow();
    do_calcsum();
    pm.type = 5; pm.size = 12;
    for (int i = 0; i < 12; i++) pm.freqs[i] = 100;
    emit_setpm();
    do_calcsum5();
    do_rescale(3000);
    do_updm12(99);
    do_updm14(99);
    do_updm15(99);

    /* ================= RUNI / RUNP ================= */
    printf("SCENARIO|runi\n");
    for (uint32_t ptype = 0; ptype <= 5; ptype++) {
        for (int cfg = 0; cfg < 4; cfg++) {
            int w = 8 + cfg * 8, h = 8, ls = w;
            int x = (cfg == 0) ? 0 : (cfg == 1) ? 1 : 3;
            int y = (cfg == 0) ? 0 : (cfg == 1) ? 1 : 2;
            int run = 1 + cfg * 5;
            uint32_t clr = 0x00112233u + ptype * 0x010101u;
            do_runi(ptype, run, x, y, clr, ls, w, h, 24,
                    (uint32_t)x, (uint32_t)y, 0, 0, cfg % 4);
        }
    }
    for (uint32_t ptype = 0; ptype <= 5; ptype++)
        do_runi(ptype, 7, 1, 2, 0x00001111u, 16, 8, 8, 16, 1, 2, 0, 0, 1);
    do_runi(0, 3, 0, 8, 0, 8, 8, 8, 24, 0, 0, 0, 0, 0);
    do_runi(2, 3, 0, 0, 0, 8, 8, 8, 24, 0, 0, 0, 0, 0);
    do_runi(4, 3, 0, 1, 0, 8, 8, 8, 24, 0, 0, 0, 0, 0);
    do_runi(5, 3, 0, 1, 0, 8, 8, 8, 24, 0, 0, 0, 0, 0);

    printf("SCENARIO|runp\n");
    for (uint32_t ptype = 0; ptype <= 5; ptype++) {
        for (int cfg = 0; cfg < 4; cfg++) {
            int w = 8 + cfg * 8, h = 8, ls = w;
            int run = 1 + cfg * 5;
            uint32_t clr = 0x00332211u + ptype * 0x010101u;
            int sx1 = (cfg == 2) ? 1 : 0, sx2 = 8;
            uint32_t bx = (cfg == 0) ? 0 : 1, by = (cfg == 1) ? 1 : 0;
            do_runp(ptype, run, 0, 0, clr, ls, ls, w, h, 24,
                    sx1, sx2, bx, by, 0, 0, cfg % 4);
        }
    }
    for (uint32_t ptype = 0; ptype <= 5; ptype++)
        do_runp(ptype, 7, 0, 0, 0x00001111u, 16, 16, 8, 8, 16, 0, 8, 1, 2, 0, 0, 1);
    do_runp(0, 3, 0, 0, 0, 8, 8, 8, 8, 24, 0, 8, 0, 8, 0, 0, 0);
    do_runp(1, 3, 0, 0, 0, 8, 8, 8, 8, 24, 0, 8, 0, 0, 0, 0, 0);
    do_runp(2, 3, 0, 0, 0, 8, 8, 8, 8, 24, 0, 8, 0, 0, 0, 0, 0);
    do_runp(4, 3, 0, 0, 0, 8, 8, 8, 8, 24, 0, 8, 0, 0, 0, 0, 0);
    do_runp(5, 3, 0, 0, 0, 8, 8, 8, 8, 24, 0, 8, 0, 0, 0, 0, 0);

    /* ================= DI / DP ================= */
    printf("SCENARIO|di\n");
    {
        int geoms[][4] = {
            {1,1,24,1},{2,2,24,2},{4,4,24,3},{8,8,24,4},{16,16,24,5},
            {17,13,24,6},{32,32,24,7},{64,48,24,8},{16,16,32,9},
            {16,16,16,10},{100,70,24,11},{24,24,24,12},
        };
        for (int g = 0; g < (int)(sizeof(geoms) / sizeof(geoms[0])); g++) {
            int w = geoms[g][0], h = geoms[g][1], bpc = geoms[g][2], pat = geoms[g][3];
            int ls = w;
            if (g == 4 || g == 10) ls = w + 8;
            ensure_ctx(w, h, bpc, ls, ls);
            rng_seed(0xD100 + (uint64_t)g);
            for (int it = 0; it < 3; it++) {
                uint8_t pkt[520];
                int len = 8 + (int)(rng_next() % 500);
                for (int i = 0; i < len; i++) pkt[i] = (uint8_t)rng_next();
                int fulldump = (w * h <= 4096);
                do_di(w, h, bpc, ls, pat, pkt, len, fulldump);
            }
        }
    }

    /* successful DI packets (offline search, see di_ok_pkts.h).
     * The search used 0xA5-initialized planes (pat 1); a successful
     * decode writes every pixel so the pattern is unobservable, but
     * keep it identical anyway. */
    printf("SCENARIO|di-ok\n");
    for (int i = 0; i < N_DI_OK; i++) {
        int w = di_ok_w[i], h = di_ok_h[i];
        int fulldump = (w * h <= 4096);
        do_di(w, h, di_ok_bpc[i], di_ok_ls[i], 1, di_ok_pkts[i],
              di_ok_lens[i], fulldump);
    }

    printf("SCENARIO|dp-err\n");
    {
        int geoms[][3] = {
            {16,16,24},{32,32,24},{17,13,24},{100,70,24},{8,8,32},{8,8,16},
        };
        for (int g = 0; g < (int)(sizeof(geoms) / sizeof(geoms[0])); g++) {
            int w = geoms[g][0], h = geoms[g][1], bpc = geoms[g][2];
            int ls = w;
            ensure_ctx(w, h, bpc, ls, ls);
            rng_seed(0xD200 + (uint64_t)g);
            for (int it = 0; it < 5; it++) {
                uint8_t pkt[520];
                int len = 8 + (int)(rng_next() % 500);
                for (int i = 0; i < len; i++) pkt[i] = (uint8_t)rng_next();
                pkt[0] = (uint8_t)(1 + (rng_next() % 255));
                do_dp(w, h, bpc, ls, ls, it % 4, pkt, len, 1);
            }
        }
    }

    /* successful DP packets (offline search, see dp_ok_pkts.h).
     * The search used 0xA5-initialized planes (pat 1) for both last and
     * current and reinit_tables3() before each decode; decode_run_p
     * type 3 reads `prev`, so the pattern IS observable and must match. */
    printf("SCENARIO|dp-ok\n");
    for (int i = 0; i < N_DP_OK; i++)
        do_dp_renew(dp_ok_w[i], dp_ok_h[i], dp_ok_bpc[i], dp_ok_w[i],
                    dp_ok_w[i], 1, dp_ok_pkts[i], dp_ok_lens[i], 0, 1);

    /* P-frame-after-I-frame model continuation: a successful I frame
     * (renews + adapts the models) followed by a P frame on the same
     * context.  Deterministic; the P packet is the first dp-ok packet
     * re-geometried to 16x16 (it will usually fail, which is fine -
     * the point is the shared model state + av_frame_copy path). */
    printf("SCENARIO|di-dp\n");
    for (int i = 0; i < 8; i++) {
        int w = di_ok_w[i], h = di_ok_h[i];
        do_di(w, h, di_ok_bpc[i], di_ok_ls[i], 1, di_ok_pkts[i],
              di_ok_lens[i], 1);
        do_dp_renew(w, h, di_ok_bpc[i], di_ok_ls[i], di_ok_ls[i], 1,
                    dp_ok_pkts[0], dp_ok_lens[0], 1, 0);
    }

    free(last_buf);
    free(cur_buf);
    free(s.blocks);
    return 0;
}
