/*
 * rv30_oracle.c -- C oracle for the Rust port of libavcodec/rv30.c
 * (FFmpeg release/9.1).
 *
 * The rv30.c function bodies below are copied VERBATIM from
 * https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavcodec/rv30.c
 * (rv30_parse_slice_header, rv30_decode_intra_types, rv30_decode_mb_info,
 *  rv30_weak_loop_filter, rv30_loop_filter, rv30_decode_init) and
 * libavcodec/rv34.c (ff_rv34_get_start_offset).  The tables are verbatim
 * from libavcodec/rv30data.h / rv34data.h / golomb.c.
 *
 * Minimal stand-ins provide the FFmpeg infrastructure the file touches:
 *   * GetBitContext -- checked-mode BE bit reader with the exact upstream
 *     semantics (index clamps at size_in_bits_plus8, reads past the end
 *     zero-fill).  This mirrors rustmpeg-bitstream's verified GetBitContext.
 *   * get_interleaved_ue_golomb -- the CACHED_BITSTREAM_READER branch of
 *     libavcodec/golomb.h, verbatim, over the verbatim golomb.c tables.
 *   * av_log2 / av_clip / ff_crop_tab / av_log -- documented semantics.
 *   * AVCodecContext / MpegEncContext / MPVWorkPicture / RV34DecContext --
 *     the field subsets rv30.c reads/writes, laid out so the C bodies
 *     compile unmodified.
 *
 * Build: gcc -O2 -fwrapv -o rv30_oracle.exe rv30_oracle.c
 * Run:   rv30_oracle.exe          > transcript.txt   (digest lines, all cases)
 *        rv30_oracle.exe raw      > raw.txt          (raw hex fixtures only)
 *
 * Every case prints at most one digest line (all cases) or one raw line
 * (only the raw-flagged subset).  Hashes are FNV-1a 64 over little-endian
 * bytes (x86); the Rust mirror hashes to_le_bytes() identically.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdarg.h>
#include <stdlib.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif

/* ------------------------------------------------------------------ */
/* golomb.c interleaved tables (verbatim values)                       */
/* ------------------------------------------------------------------ */
#include "golomb_tables_c.txt"

/* ------------------------------------------------------------------ */
/* constants                                                           */
/* ------------------------------------------------------------------ */
#define MKTAG(a, b, c, d) \
    ((a) | ((b) << 8) | ((c) << 16) | ((unsigned)(d) << 24))
#define AVERROR(e) (-(e))
#define AVERROR_INVALIDDATA AVERROR(MKTAG('I', 'N', 'D', 'A'))
#define AVERROR_EINVAL AVERROR(22)
#define AV_LOG_ERROR 16
#define AV_LOG_WARNING 24
#define AV_PICTURE_TYPE_B 3
#define MAX_NEG_CROP 1024
#define MB_TYPE_SEPARATE_DC 0x01000000u
#define IS_SEPARATE_DC(a) ((a) & MB_TYPE_SEPARATE_DC)
#define IS_INTRA(a) ((a) & 7)

static const uint16_t rv34_mb_max_sizes[6] = { 0x2F, 0x62, 0x18B, 0x62F, 0x18BF, 0x23FF };
static const uint8_t rv34_mb_bits_sizes[6] = { 6, 7, 9, 11, 13, 14 };

/* ------------------------------------------------------------------ */
/* stand-ins                                                           */
/* ------------------------------------------------------------------ */
static char g_log[4096];

static void av_log(void *avcl, int level, const char *fmt, ...)
{
    va_list ap;
    (void)avcl;
    (void)level;
    va_start(ap, fmt);
    vsnprintf(g_log, sizeof(g_log), fmt, ap);
    va_end(ap);
}

static void reset_log(void) { g_log[0] = 0; }

static inline int av_log2(unsigned v)
{
    return 31 - __builtin_clz(v | 1);
}

static inline int av_clip(int a, int amin, int amax)
{
    if (a < amin)
        return amin;
    if (a > amax)
        return amax;
    return a;
}

static uint8_t ff_crop_tab[256 + 2 * MAX_NEG_CROP];

static void init_crop_tab(void)
{
    int i;
    for (i = 0; i < 256 + 2 * MAX_NEG_CROP; i++) {
        int v = i - MAX_NEG_CROP;
        ff_crop_tab[i] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
}

/* GetBitContext -- checked-mode semantics, see module doc. */
typedef struct GetBitContext {
    const uint8_t *buffer;
    int buffer_len;
    int index;
    int size_in_bits;
    int size_in_bits_plus8;
} GetBitContext;

static inline uint32_t gb_cache_be(const GetBitContext *gb)
{
    int byte_pos = gb->index >> 3;
    unsigned shift = (unsigned)(gb->index & 7);
    uint64_t v = 0;
    int k;
    for (k = 0; k < 8; k++) {
        int i = byte_pos + k;
        uint8_t b = (i >= 0 && i < gb->buffer_len) ? gb->buffer[i] : 0;
        v |= (uint64_t)b << (56 - 8 * k);
    }
    return (uint32_t)((v << shift) >> 32);
}

static inline void gb_skip_counter(GetBitContext *gb, int n)
{
    int next = gb->index + n;
    gb->index = next < gb->size_in_bits_plus8 ? next : gb->size_in_bits_plus8;
}

static inline void skip_bits_long(GetBitContext *gb, int n)
{
    int lo = -gb->index;
    int hi = gb->size_in_bits_plus8 - gb->index;
    int clamped = n < lo ? lo : (n > hi ? hi : n);
    gb->index += clamped;
}

static inline uint32_t show_bits(GetBitContext *gb, int n)
{
    return n == 32 ? gb_cache_be(gb) : (gb_cache_be(gb) >> (32 - n));
}

static inline uint32_t show_bits_long(GetBitContext *gb, int n)
{
    return show_bits(gb, n);
}

static inline uint32_t get_bits(GetBitContext *gb, int n)
{
    uint32_t tmp;
    if (n <= 0)
        return 0;
    tmp = show_bits(gb, n);
    gb_skip_counter(gb, n);
    return tmp;
}

static inline uint32_t get_bits1(GetBitContext *gb)
{
    return get_bits(gb, 1);
}

static inline void skip_bits1(GetBitContext *gb)
{
    gb_skip_counter(gb, 1);
}

static inline int get_bits_left(const GetBitContext *gb)
{
    return gb->size_in_bits - gb->index;
}

static inline int get_bits_count(const GetBitContext *gb)
{
    return gb->index;
}

static inline void init_get_bits(GetBitContext *gb, const uint8_t *buf, int len)
{
    gb->buffer = buf;
    gb->buffer_len = len;
    gb->index = 0;
    gb->size_in_bits = len * 8;
    gb->size_in_bits_plus8 = gb->size_in_bits + 8;
}

/* get_interleaved_ue_golomb -- CACHED_BITSTREAM_READER branch, verbatim. */
static inline unsigned get_interleaved_ue_golomb(GetBitContext *gb)
{
    uint32_t buf;

    buf = show_bits_long(gb, 32);

    if (buf & 0xAA800000) {
        buf >>= 32 - 8;
        skip_bits_long(gb, ff_interleaved_golomb_vlc_len[buf]);

        return ff_interleaved_ue_golomb_vlc_code[buf];
    } else {
        unsigned ret = 1;

        do {
            buf >>= 32 - 8;
            skip_bits_long(gb, (ff_interleaved_golomb_vlc_len[buf] < 8) ? ff_interleaved_golomb_vlc_len[buf] : 8);

            if (ff_interleaved_golomb_vlc_len[buf] != 9) {
                ret <<= (ff_interleaved_golomb_vlc_len[buf] - 1) >> 1;
                ret |= ff_interleaved_dirac_golomb_vlc_code[buf];
                break;
            }
            ret = (ret << 4) | ff_interleaved_dirac_golomb_vlc_code[buf];
            buf = show_bits_long(gb, 32);
        } while (get_bits_left(gb) > 0);

        return ret - 1;
    }
}

/* ------------------------------------------------------------------ */
/* context stand-ins (field subsets, C-body-compatible layout)         */
/* ------------------------------------------------------------------ */
typedef struct AVCodecContext {
    const uint8_t *extradata;
    int extradata_size;
    int coded_width;
    int coded_height;
    void *priv_data;
} AVCodecContext;

typedef struct MPVWorkPicture {
    uint8_t *data[3];
    int8_t *qscale_table;
    uint32_t *mb_type;
} MPVWorkPicture;

typedef struct MpegEncContext {
    AVCodecContext *avctx;
    int width;
    int height;
    int mb_width;
    int mb_height;
    int mb_stride;
    int linesize;
    int uvlinesize;
    int pict_type;
    MPVWorkPicture cur_pic;
} MpegEncContext;

typedef struct SliceInfo {
    int type;
    int quant;
    int vlc_set;
    int start;
    int end;
    int width;
    int height;
    int pts;
} SliceInfo;

typedef struct RV34DecContext {
    MpegEncContext s;
    GetBitContext gb;
    int8_t *intra_types_hist;
    int8_t *intra_types;
    int intra_types_stride;
    const uint8_t *luma_dc_quant_i;
    const uint8_t *luma_dc_quant_p;
    SliceInfo si;
    int rv30;
    int max_rpr;
    int orig_width;
    int orig_height;
    uint16_t *cbp_luma;
    uint8_t *cbp_chroma;
    uint16_t *deblock_coefs;
    int rdsp;
    int (*parse_slice_header)(struct RV34DecContext *r, GetBitContext *gb, SliceInfo *si);
    int (*decode_mb_info)(struct RV34DecContext *r);
    int (*decode_intra_types)(struct RV34DecContext *r, GetBitContext *gb, int8_t *dst);
    void (*loop_filter)(struct RV34DecContext *r, int row);
} RV34DecContext;

static int ff_rv34_decode_init(AVCodecContext *avctx)
{
    (void)avctx;
    return 0;
}

static void ff_rv30dsp_init(int *c)
{
    (void)c;
}

/* ------------------------------------------------------------------ */
/* rv30data.h tables (verbatim)                                        */
/* ------------------------------------------------------------------ */
static const uint8_t rv30_luma_dc_quant[32] = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 22, 22, 23, 23, 23, 24, 24, 25, 25
};

static const uint8_t rv30_itype_code[9 * 9 * 2] = {
    0, 0, 0, 1, 1, 0, 1, 1, 0, 2, 2, 0, 0, 3, 3, 0, 1, 2,
    2, 1, 0, 4, 4, 0, 3, 1, 1, 3, 0, 5, 5, 0, 2, 2, 1, 4,
    4, 1, 0, 6, 3, 2, 1, 5, 2, 3, 5, 1, 6, 0, 0, 7, 4, 2,
    2, 4, 3, 3, 6, 1, 1, 6, 7, 0, 0, 8, 5, 2, 4, 3, 2, 5,
    3, 4, 1, 7, 4, 4, 7, 1, 8, 0, 6, 2, 3, 5, 5, 3, 2, 6,
    1, 8, 2, 7, 7, 2, 8, 1, 5, 4, 4, 5, 3, 6, 6, 3, 8, 2,
    4, 6, 5, 5, 6, 4, 2, 8, 7, 3, 3, 7, 6, 5, 5, 6, 7, 4,
    4, 7, 8, 3, 3, 8, 7, 5, 8, 4, 5, 7, 4, 8, 6, 6, 7, 6,
    5, 8, 8, 5, 6, 7, 8, 6, 7, 7, 6, 8, 8, 7, 7, 8, 8, 8,
};

static const uint8_t rv30_itype_from_context[900] = {
    0, 9, 9, 9, 9, 9, 9, 9, 9,
    0, 2, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9,
    2, 0, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9,

    0, 1, 9, 9, 9, 9, 9, 9, 9,
    0, 2, 1, 6, 4, 8, 5, 7, 3,
    1, 0, 2, 6, 5, 4, 3, 8, 7,
    2, 8, 0, 1, 7, 4, 3, 6, 5,
    2, 0, 1, 3, 8, 5, 4, 7, 6,
    2, 0, 1, 4, 6, 7, 8, 3, 5,
    0, 1, 5, 2, 6, 3, 8, 4, 7,
    0, 1, 6, 2, 4, 7, 5, 8, 3,
    2, 7, 0, 1, 4, 8, 6, 3, 5,
    2, 8, 0, 1, 7, 3, 4, 5, 6,

    1, 0, 9, 9, 9, 9, 9, 9, 9,
    1, 2, 5, 6, 3, 0, 4, 8, 7,
    1, 6, 2, 5, 3, 0, 4, 8, 7,
    2, 1, 7, 6, 8, 3, 5, 0, 4,
    1, 2, 5, 3, 6, 8, 4, 7, 0,
    1, 6, 2, 0, 4, 5, 8, 7, 3,
    1, 5, 2, 6, 3, 8, 4, 0, 7,
    1, 6, 0, 2, 4, 5, 7, 3, 8,
    2, 1, 7, 6, 0, 8, 5, 4, 3,
    1, 2, 7, 8, 3, 4, 5, 6, 0,

    9, 9, 9, 9, 9, 9, 9, 9, 9,
    0, 2, 1, 8, 7, 6, 5, 4, 3,
    1, 2, 0, 6, 5, 7, 4, 8, 3,
    2, 8, 7, 1, 0, 6, 4, 3, 5,
    2, 0, 8, 1, 3, 7, 5, 4, 6,
    2, 0, 4, 1, 7, 8, 6, 3, 5,
    2, 0, 1, 5, 8, 4, 6, 7, 3,
    2, 0, 6, 1, 4, 7, 8, 5, 3,
    2, 7, 8, 1, 0, 5, 4, 6, 3,
    2, 8, 7, 1, 0, 4, 3, 6, 5,

    9, 9, 9, 9, 9, 9, 9, 9, 9,
    0, 2, 1, 3, 5, 8, 6, 4, 7,
    1, 0, 2, 5, 3, 6, 4, 8, 7,
    2, 8, 1, 0, 3, 5, 7, 6, 4,
    3, 2, 5, 8, 1, 4, 6, 7, 0,
    4, 2, 0, 6, 1, 5, 8, 3, 7,
    5, 3, 1, 2, 8, 6, 4, 0, 7,
    1, 6, 0, 2, 4, 5, 8, 3, 7,
    2, 7, 0, 1, 5, 4, 8, 6, 3,
    2, 8, 3, 5, 1, 0, 7, 6, 4,

    9, 9, 9, 9, 9, 9, 9, 9, 9,
    2, 0, 6, 1, 4, 7, 5, 8, 3,
    1, 6, 2, 0, 4, 5, 3, 7, 8,
    2, 8, 7, 6, 4, 0, 1, 5, 3,
    4, 2, 1, 0, 6, 8, 3, 5, 7,
    4, 2, 6, 0, 1, 5, 7, 8, 3,
    1, 2, 5, 0, 6, 3, 4, 7, 8,
    6, 4, 0, 1, 2, 7, 5, 3, 8,
    2, 7, 4, 6, 0, 1, 8, 5, 3,
    2, 8, 7, 4, 6, 1, 3, 5, 0,

    9, 9, 9, 9, 9, 9, 9, 9, 9,
    5, 1, 2, 3, 6, 8, 0, 4, 7,
    1, 5, 6, 3, 2, 0, 4, 8, 7,
    2, 1, 5, 3, 6, 8, 7, 4, 0,
    5, 3, 1, 2, 6, 8, 4, 7, 0,
    1, 6, 2, 4, 5, 8, 0, 3, 7,
    5, 1, 3, 6, 2, 0, 8, 4, 7,
    1, 6, 5, 2, 0, 4, 3, 7, 8,
    2, 7, 1, 6, 5, 0, 8, 3, 4,
    2, 5, 1, 3, 6, 8, 4, 0, 7,

    9, 9, 9, 9, 9, 9, 9, 9, 9,
    1, 6, 2, 0, 5, 4, 3, 7, 8,
    1, 6, 5, 4, 2, 3, 0, 7, 8,
    2, 1, 6, 7, 4, 8, 5, 3, 0,
    2, 1, 6, 5, 8, 4, 3, 0, 7,
    6, 4, 1, 2, 0, 5, 7, 8, 3,
    1, 6, 5, 2, 3, 0, 4, 8, 7,
    6, 1, 4, 0, 2, 7, 5, 3, 8,
    2, 7, 4, 6, 1, 5, 0, 8, 3,
    2, 1, 6, 8, 4, 7, 3, 5, 0,

    9, 9, 9, 9, 9, 9, 9, 9, 9,
    2, 0, 4, 7, 6, 1, 8, 5, 3,
    6, 1, 2, 0, 4, 7, 5, 8, 3,
    2, 7, 8, 0, 1, 6, 4, 3, 5,
    2, 4, 0, 8, 3, 1, 7, 6, 5,
    4, 2, 7, 0, 6, 1, 8, 5, 3,
    2, 1, 0, 8, 5, 6, 7, 4, 3,
    2, 6, 4, 1, 7, 0, 5, 8, 3,
    2, 7, 4, 0, 8, 6, 1, 5, 3,
    2, 8, 7, 4, 1, 0, 3, 6, 5,

    9, 9, 9, 9, 9, 9, 9, 9, 9,
    2, 0, 8, 1, 3, 4, 6, 5, 7,
    1, 2, 0, 6, 8, 5, 7, 3, 4,
    2, 8, 7, 1, 0, 3, 6, 5, 4,
    8, 3, 2, 5, 1, 0, 4, 7, 6,
    2, 0, 4, 8, 5, 1, 7, 6, 3,
    2, 1, 0, 8, 5, 3, 6, 4, 7,
    2, 1, 6, 0, 8, 4, 5, 7, 3,
    2, 7, 8, 4, 0, 6, 1, 5, 3,
    2, 8, 3, 0, 7, 4, 1, 6, 5,
};

static const uint8_t rv30_loop_filt_lim[32] = {
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5
};

/* ------------------------------------------------------------------ */
/* VERBATIM rv34.c: ff_rv34_get_start_offset                           */
/* ------------------------------------------------------------------ */
int ff_rv34_get_start_offset(GetBitContext *gb, int mb_size)
{
    int i;
    for (i = 0; i < 5; i++)
        if (rv34_mb_max_sizes[i] >= mb_size - 1)
            break;
    return get_bits(gb, rv34_mb_bits_sizes[i]);
}

/* ------------------------------------------------------------------ */
/* VERBATIM rv30.c                                                     */
/* ------------------------------------------------------------------ */
static int rv30_parse_slice_header(RV34DecContext *r, GetBitContext *gb, SliceInfo *si)
{
    AVCodecContext *avctx = r->s.avctx;
    int w = r->s.width, h = r->s.height;
    int mb_size;
    int rpr;

    memset(si, 0, sizeof(SliceInfo));
    if (get_bits(gb, 3))
        return -1;
    si->type = get_bits(gb, 2);
    if (si->type == 1) si->type = 0;
    if (get_bits1(gb))
        return -1;
    si->quant = get_bits(gb, 5);
    skip_bits1(gb);
    si->pts = get_bits(gb, 13);
    rpr = get_bits(gb, av_log2(r->max_rpr) + 1);
    if (rpr) {
        if (rpr > r->max_rpr) {
            av_log(avctx, AV_LOG_ERROR, "rpr too large\n");
            return AVERROR_INVALIDDATA;
        }

        if (avctx->extradata_size < rpr * 2 + 8) {
            av_log(avctx, AV_LOG_ERROR,
                   "Insufficient extradata - need at least %d bytes, got %d\n",
                   8 + rpr * 2, avctx->extradata_size);
            return AVERROR(EINVAL);
        }

        w = r->s.avctx->extradata[6 + rpr * 2] << 2;
        h = r->s.avctx->extradata[7 + rpr * 2] << 2;
    } else {
        w = r->orig_width;
        h = r->orig_height;
    }
    si->width = w;
    si->height = h;
    mb_size = ((w + 15) >> 4) * ((h + 15) >> 4);
    si->start = ff_rv34_get_start_offset(gb, mb_size);
    skip_bits1(gb);
    return 0;
}

static int rv30_decode_intra_types(RV34DecContext *r, GetBitContext *gb, int8_t *dst)
{
    int i, j, k;

    for (i = 0; i < 4; i++, dst += r->intra_types_stride - 4) {
        for (j = 0; j < 4; j += 2) {
            unsigned code = get_interleaved_ue_golomb(gb) << 1;
            if (code > 80U * 2U) {
                av_log(r->s.avctx, AV_LOG_ERROR, "Incorrect intra prediction code\n");
                return -1;
            }
            for (k = 0; k < 2; k++) {
                int A = dst[-r->intra_types_stride] + 1;
                int B = dst[-1] + 1;
                *dst++ = rv30_itype_from_context[A * 90 + B * 9 + rv30_itype_code[code + k]];
                if (dst[-1] == 9) {
                    av_log(r->s.avctx, AV_LOG_ERROR, "Incorrect intra prediction mode\n");
                    return -1;
                }
            }
        }
    }
    return 0;
}

static int rv30_decode_mb_info(RV34DecContext *r)
{
    static const int rv30_p_types[6] = { 6, 2, 3, -1, 0, 1 };
    static const int rv30_b_types[6] = { 6, 7, 4, 5, 0, 1 };
    MpegEncContext *s = &r->s;
    GetBitContext *const gb = &r->gb;
    unsigned code = get_interleaved_ue_golomb(gb);

    if (code > 11) {
        av_log(s->avctx, AV_LOG_ERROR, "Incorrect MB type code\n");
        return -1;
    }
    if (code > 5) {
        av_log(s->avctx, AV_LOG_ERROR, "dquant needed\n");
        code -= 6;
    }
    if (s->pict_type != AV_PICTURE_TYPE_B)
        return rv30_p_types[code];
    else
        return rv30_b_types[code];
}

static inline void rv30_weak_loop_filter(uint8_t *src, const int step,
                                         const int stride, const int lim)
{
    const uint8_t *cm = ff_crop_tab + MAX_NEG_CROP;
    int i, diff;

    for (i = 0; i < 4; i++) {
        diff = ((src[-2 * step] - src[1 * step]) - (src[-1 * step] - src[0 * step]) * 4) >> 3;
        diff = av_clip(diff, -lim, lim);
        src[-1 * step] = cm[src[-1 * step] + diff];
        src[0 * step] = cm[src[0 * step] - diff];
        src += stride;
    }
}

static void rv30_loop_filter(RV34DecContext *r, int row)
{
    MpegEncContext *s = &r->s;
    int mb_pos, mb_x;
    int i, j, k;
    uint8_t *Y, *C;
    int loc_lim, cur_lim, left_lim = 0, top_lim = 0;

    mb_pos = row * s->mb_stride;
    for (mb_x = 0; mb_x < s->mb_width; mb_x++, mb_pos++) {
        int mbtype = s->cur_pic.mb_type[mb_pos];
        if (IS_INTRA(mbtype) || IS_SEPARATE_DC(mbtype))
            r->deblock_coefs[mb_pos] = 0xFFFF;
        if (IS_INTRA(mbtype))
            r->cbp_chroma[mb_pos] = 0xFF;
    }

    mb_pos = row * s->mb_stride;
    for (mb_x = 0; mb_x < s->mb_width; mb_x++, mb_pos++) {
        cur_lim = rv30_loop_filt_lim[s->cur_pic.qscale_table[mb_pos]];
        if (mb_x)
            left_lim = rv30_loop_filt_lim[s->cur_pic.qscale_table[mb_pos - 1]];
        for (j = 0; j < 16; j += 4) {
            Y = s->cur_pic.data[0] + mb_x * 16 + (row * 16 + j) * s->linesize + 4 * !mb_x;
            for (i = !mb_x; i < 4; i++, Y += 4) {
                int ij = i + j;
                loc_lim = 0;
                if (r->deblock_coefs[mb_pos] & (1 << ij))
                    loc_lim = cur_lim;
                else if (!i && r->deblock_coefs[mb_pos - 1] & (1 << (ij + 3)))
                    loc_lim = left_lim;
                else if (i && r->deblock_coefs[mb_pos] & (1 << (ij - 1)))
                    loc_lim = cur_lim;
                if (loc_lim)
                    rv30_weak_loop_filter(Y, 1, s->linesize, loc_lim);
            }
        }
        for (k = 0; k < 2; k++) {
            int cur_cbp, left_cbp = 0;
            cur_cbp = (r->cbp_chroma[mb_pos] >> (k * 4)) & 0xF;
            if (mb_x)
                left_cbp = (r->cbp_chroma[mb_pos - 1] >> (k * 4)) & 0xF;
            for (j = 0; j < 8; j += 4) {
                C = s->cur_pic.data[k + 1] + mb_x * 8 + (row * 8 + j) * s->uvlinesize + 4 * !mb_x;
                for (i = !mb_x; i < 2; i++, C += 4) {
                    int ij = i + (j >> 1);
                    loc_lim = 0;
                    if (cur_cbp & (1 << ij))
                        loc_lim = cur_lim;
                    else if (!i && left_cbp & (1 << (ij + 1)))
                        loc_lim = left_lim;
                    else if (i && cur_cbp & (1 << (ij - 1)))
                        loc_lim = cur_lim;
                    if (loc_lim)
                        rv30_weak_loop_filter(C, 1, s->uvlinesize, loc_lim);
                }
            }
        }
    }
    mb_pos = row * s->mb_stride;
    for (mb_x = 0; mb_x < s->mb_width; mb_x++, mb_pos++) {
        cur_lim = rv30_loop_filt_lim[s->cur_pic.qscale_table[mb_pos]];
        if (row)
            top_lim = rv30_loop_filt_lim[s->cur_pic.qscale_table[mb_pos - s->mb_stride]];
        for (j = 4 * !row; j < 16; j += 4) {
            Y = s->cur_pic.data[0] + mb_x * 16 + (row * 16 + j) * s->linesize;
            for (i = 0; i < 4; i++, Y += 4) {
                int ij = i + j;
                loc_lim = 0;
                if (r->deblock_coefs[mb_pos] & (1 << ij))
                    loc_lim = cur_lim;
                else if (!j && r->deblock_coefs[mb_pos - s->mb_stride] & (1 << (ij + 12)))
                    loc_lim = top_lim;
                else if (j && r->deblock_coefs[mb_pos] & (1 << (ij - 4)))
                    loc_lim = cur_lim;
                if (loc_lim)
                    rv30_weak_loop_filter(Y, s->linesize, 1, loc_lim);
            }
        }
        for (k = 0; k < 2; k++) {
            int cur_cbp, top_cbp = 0;
            cur_cbp = (r->cbp_chroma[mb_pos] >> (k * 4)) & 0xF;
            if (row)
                top_cbp = (r->cbp_chroma[mb_pos - s->mb_stride] >> (k * 4)) & 0xF;
            for (j = 4 * !row; j < 8; j += 4) {
                C = s->cur_pic.data[k + 1] + mb_x * 8 + (row * 8 + j) * s->uvlinesize;
                for (i = 0; i < 2; i++, C += 4) {
                    int ij = i + (j >> 1);
                    loc_lim = 0;
                    if (r->cbp_chroma[mb_pos] & (1 << ij))
                        loc_lim = cur_lim;
                    else if (!j && top_cbp & (1 << (ij + 2)))
                        loc_lim = top_lim;
                    else if (j && cur_cbp & (1 << (ij - 2)))
                        loc_lim = cur_lim;
                    if (loc_lim)
                        rv30_weak_loop_filter(C, s->uvlinesize, 1, loc_lim);
                }
            }
        }
    }
}

static int rv30_decode_init(AVCodecContext *avctx)
{
    RV34DecContext *r = avctx->priv_data;
    int ret;

    r->orig_width = avctx->coded_width;
    r->orig_height = avctx->coded_height;

    if (avctx->extradata_size < 2) {
        av_log(avctx, AV_LOG_ERROR, "Extradata is too small.\n");
        return AVERROR(EINVAL);
    }
    r->rv30 = 1;
    if ((ret = ff_rv34_decode_init(avctx)) < 0)
        return ret;

    r->max_rpr = avctx->extradata[1] & 7;
    if (avctx->extradata_size < 2 * r->max_rpr + 8) {
        av_log(avctx, AV_LOG_WARNING, "Insufficient extradata - need at least %d bytes, got %d\n",
               2 * r->max_rpr + 8, avctx->extradata_size);
    }

    r->parse_slice_header = rv30_parse_slice_header;
    r->decode_intra_types = rv30_decode_intra_types;
    r->decode_mb_info = rv30_decode_mb_info;
    r->loop_filter = rv30_loop_filter;
    r->luma_dc_quant_i = rv30_luma_dc_quant;
    r->luma_dc_quant_p = rv30_luma_dc_quant;
    ff_rv30dsp_init(&r->rdsp);
    return 0;
}

/* ------------------------------------------------------------------ */
/* hashing / transcript helpers                                        */
/* ------------------------------------------------------------------ */
static uint64_t fnv1a(uint64_t h, const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    size_t i;
    for (i = 0; i < n; i++) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint64_t fnv_u32(uint64_t h, uint32_t v) { return fnv1a(h, &v, 4); }
static uint64_t fnv_i32(uint64_t h, int32_t v) { return fnv1a(h, &v, 4); }

static uint32_t lcg_next(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s;
}

static void hex_bytes(char *out, const uint8_t *p, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++)
        sprintf(out + 2 * i, "%02x", p[i]);
    out[2 * n] = 0;
}

static int g_raw;

static void emit(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
}

/* ------------------------------------------------------------------ */
/* case battery                                                        */
/* ------------------------------------------------------------------ */

/* ---- rv30_weak_loop_filter ---- */
#define WLF_BUFSZ 1024
#define WLF_PAD 64

static void wlf_case(uint32_t cno, int step, int stride, int lim, uint32_t seed, int raw)
{
    uint8_t buf[WLF_BUFSZ];
    uint32_t s = seed;
    int i;
    uint64_t h;
    char hex[WLF_BUFSZ * 2 + 1];
    for (i = 0; i < WLF_BUFSZ; i++)
        buf[i] = (uint8_t)lcg_next(&s);
    reset_log();
    rv30_weak_loop_filter(buf + WLF_PAD, step, stride, lim);
    h = 14695981039346656037ull;
    h = fnv1a(h, buf, WLF_BUFSZ);
    if (g_raw) {
        if (raw) {
            hex_bytes(hex, buf, WLF_BUFSZ);
            emit("raw wlf c=%u step=%d stride=%d lim=%d buf=%s", cno, step, stride, lim, hex);
        }
    } else {
        emit("wlf c=%u step=%d stride=%d lim=%d fnv=%016llx b0=%02x%02x%02x%02x last=%02x%02x%02x%02x",
             cno, step, stride, lim, (unsigned long long)h,
             buf[WLF_PAD], buf[WLF_PAD + 1], buf[WLF_PAD + 2], buf[WLF_PAD + 3],
             buf[WLF_PAD + 3 * stride], buf[WLF_PAD + 3 * stride + 1],
             buf[WLF_PAD + 3 * stride + 2], buf[WLF_PAD + 3 * stride + 3]);
    }
}

static void run_wlf(void)
{
    static const int steps[] = { 1, 2, 4 };
    static const int strides[] = { 1, 16, 64 };
    static const int lims[] = { 0, 1, 3, 5 };
    uint32_t cno = 0;
    int a, b, c;
    for (a = 0; a < 3; a++)
        for (b = 0; b < 3; b++)
            for (c = 0; c < 4; c++) {
                uint32_t seed = 0x1000u + cno;
                int raw = cno < 4;
                wlf_case(cno, steps[a], strides[b], lims[c], seed, raw);
                cno++;
            }
    for (a = 0; a < 40; a++) {
        uint32_t h = 0x9E3779B9u ^ (0x51ED270Bu + a);
        int step = 1 + (h % 8);
        int stride = 1 + ((h >> 8) % 64);
        int lim = (int)((h >> 16) % 6);
        wlf_case(cno, step, stride, lim, 0x51ED270Bu + a, a < 2);
        cno++;
    }
}

/* ---- rv30_decode_intra_types ---- */
#define DIT_HIST 512

static void dit_case(uint32_t cno, int stride, int dst_pos, const uint8_t *bits, int nbits, uint32_t seed, int raw)
{
    RV34DecContext r;
    int8_t hist[DIT_HIST];
    uint32_t s = seed;
    int i;
    uint64_t h;
    GetBitContext gb;
    int ret;
    char hex[DIT_HIST * 2 + 1];
    char bhex[512];
    memset(&r, 0, sizeof(r));
    r.intra_types_stride = stride;
    r.s.avctx = &(AVCodecContext){ 0 };
    /* In-range history (-1..8): the real RV34 caller only produces intra
     * types in this range; arbitrary bytes would make the C context-table
     * lookup read out of bounds (UB) and the Rust port panic. */
    for (i = 0; i < DIT_HIST; i++)
        hist[i] = (int8_t)(lcg_next(&s) % 10 - 1);
    init_get_bits(&gb, bits, nbits);
    reset_log();
    ret = rv30_decode_intra_types(&r, &gb, hist + dst_pos);
    h = 14695981039346656037ull;
    h = fnv1a(h, hist, sizeof(hist));
    h = fnv_i32(h, (int32_t)ret);
    h = fnv_i32(h, gb.index);
    if (g_raw) {
        if (raw) {
            hex_bytes(hex, (const uint8_t *)hist, DIT_HIST);
            hex_bytes(bhex, bits, nbits);
            emit("raw dit c=%u stride=%d dst_pos=%d nbits=%d bits=%s ret=%d idx=%d hist=%s",
                 cno, stride, dst_pos, nbits, bhex, ret, gb.index, hex);
        }
    } else {
        emit("dit c=%u stride=%d dst_pos=%d nbits=%d ret=%d idx=%d fnv=%016llx b0=%02x%02x last=%02x%02x log=%s",
             cno, stride, dst_pos, nbits, ret, gb.index, (unsigned long long)h,
             (uint8_t)hist[dst_pos], (uint8_t)hist[dst_pos + 1],
             (uint8_t)hist[dst_pos + 15], (uint8_t)hist[dst_pos + 16],
             g_log);
    }
}

/* Targeted dit case with an explicit history (for hand-computed KATs). */
static void dit_hist_case(uint32_t cno, int stride, int dst_pos, const int8_t *hist_in, int hist_len,
                          const uint8_t *bits, int nbits, int raw)
{
    RV34DecContext r;
    int8_t hist[DIT_HIST];
    uint64_t h;
    GetBitContext gb;
    int ret;
    char hex[DIT_HIST * 2 + 1];
    char bhex[512];
    memset(&r, 0, sizeof(r));
    r.intra_types_stride = stride;
    r.s.avctx = &(AVCodecContext){ 0 };
    memset(hist, -1, sizeof(hist));
    memcpy(hist, hist_in, hist_len);
    init_get_bits(&gb, bits, nbits);
    reset_log();
    ret = rv30_decode_intra_types(&r, &gb, hist + dst_pos);
    h = 14695981039346656037ull;
    h = fnv1a(h, hist, sizeof(hist));
    h = fnv_i32(h, (int32_t)ret);
    h = fnv_i32(h, gb.index);
    if (g_raw) {
        if (raw) {
            hex_bytes(hex, (const uint8_t *)hist, DIT_HIST);
            hex_bytes(bhex, bits, nbits);
            emit("raw dit c=%u stride=%d dst_pos=%d nbits=%d bits=%s ret=%d idx=%d hist=%s",
                 cno, stride, dst_pos, nbits, bhex, ret, gb.index, hex);
        }
    } else {
        emit("dit c=%u stride=%d dst_pos=%d nbits=%d ret=%d idx=%d fnv=%016llx b0=%02x%02x last=%02x%02x log=%s",
             cno, stride, dst_pos, nbits, ret, gb.index, (unsigned long long)h,
             (uint8_t)hist[dst_pos], (uint8_t)hist[dst_pos + 1],
             (uint8_t)hist[dst_pos + 15], (uint8_t)hist[dst_pos + 16],
             g_log);
    }
}

static void run_dit(void)
{
    static const int strides[] = { 8, 12, 16, 20, 32 };
    uint8_t bits[128];
    uint32_t cno = 0;
    int a, t;
    for (a = 0; a < 5; a++) {
        int stride = strides[a];
        for (t = 0; t < 12; t++) {
            uint32_t seed = 0xABCDEF01u + cno;
            uint32_t s = seed;
            int i;
            for (i = 0; i < 128; i++)
                bits[i] = (uint8_t)lcg_next(&s);
            dit_case(cno, stride, stride * 4 + 4, bits, 128, seed, t < 2);
            cno++;
        }
    }
    for (t = 0; t < 10; t++) {
        int nbits = 1 + t * 7;
        memset(bits, t & 1 ? 0xFF : 0x00, sizeof(bits));
        dit_case(cno, 16, 68, bits, nbits, 0x1234u + t, t < 2);
        cno++;
    }
    /* Targeted: all-zero history except above/left of the first cell.
     * bits is a 4-byte 0xFF buffer (8 ue(0) codes = 8 bits consumed). */
    {
        int8_t h[DIT_HIST];
        int i;
        for (i = 0; i < DIT_HIST; i++) h[i] = 0;
        h[28] = 1; h[35] = 1;
        memset(bits, 0xFF, 4);
        dit_hist_case(cno++, 8, 36, h, DIT_HIST, bits, 4, 1);
        /* all -1 history (unavailable neighbours) */
        for (i = 0; i < DIT_HIST; i++) h[i] = -1;
        dit_hist_case(cno++, 8, 36, h, DIT_HIST, bits, 4, 1);
        /* all 8 history */
        for (i = 0; i < DIT_HIST; i++) h[i] = 8;
        dit_hist_case(cno++, 8, 36, h, DIT_HIST, bits, 4, 0);
    }
}

/* ---- rv30_decode_mb_info ---- */
static void dmb_case(uint32_t cno, int pict_type, const uint8_t *bits, int nbits, int raw)
{
    RV34DecContext r;
    GetBitContext gb;
    int ret;
    uint64_t h;
    memset(&r, 0, sizeof(r));
    r.s.pict_type = pict_type;
    r.s.avctx = &(AVCodecContext){ 0 };
    init_get_bits(&gb, bits, nbits);
    r.gb = gb;
    reset_log();
    ret = rv30_decode_mb_info(&r);
    h = 14695981039346656037ull;
    h = fnv_i32(h, (int32_t)ret);
    h = fnv_i32(h, r.gb.index);
    if (g_raw) {
        if (raw) {
            char hex[512];
            hex_bytes(hex, bits, nbits);
            emit("raw dmb c=%u pict=%d nbits=%d bits=%s ret=%d idx=%d", cno, pict_type, nbits, hex, ret, r.gb.index);
        }
    } else {
        emit("dmb c=%u pict=%d nbits=%d ret=%d idx=%d fnv=%016llx log=%s",
             cno, pict_type, nbits, ret, r.gb.index, (unsigned long long)h, g_log);
    }
}

static void run_dmb(void)
{
    uint8_t bits[64];
    uint32_t cno = 0;
    int t, p;
    for (p = 1; p <= 3; p++) {
        for (t = 0; t < 12; t++) {
            uint32_t s = 0xFEEDFACEu + cno;
            int i;
            for (i = 0; i < 64; i++)
                bits[i] = (uint8_t)lcg_next(&s);
            dmb_case(cno++, p, bits, 64, t < 1);
        }
    }
    for (t = 0; t < 6; t++) {
        int nbits = 1 + t * 5;
        memset(bits, 0, sizeof(bits));
        dmb_case(cno++, 2, bits, nbits, t < 2);
        memset(bits, 0xFF, sizeof(bits));
        dmb_case(cno++, 3, bits, nbits, 0);
    }
}

/* ---- rv30_parse_slice_header ---- */
static void psh_case(uint32_t cno, int max_rpr, int orig_w, int orig_h,
                     const uint8_t *extra, int extra_size,
                     const uint8_t *bits, int nbits, int raw)
{
    RV34DecContext r;
    AVCodecContext avctx;
    GetBitContext gb;
    SliceInfo si;
    int ret;
    uint64_t h;
    memset(&r, 0, sizeof(r));
    memset(&avctx, 0, sizeof(avctx));
    avctx.extradata = extra;
    avctx.extradata_size = extra_size;
    avctx.coded_width = orig_w;
    avctx.coded_height = orig_h;
    r.s.avctx = &avctx;
    r.max_rpr = max_rpr;
    r.orig_width = orig_w;
    r.orig_height = orig_h;
    r.s.width = orig_w;
    r.s.height = orig_h;
    init_get_bits(&gb, bits, nbits);
    memset(&si, 0xAA, sizeof(si));
    reset_log();
    ret = rv30_parse_slice_header(&r, &gb, &si);
    h = 14695981039346656037ull;
    h = fnv_i32(h, (int32_t)ret);
    h = fnv_i32(h, gb.index);
    h = fnv_i32(h, si.type);
    h = fnv_i32(h, si.quant);
    h = fnv_i32(h, si.vlc_set);
    h = fnv_i32(h, si.start);
    h = fnv_i32(h, si.end);
    h = fnv_i32(h, si.width);
    h = fnv_i32(h, si.height);
    h = fnv_i32(h, si.pts);
    if (g_raw) {
        if (raw) {
            char hex[512];
            hex_bytes(hex, bits, nbits);
            emit("raw psh c=%u max_rpr=%d orig=%dx%d extra_size=%d nbits=%d bits=%s ret=%d idx=%d type=%d quant=%d start=%d w=%d h=%d pts=%d",
                 cno, max_rpr, orig_w, orig_h, extra_size, nbits, hex, ret, gb.index, si.type, si.quant, si.start, si.width, si.height, si.pts);
        }
    } else {
        emit("psh c=%u max_rpr=%d orig=%dx%d extra_size=%d nbits=%d ret=%d idx=%d type=%d quant=%d start=%d w=%d h=%d pts=%d fnv=%016llx log=%s",
             cno, max_rpr, orig_w, orig_h, extra_size, nbits, ret, gb.index, si.type, si.quant, si.start, si.width, si.height, si.pts, (unsigned long long)h, g_log);
    }
}

/* craft a slice-header bitstream: 3 zero bits, type(2), 1 zero bit,
 * quant(5), skip(1), pts(13), rpr(av_log2(max_rpr)+1), 6 start bits, 1 bit.
 * Returns the buffer byte length (the value init_get_bits takes). */
static int craft_psh(uint8_t *out, int type, int quant, int pts, int rpr, int max_rpr, int start, int nbits)
{
    int bp = 0;
    int i;
    memset(out, 0, nbits);
#define W(v, n) do { for (i = 0; i < (n); i++) { int b = ((v) >> ((n) - 1 - i)) & 1; if (b) out[bp >> 3] |= 0x80 >> (bp & 7); bp++; } } while (0)
    W(0, 3);
    W(type, 2);
    W(0, 1);
    W(quant, 5);
    W(0, 1);
    W(pts, 13);
    W(rpr, av_log2(max_rpr) + 1);
    W(start, 6);
    W(0, 1);
#undef W
    return nbits;
}

static void run_psh(void)
{
    uint8_t bits[64];
    uint8_t extra[64];
    uint32_t cno = 0;
    int t, i;
    for (i = 0; i < 64; i++)
        extra[i] = (uint8_t)(0x40 + i);
    /* valid headers, rpr=0 */
    for (t = 0; t < 16; t++) {
        int nbits = craft_psh(bits, t & 3, t * 2, t * 137, 0, 0, t, 64);
        psh_case(cno++, 0, 320, 240, extra, 0, bits, nbits, t < 2);
    }
    /* rpr 1..7 valid with extradata */
    for (t = 1; t <= 7; t++) {
        int nbits = craft_psh(bits, 2, 10, 100, t, 7, 3, 64);
        psh_case(cno++, 7, 320, 240, extra, 64, bits, nbits, t < 2);
    }
    /* rpr > max_rpr: the rpr field is av_log2(max_rpr)+1 bits wide, so
     * pick max_rpr/rpr pairs where rpr genuinely exceeds max_rpr. */
    {
        int nbits = craft_psh(bits, 0, 0, 0, 1, 0, 0, 64); /* 1-bit field, rpr=1 > 0 */
        psh_case(cno++, 0, 320, 240, extra, 64, bits, nbits, 1);
        nbits = craft_psh(bits, 0, 0, 0, 3, 2, 0, 64); /* 2-bit field, rpr=3 > 2 */
        psh_case(cno++, 2, 320, 240, extra, 64, bits, nbits, 1);
        for (t = 5; t <= 7; t++) { /* 3-bit field, rpr=5..7 > 4 */
            nbits = craft_psh(bits, 0, 0, 0, t, 4, 0, 64);
            psh_case(cno++, 4, 320, 240, extra, 64, bits, nbits, t == 5);
        }
    }
    /* rpr <= max_rpr but extradata one byte short */
    for (t = 1; t <= 7; t++) {
        int nbits = craft_psh(bits, 0, 0, 0, t, 7, 0, 64);
        psh_case(cno++, 7, 320, 240, extra, 2 * t + 7, bits, nbits, t < 2);
    }
    /* first 3 bits nonzero -> -1 */
    for (t = 0; t < 8; t++) {
        memset(bits, 0, sizeof(bits));
        bits[0] = (uint8_t)(0x80 | (t << 4));
        psh_case(cno++, 0, 320, 240, extra, 0, bits, (int)sizeof(bits), t < 2);
    }
    /* the get_bits1 guard after type nonzero -> -1 */
    for (t = 0; t < 4; t++) {
        int nbits = craft_psh(bits, t, 0, 0, 0, 0, 0, 64);
        bits[0] |= 0x04;
        psh_case(cno++, 0, 320, 240, extra, 0, bits, nbits, t < 1);
    }
    /* random garbage */
    for (t = 0; t < 24; t++) {
        uint32_t s = 0xDEADBEEFu + cno;
        for (i = 0; i < 64; i++)
            bits[i] = (uint8_t)lcg_next(&s);
        psh_case(cno++, t % 8, 16 * (1 + t % 4), 16 * (1 + t % 3), extra, t % 32, bits, 64, t < 2);
    }
}

/* ---- ff_rv34_get_start_offset ---- */
static void gso_case(uint32_t cno, int mb_size, const uint8_t *bits, int nbits, int raw)
{
    GetBitContext gb;
    int ret;
    uint64_t h;
    init_get_bits(&gb, bits, nbits);
    reset_log();
    ret = ff_rv34_get_start_offset(&gb, mb_size);
    h = 14695981039346656037ull;
    h = fnv_i32(h, (int32_t)ret);
    h = fnv_i32(h, gb.index);
    if (g_raw) {
        if (raw) {
            char hex[256];
            hex_bytes(hex, bits, nbits);
            emit("raw gso c=%u mb_size=%d nbits=%d bits=%s ret=%d idx=%d", cno, mb_size, nbits, hex, ret, gb.index);
        }
    } else {
        emit("gso c=%u mb_size=%d nbits=%d ret=%d idx=%d fnv=%016llx", cno, mb_size, nbits, ret, gb.index, (unsigned long long)h);
    }
}

static void run_gso(void)
{
    static const int sizes[] = { 1, 2, 47, 48, 49, 98, 99, 100, 395, 396, 397,
                                 1583, 1584, 1585, 6399, 6400, 6401, 9215, 9216, 9217, 100000 };
    uint8_t bits[32];
    uint32_t cno = 0;
    int t, i;
    for (t = 0; t < 21; t++) {
        uint32_t s = 0xCAFEBABEu + t;
        for (i = 0; i < 32; i++)
            bits[i] = (uint8_t)lcg_next(&s);
        gso_case(cno++, sizes[t], bits, 32, t < 3);
    }
    for (t = 0; t < 12; t++) {
        uint32_t s = 0x0BADF00Du + t;
        for (i = 0; i < 32; i++)
            bits[i] = (uint8_t)lcg_next(&s);
        gso_case(cno++, 1 + (int)(lcg_next(&s) % 20000), bits, 1 + t, t < 2);
    }
}

/* ---- rv30_loop_filter ---- */
static void lf_case(uint32_t cno, int mb_w, int mb_h, int ls_pad, uint32_t seed, int raw)
{
    RV34DecContext r;
    MpegEncContext *s = &r.s;
    AVCodecContext avctx;
    int mb_stride = mb_w + 1;
    int linesize = mb_w * 16 + ls_pad;
    int uvlinesize = mb_w * 8 + ls_pad;
    int ysize = linesize * (mb_h * 16 + 16);
    int csize = uvlinesize * (mb_h * 8 + 8);
    uint8_t *Y = malloc(ysize);
    uint8_t *U = malloc(csize);
    uint8_t *V = malloc(csize);
    uint32_t *mb_type = malloc(sizeof(uint32_t) * mb_stride * mb_h);
    int8_t *qscale = malloc(mb_stride * mb_h);
    uint16_t *deblock = malloc(sizeof(uint16_t) * mb_stride * mb_h);
    uint8_t *cbp = malloc(mb_stride * mb_h);
    uint32_t rs = seed;
    int i, row;
    uint64_t h;
    static char hex[65536];
    static char mbhex[8192];
    static char qhex[8192];
    memset(&r, 0, sizeof(r));
    memset(&avctx, 0, sizeof(avctx));
    s->avctx = &avctx;
    s->mb_width = mb_w;
    s->mb_height = mb_h;
    s->mb_stride = mb_stride;
    s->linesize = linesize;
    s->uvlinesize = uvlinesize;
    s->width = mb_w * 16;
    s->height = mb_h * 16;
    for (i = 0; i < ysize; i++)
        Y[i] = (uint8_t)lcg_next(&rs);
    for (i = 0; i < csize; i++) {
        U[i] = (uint8_t)lcg_next(&rs);
        V[i] = (uint8_t)lcg_next(&rs);
    }
    for (i = 0; i < mb_stride * mb_h; i++) {
        uint32_t v = lcg_next(&rs);
        mb_type[i] = (v & 7) | ((v & 0x100) ? 0x01000000u : 0) | ((v >> 8) & 0xFFFF);
        qscale[i] = (int8_t)(lcg_next(&rs) & 31);
        deblock[i] = (uint16_t)lcg_next(&rs);
        cbp[i] = (uint8_t)lcg_next(&rs);
    }
    s->cur_pic.data[0] = Y;
    s->cur_pic.data[1] = U;
    s->cur_pic.data[2] = V;
    s->cur_pic.mb_type = mb_type;
    s->cur_pic.qscale_table = qscale;
    r.deblock_coefs = deblock;
    r.cbp_chroma = cbp;
    reset_log();
    for (row = 0; row < mb_h; row++)
        rv30_loop_filter(&r, row);
    h = 14695981039346656037ull;
    h = fnv1a(h, Y, ysize);
    h = fnv1a(h, U, csize);
    h = fnv1a(h, V, csize);
    h = fnv1a(h, deblock, sizeof(uint16_t) * mb_stride * mb_h);
    h = fnv1a(h, cbp, mb_stride * mb_h);
    if (g_raw) {
        if (raw) {
            hex_bytes(hex, Y, ysize);
            emit("raw lf c=%u mb=%dx%d pad=%d Y=%s", cno, mb_w, mb_h, ls_pad, hex);
            hex_bytes(hex, U, csize);
            emit("raw lf c=%u U=%s", cno, hex);
            hex_bytes(hex, V, csize);
            emit("raw lf c=%u V=%s", cno, hex);
            {
                char *p = hex;
                for (i = 0; i < mb_stride * mb_h; i++)
                    p += sprintf(p, "%04x", deblock[i]);
                emit("raw lf c=%u deblock=%s", cno, hex);
            }
            hex_bytes(hex, cbp, mb_stride * mb_h);
            emit("raw lf c=%u cbp=%s", cno, hex);
            {
                char *p = mbhex;
                for (i = 0; i < mb_stride * mb_h; i++)
                    p += sprintf(p, "%08x", mb_type[i]);
                emit("raw lf c=%u mb_type=%s", cno, mbhex);
            }
            {
                char *p = qhex;
                for (i = 0; i < mb_stride * mb_h; i++)
                    p += sprintf(p, "%02x", (uint8_t)qscale[i]);
                emit("raw lf c=%u qscale=%s", cno, qhex);
            }
        }
    } else {
        emit("lf c=%u mb=%dx%d pad=%d fnv=%016llx b0=%02x%02x last=%02x%02x",
             cno, mb_w, mb_h, ls_pad, (unsigned long long)h,
             Y[0], Y[1], Y[ysize - 2], Y[ysize - 1]);
    }
    free(Y);
    free(U);
    free(V);
    free(mb_type);
    free(qscale);
    free(deblock);
    free(cbp);
}

static void run_lf(void)
{
    static const int shapes[][2] = { { 1, 1 }, { 2, 2 }, { 3, 2 }, { 4, 4 }, { 1, 3 }, { 5, 1 } };
    uint32_t cno = 0;
    int a, t;
    for (a = 0; a < 6; a++) {
        for (t = 0; t < 6; t++) {
            uint32_t seed = 0x1234u + cno;
            int raw = (a == 0 && t == 0) || (a == 1 && t == 0);
            lf_case(cno, shapes[a][0], shapes[a][1], t, seed, raw);
            cno++;
        }
    }
    for (t = 0; t < 10; t++) {
        int mb_w = 1 + t % 5;
        int mb_h = 1 + (t / 2) % 4;
        lf_case(cno, mb_w, mb_h, (t * 7) % 17, 0x5678u + t, 0);
        cno++;
    }
}

/* ---- rv30_decode_init ---- */
static void init_case(uint32_t cno, int extra_size, int coded_w, int coded_h, uint32_t seed, int raw)
{
    RV34DecContext r;
    AVCodecContext avctx;
    uint8_t extra[64];
    uint32_t s = seed;
    int i, ret;
    uint64_t h;
    char hex[160];
    memset(&r, 0, sizeof(r));
    memset(&avctx, 0, sizeof(avctx));
    for (i = 0; i < 64; i++)
        extra[i] = (uint8_t)lcg_next(&s);
    avctx.extradata = extra;
    avctx.extradata_size = extra_size;
    avctx.coded_width = coded_w;
    avctx.coded_height = coded_h;
    avctx.priv_data = &r;
    reset_log();
    ret = rv30_decode_init(&avctx);
    h = 14695981039346656037ull;
    h = fnv_i32(h, (int32_t)ret);
    h = fnv_i32(h, r.max_rpr);
    h = fnv_i32(h, r.rv30);
    h = fnv_i32(h, r.orig_width);
    h = fnv_i32(h, r.orig_height);
    h = fnv_u32(h, (uint32_t)(r.luma_dc_quant_i == rv30_luma_dc_quant));
    h = fnv_u32(h, (uint32_t)(r.luma_dc_quant_p == rv30_luma_dc_quant));
    h = fnv_u32(h, (uint32_t)(r.parse_slice_header == rv30_parse_slice_header));
    h = fnv_u32(h, (uint32_t)(r.decode_intra_types == rv30_decode_intra_types));
    h = fnv_u32(h, (uint32_t)(r.decode_mb_info == rv30_decode_mb_info));
    h = fnv_u32(h, (uint32_t)(r.loop_filter == rv30_loop_filter));
    if (g_raw) {
        if (raw) {
            hex_bytes(hex, extra, extra_size > 0 ? extra_size : 0);
            emit("raw init c=%u extra_size=%d coded=%dx%d extra=%s ret=%d max_rpr=%d rv30=%d orig=%dx%d",
                 cno, extra_size, coded_w, coded_h, hex, ret, r.max_rpr, r.rv30, r.orig_width, r.orig_height);
        }
    } else {
        emit("init c=%u extra_size=%d coded=%dx%d ret=%d max_rpr=%d rv30=%d orig=%dx%d fnv=%016llx log=%s",
             cno, extra_size, coded_w, coded_h, ret, r.max_rpr, r.rv30, r.orig_width, r.orig_height, (unsigned long long)h, g_log);
    }
}

static void run_init(void)
{
    static const int sizes[] = { 0, 1, 2, 3, 4, 8, 16, 21, 22, 23, 30, 64 };
    uint32_t cno = 0;
    int t;
    for (t = 0; t < 12; t++)
        init_case(cno++, sizes[t], 320, 240, 0x9999u + t, t < 3);
    for (t = 0; t < 8; t++)
        init_case(cno++, 2 + t, 16 * (t + 1), 16 * (1 + t % 3), 0x7777u + t, 0);
}

/* ------------------------------------------------------------------ */
int main(int argc, char **argv)
{
#ifdef _WIN32
    /* LF-only stdout so the embedded fixtures are byte-identical on
     * regeneration (the C runtime otherwise translates \n -> \r\n). */
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    g_raw = argc > 1 && strcmp(argv[1], "raw") == 0;
    init_crop_tab();
    run_wlf();
    run_dit();
    run_dmb();
    run_psh();
    run_gso();
    run_lf();
    run_init();
    return 0;
}
