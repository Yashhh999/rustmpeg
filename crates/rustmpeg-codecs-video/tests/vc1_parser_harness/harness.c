/*
 * Oracle harness for libavcodec/vc1_parser.c (FFmpeg release/9.1).
 *
 * Links the VERBATIM release/9.1 parser (src/libavcodec/vc1_parser.c,
 * sha256 a3980ca983f5a7c9d2462556878aac712ddd04e883aa6cda104a77873f2c16d1)
 * compiled with -O2 -fwrapv against the real FFmpeg 9.1 static build
 * (git tree 08fe207, configure --disable-asm --enable-static --disable-shared
 * --prefix=/home/vscode/ffmpeg9-inst, libavcodec 63.24.101).  All decoder
 * dependencies (vc1.c, vc1dsp.c, parser.c, get_bits.h, utils.c, ...) come
 * from libavcodec.a / libavutil.a; the parser itself is the verbatim file.
 *
 *     gcc -O2 -fwrapv -I "$FFMPEG9_SRC" -o harness harness.c \
 *         -L "$FFMPEG9_INST/lib" -lavcodec -lavutil -lswresample -lm -lz \
 *         -latomic -pthread -llzma
 *     ./harness > transcript.txt
 *
 * with FFMPEG9_SRC=/home/vscode/ffmpeg9 (the source tree the static build
 * was made from; it provides config.h and the internal headers) and
 * FFMPEG9_INST=/home/vscode/ffmpeg9-inst.
 *
 * The harness generates deterministic synthetic VC-1 / WMV3 elementary
 * streams with a bit writer (no RNG, no clock, no threads), feeds them
 * through the public av_parser_init / av_parser_parse2 API with a
 * configurable chunk size, and dumps, for every call:
 *
 *   CALL <index> <buf_size> <pts> <dts> <pos>
 *   RET  <index> <pkt_size> <pkt-hex | H<fnv1a64>>
 *   S    <AVCodecParserContext fields + timestamp ring>
 *   A    <AVCodecContext fields>
 *   V    <VC1ParseContext internals: pc, v, unesc/search state>
 *
 * Packet hex is emitted verbatim up to 1024 bytes; longer packets are
 * summarized by their FNV-1a 64-bit hash (the Rust side mirrors both).
 * The transcript is byte-for-byte deterministic: two runs are identical.
 */
#include <libavcodec/avcodec.h>
#include <libavcodec/parser.h>
#include <libavutil/log.h>
#include <libavutil/mem.h>
#include <libavutil/opt.h>
#include <libavutil/rational.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The verbatim release/9.1 parser under test. */
#include "src/libavcodec/vc1_parser.c"

/* ------------------------------------------------------------------ */
/* bit writer (MSB first, like GetBitContext)                          */
/* ------------------------------------------------------------------ */

typedef struct {
    uint8_t *base;
    size_t len;
    int bitpos;
} BitW;

static void bw_init(BitW *b, uint8_t *base, size_t len)
{
    b->base = base;
    b->len = len;
    b->bitpos = 0;
}

static void bw_bits(BitW *b, uint32_t v, int n)
{
    int i;
    for (i = n - 1; i >= 0; i--) {
        if (b->bitpos == 0)
            b->base[b->len] = 0;
        b->base[b->len] |= (uint8_t)(((v >> i) & 1u) << (7 - b->bitpos));
        if (++b->bitpos == 8) {
            b->bitpos = 0;
            b->len++;
        }
    }
}

static void bw_flush(BitW *b)
{
    if (b->bitpos) {
        b->len++;
        b->bitpos = 0;
    }
}

/* ------------------------------------------------------------------ */
/* stream buffer                                                       */
/* ------------------------------------------------------------------ */

static uint8_t g_stream[1 << 20];
static size_t g_len;
static BitW g_bw;

static void put_marker(uint32_t code)
{
    g_stream[g_len++] = 0;
    g_stream[g_len++] = 0;
    g_stream[g_len++] = 1;
    g_stream[g_len++] = (uint8_t)code;
}

static void begin_hdr(uint32_t code)
{
    put_marker(code);
    bw_init(&g_bw, g_stream, g_len);
}

static void end_hdr(void)
{
    bw_flush(&g_bw);
    g_len = g_bw.len;
}

static void put_bytes(const uint8_t *d, size_t n)
{
    memcpy(g_stream + g_len, d, n);
    g_len += n;
}

/* deterministic filler payload (xorshift32) */
static uint32_t g_rng = 0x12345678u;
static uint32_t rng_next(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static void put_random(size_t n)
{
    size_t i;
    for (i = 0; i < n; i++)
        g_stream[g_len++] = (uint8_t)rng_next();
}

/* ------------------------------------------------------------------ */
/* header generators                                                   */
/* ------------------------------------------------------------------ */

/* 00 00 01 0F : simple / main / complex profile sequence header */
typedef struct {
    int profile, res_y411, res_sprite, frmrtq, bitrtq, loop_filter, res_x8,
        multires, res_fasttx, fastuvmc, extended_mv, dquant, vstransform,
        res_transtab, overlap, resync_marker, rangered, max_b_frames,
        quantizer_mode, finterpflag, res_rtm_flag;
    int sprite_w, sprite_h, sprite_fr, sprite_dc, skip16;
} SeqSimpleArgs;

static void gen_seq_simple(SeqSimpleArgs a)
{
    begin_hdr(0x0F);
    bw_bits(&g_bw, (uint32_t)a.profile, 2);
    bw_bits(&g_bw, (uint32_t)a.res_y411, 1);
    bw_bits(&g_bw, (uint32_t)a.res_sprite, 1);
    bw_bits(&g_bw, (uint32_t)a.frmrtq, 3);
    bw_bits(&g_bw, (uint32_t)a.bitrtq, 5);
    bw_bits(&g_bw, (uint32_t)a.loop_filter, 1);
    bw_bits(&g_bw, (uint32_t)a.res_x8, 1);
    bw_bits(&g_bw, (uint32_t)a.multires, 1);
    bw_bits(&g_bw, (uint32_t)a.res_fasttx, 1);
    bw_bits(&g_bw, (uint32_t)a.fastuvmc, 1);
    bw_bits(&g_bw, (uint32_t)a.extended_mv, 1);
    bw_bits(&g_bw, (uint32_t)a.dquant, 2);
    bw_bits(&g_bw, (uint32_t)a.vstransform, 1);
    bw_bits(&g_bw, (uint32_t)a.res_transtab, 1);
    bw_bits(&g_bw, (uint32_t)a.overlap, 1);
    bw_bits(&g_bw, (uint32_t)a.resync_marker, 1);
    bw_bits(&g_bw, (uint32_t)a.rangered, 1);
    bw_bits(&g_bw, (uint32_t)a.max_b_frames, 3);
    bw_bits(&g_bw, (uint32_t)a.quantizer_mode, 2);
    bw_bits(&g_bw, (uint32_t)a.finterpflag, 1);
    if (a.res_sprite) {
        bw_bits(&g_bw, (uint32_t)a.sprite_w, 11);
        bw_bits(&g_bw, (uint32_t)a.sprite_h, 11);
        bw_bits(&g_bw, (uint32_t)a.sprite_fr, 5);
        bw_bits(&g_bw, (uint32_t)a.res_x8, 1);
        bw_bits(&g_bw, (uint32_t)a.sprite_dc, 1);
        bw_bits(&g_bw, 0, 3);
    } else {
        bw_bits(&g_bw, (uint32_t)a.res_rtm_flag, 1);
    }
    if (!a.res_fasttx)
        bw_bits(&g_bw, (uint32_t)a.skip16, 16);
    end_hdr();
}

/* 00 00 01 0F : advanced profile sequence header */
typedef struct {
    int level, chromaformat, frmrtq, bitrtq, postprocflag, max_coded_width,
        max_coded_height, broadcast, interlace, tfcntrflag, finterpflag,
        psf, display, disp_w, disp_h, ar, ar_w, ar_h, fps, fps_num, fps_nr,
        fps_dr, color, color_prim, transfer_char, matrix_coef, hrd,
        hrd_num_leaky_buckets;
} SeqAdvArgs;

static void gen_seq_adv(SeqAdvArgs a)
{
    begin_hdr(0x0F);
    bw_bits(&g_bw, 3, 2); /* profile = PROFILE_ADVANCED */
    bw_bits(&g_bw, (uint32_t)a.level, 3);
    bw_bits(&g_bw, (uint32_t)a.chromaformat, 2);
    bw_bits(&g_bw, (uint32_t)a.frmrtq, 3);
    bw_bits(&g_bw, (uint32_t)a.bitrtq, 5);
    bw_bits(&g_bw, (uint32_t)a.postprocflag, 1);
    bw_bits(&g_bw, (uint32_t)a.max_coded_width, 12);
    bw_bits(&g_bw, (uint32_t)a.max_coded_height, 12);
    bw_bits(&g_bw, (uint32_t)a.broadcast, 1);
    bw_bits(&g_bw, (uint32_t)a.interlace, 1);
    bw_bits(&g_bw, (uint32_t)a.tfcntrflag, 1);
    bw_bits(&g_bw, (uint32_t)a.finterpflag, 1);
    bw_bits(&g_bw, 0, 1); /* reserved */
    bw_bits(&g_bw, (uint32_t)a.psf, 1);
    if (a.display) {
        bw_bits(&g_bw, 1, 1);
        bw_bits(&g_bw, (uint32_t)a.disp_w, 14);
        bw_bits(&g_bw, (uint32_t)a.disp_h, 14);
        if (a.ar) {
            bw_bits(&g_bw, 1, 1);
            bw_bits(&g_bw, (uint32_t)a.ar, 4);
            if (a.ar == 15) {
                bw_bits(&g_bw, (uint32_t)a.ar_w, 8);
                bw_bits(&g_bw, (uint32_t)a.ar_h, 8);
            }
        } else {
            bw_bits(&g_bw, 0, 1);
        }
        if (a.fps) {
            bw_bits(&g_bw, 1, 1);
            if (a.fps_num) {
                bw_bits(&g_bw, 1, 1);
                bw_bits(&g_bw, (uint32_t)a.fps_nr, 16);
            } else {
                bw_bits(&g_bw, 0, 1);
                bw_bits(&g_bw, (uint32_t)a.fps_nr, 8);
                bw_bits(&g_bw, (uint32_t)a.fps_dr, 4);
            }
        } else {
            bw_bits(&g_bw, 0, 1);
        }
        if (a.color) {
            bw_bits(&g_bw, 1, 1);
            bw_bits(&g_bw, (uint32_t)a.color_prim, 8);
            bw_bits(&g_bw, (uint32_t)a.transfer_char, 8);
            bw_bits(&g_bw, (uint32_t)a.matrix_coef, 8);
        } else {
            bw_bits(&g_bw, 0, 1);
        }
    } else {
        bw_bits(&g_bw, 0, 1);
    }
    bw_bits(&g_bw, (uint32_t)a.hrd, 1);
    if (a.hrd) {
        bw_bits(&g_bw, (uint32_t)a.hrd_num_leaky_buckets, 5);
        bw_bits(&g_bw, 0, 4); /* bitrate exponent */
        bw_bits(&g_bw, 0, 4); /* buffer size exponent */
        {
            int i;
            for (i = 0; i < a.hrd_num_leaky_buckets; i++) {
                bw_bits(&g_bw, 0, 16);
                bw_bits(&g_bw, 0, 16);
            }
        }
    }
    end_hdr();
}

/* 00 00 01 0E : entry point header */
typedef struct {
    int broken_link, closed_entry, panscanflag, refdist_flag, loop_filter,
        fastuvmc, extended_mv, dquant, vstransform, overlap, quantizer_mode,
        coded_size, size_w, size_h, extended_dmv, range_mapy_flag, range_mapy,
        range_mapuv_flag, range_mapuv, hrd_num_leaky_buckets;
} EntryArgs;

static void gen_entry(EntryArgs a)
{
    begin_hdr(0x0E);
    bw_bits(&g_bw, (uint32_t)a.broken_link, 1);
    bw_bits(&g_bw, (uint32_t)a.closed_entry, 1);
    bw_bits(&g_bw, (uint32_t)a.panscanflag, 1);
    bw_bits(&g_bw, (uint32_t)a.refdist_flag, 1);
    bw_bits(&g_bw, (uint32_t)a.loop_filter, 1);
    bw_bits(&g_bw, (uint32_t)a.fastuvmc, 1);
    bw_bits(&g_bw, (uint32_t)a.extended_mv, 1);
    bw_bits(&g_bw, (uint32_t)a.dquant, 2);
    bw_bits(&g_bw, (uint32_t)a.vstransform, 1);
    bw_bits(&g_bw, (uint32_t)a.overlap, 1);
    bw_bits(&g_bw, (uint32_t)a.quantizer_mode, 2);
    {
        int i;
        for (i = 0; i < a.hrd_num_leaky_buckets; i++)
            bw_bits(&g_bw, 0, 8); /* hrd_full[n] */
    }
    if (a.coded_size) {
        bw_bits(&g_bw, 1, 1);
        bw_bits(&g_bw, (uint32_t)a.size_w, 12);
        bw_bits(&g_bw, (uint32_t)a.size_h, 12);
    } else {
        bw_bits(&g_bw, 0, 1);
    }
    if (a.extended_mv)
        bw_bits(&g_bw, (uint32_t)a.extended_dmv, 1);
    bw_bits(&g_bw, (uint32_t)a.range_mapy_flag, 1);
    if (a.range_mapy_flag)
        bw_bits(&g_bw, (uint32_t)a.range_mapy, 3);
    bw_bits(&g_bw, (uint32_t)a.range_mapuv_flag, 1);
    if (a.range_mapuv_flag)
        bw_bits(&g_bw, (uint32_t)a.range_mapuv, 3);
    end_hdr();
}

/* 00 00 01 0D : simple / main profile frame header */
typedef struct {
    int finterpflag, interpfrm, framecnt, rangered, rangeredfrm, pict_bit,
        b_bit, bfraction_idx, bfraction_ext, buffer_fullness, max_b_frames;
} FrameSimpleArgs;

static void gen_frame_simple(FrameSimpleArgs a)
{
    begin_hdr(0x0D);
    if (a.finterpflag)
        bw_bits(&g_bw, (uint32_t)a.interpfrm, 1);
    bw_bits(&g_bw, (uint32_t)a.framecnt, 2);
    if (a.rangered)
        bw_bits(&g_bw, (uint32_t)a.rangeredfrm, 1);
    bw_bits(&g_bw, (uint32_t)a.pict_bit, 1);
    if (a.pict_bit == 0 && a.max_b_frames != 0)
        bw_bits(&g_bw, (uint32_t)a.b_bit, 1);
    if (a.pict_bit == 0 && a.max_b_frames != 0 && a.b_bit == 0) {
        /* B picture: bfraction */
        bw_bits(&g_bw, (uint32_t)a.bfraction_idx, 3);
        if (a.bfraction_idx == 7)
            bw_bits(&g_bw, (uint32_t)a.bfraction_ext, 4);
    }
    if (a.pict_bit == 0 && (a.max_b_frames == 0 || a.b_bit != 0)) {
        /* I picture: buffer fullness */
        bw_bits(&g_bw, (uint32_t)a.buffer_fullness, 7);
    }
    end_hdr();
}

/* 00 00 01 0D : advanced profile frame header.
 *
 * `pict` is the 3-bit fptype in field mode and the get_unary(0,4) index
 * (0=P, 1=B, 2=I, 3=BI, 4=skipped P) otherwise. */
typedef struct {
    int interlace, fcm, field_mode, pict, tfcntrflag, tfcntr, broadcast,
        rptfrm, tff, rff, panscanflag, p_frame_skipped, rnd, uvsamp,
        refdist_flag, refdist, refdist_unary, bfraction_idx, bfraction_ext,
        finterpflag, interpfrm, pqindex, halfpq, pquantizer, postprocflag,
        postproc, quantizer_mode;
} FrameAdvArgs;

static void gen_frame_adv(FrameAdvArgs a)
{
    begin_hdr(0x0D);
    if (a.interlace) {
        /* decode012: 0 -> "0", 1 -> "10", 2 -> "11" */
        if (a.fcm == 0) {
            bw_bits(&g_bw, 0, 1);
        } else if (a.fcm == 1) {
            bw_bits(&g_bw, 0b10, 2);
        } else {
            bw_bits(&g_bw, 0b11, 2);
        }
    }
    if (a.field_mode) {
        bw_bits(&g_bw, (uint32_t)a.pict, 3);
    } else {
        /* get_unary(gb, 0, 4): 0 -> "0", 1 -> "10", 2 -> "110",
           3 -> "1110", 4 -> "1111" */
        int n = a.pict;
        int i;
        for (i = 0; i < n; i++)
            bw_bits(&g_bw, 1, 1);
        if (n < 4)
            bw_bits(&g_bw, 0, 1);
    }
    if (a.tfcntrflag)
        bw_bits(&g_bw, (uint32_t)a.tfcntr, 8);
    if (a.broadcast) {
        if (!a.interlace) {
            bw_bits(&g_bw, (uint32_t)a.rptfrm, 2);
        } else {
            bw_bits(&g_bw, (uint32_t)a.tff, 1);
            bw_bits(&g_bw, (uint32_t)a.rff, 1);
        }
    }
    if (a.p_frame_skipped)
        goto done;
    bw_bits(&g_bw, (uint32_t)a.rnd, 1);
    if (a.interlace)
        bw_bits(&g_bw, (uint32_t)a.uvsamp, 1);
    if (a.field_mode) {
        if (a.refdist_flag) {
            bw_bits(&g_bw, (uint32_t)a.refdist, 2);
            if (a.refdist == 3) {
                int i;
                for (i = 0; i < a.refdist_unary; i++)
                    bw_bits(&g_bw, 1, 1);
                bw_bits(&g_bw, 0, 1);
            }
        }
        if (a.pict & 4) { /* B / BI */
            bw_bits(&g_bw, (uint32_t)a.bfraction_idx, 3);
            if (a.bfraction_idx == 7)
                bw_bits(&g_bw, (uint32_t)a.bfraction_ext, 4);
        }
    } else if (a.fcm == 0) {
        if (a.finterpflag)
            bw_bits(&g_bw, (uint32_t)a.interpfrm, 1);
        if (a.pict == 1) { /* B */
            bw_bits(&g_bw, (uint32_t)a.bfraction_idx, 3);
            if (a.bfraction_idx == 7)
                bw_bits(&g_bw, (uint32_t)a.bfraction_ext, 4);
        }
    }
    bw_bits(&g_bw, (uint32_t)a.pqindex, 5);
    if (a.pqindex < 9)
        bw_bits(&g_bw, (uint32_t)a.halfpq, 1);
    if (a.quantizer_mode == 1) /* QUANT_FRAME_EXPLICIT */
        bw_bits(&g_bw, (uint32_t)a.pquantizer, 1);
    if (a.postprocflag)
        bw_bits(&g_bw, (uint32_t)a.postproc, 2);
done:
    end_hdr();
}

/* ------------------------------------------------------------------ */
/* case table                                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *name;
    int codec_id;
    int flags;
    int chunk;
    long skip_loop_filter; /* -1 = default */
    long bf;               /* -1 = default */
    long max_pixels;       /* -1 = default */
    long lowres;           /* -1 = default */
    int vs_w, vs_h;        /* -1 = default */
    const uint8_t *extra;
    int extra_size;
    const uint8_t *data;
    int data_size;
} Case;

/* per-case stream scratch */
static uint8_t s_simple[4096];
static uint8_t s_adv[4096];
static uint8_t s_ep[4096];
static uint8_t s_frame[4096];
static uint8_t s_stream[65536];
static uint8_t s_extra[4096];

static void reset_stream(void)
{
    g_len = 0;
    g_rng = 0x12345678u;
}

/* ------------------------------------------------------------------ */
/* transcript helpers                                                  */
/* ------------------------------------------------------------------ */

static uint64_t fnv1a(const uint8_t *d, size_t n)
{
    uint64_t h = 1469598103934665603ULL;
    size_t i;
    for (i = 0; i < n; i++) {
        h ^= d[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int64_t get_opt_int(AVCodecContext *avctx, const char *name)
{
    int64_t v = 0;
    av_opt_get_int(avctx, name, 0, &v);
    return v;
}

static void hexdump(const uint8_t *d, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++)
        printf("%02x", d[i]);
}

#define VD(field) printf(" %d", (int)(vpc->field))

static void dump_call(AVCodecParserContext *s, AVCodecContext *avctx,
                      int index, const uint8_t *pout, int pout_size,
                      int buf_size, int64_t pts, int64_t dts, int64_t pos)
{
    VC1ParseContext *vpc = s->priv_data;
    int i;

    printf("CALL %d %d %lld %lld %lld\n", index, buf_size,
           (long long)pts, (long long)dts, (long long)pos);
    printf("RET %d %d ", index, pout_size);
    if (pout_size > 0 && pout) {
        if (pout_size <= 1024)
            hexdump(pout, (size_t)pout_size);
        else
            printf("H%016llx", (unsigned long long)fnv1a(pout, (size_t)pout_size));
    }
    printf("\n");

    printf("S %d %d %d %d %d %d %d %d %d %d %lld %lld %lld %lld %lld %lld %lld %d %d",
           s->pict_type, s->repeat_pict, s->field_order, s->format,
           s->width, s->height, s->coded_width, s->coded_height,
           s->key_frame, s->flags,
           (long long)s->pts, (long long)s->dts, (long long)s->pos,
           (long long)s->offset, (long long)s->frame_offset,
           (long long)s->next_frame_offset, (long long)s->cur_offset,
           s->fetch_timestamp, s->cur_frame_start_index);
    for (i = 0; i < AV_PARSER_PTS_NB; i++)
        printf(" %lld", (long long)s->cur_frame_offset[i]);
    for (i = 0; i < AV_PARSER_PTS_NB; i++)
        printf(" %lld", (long long)s->cur_frame_end[i]);
    for (i = 0; i < AV_PARSER_PTS_NB; i++)
        printf(" %lld", (long long)s->cur_frame_pts[i]);
    for (i = 0; i < AV_PARSER_PTS_NB; i++)
        printf(" %lld", (long long)s->cur_frame_dts[i]);
    for (i = 0; i < AV_PARSER_PTS_NB; i++)
        printf(" %lld", (long long)s->cur_frame_pos[i]);
    printf("\n");

    printf("A %d %d %d %d %d %lld %d %d %d %d %d %d %d %d %d %d %d %d",
           avctx->width, avctx->height, avctx->coded_width, avctx->coded_height,
           avctx->pix_fmt, (long long)avctx->bit_rate, avctx->profile, avctx->level,
           avctx->framerate.num, avctx->framerate.den,
           avctx->sample_aspect_ratio.num, avctx->sample_aspect_ratio.den,
           (int)get_opt_int(avctx, "bf"),
           (int)get_opt_int(avctx, "skip_loop_filter"),
           (int)get_opt_int(avctx, "max_pixels"),
           (int)get_opt_int(avctx, "lowres"),
           avctx->codec_id, avctx->codec_type);
    printf("\n");

    printf("V %d %d %zu %zu %d %d %d %u %d %d %d %d %llu",
           vpc->prev_start_code, vpc->extradata_parsed, vpc->bytes_to_skip,
           vpc->unesc_index, vpc->search_state,
           vpc->pc.index, vpc->pc.last_index, vpc->pc.buffer_size,
           vpc->pc.state, vpc->pc.frame_start_found, vpc->pc.overread,
           vpc->pc.overread_index, (unsigned long long)vpc->pc.state64);
    VD(v.profile);
    VD(v.chromaformat);
    VD(v.s.pict_type);
    VD(v.broadcast);
    VD(v.interlace);
    VD(v.psf);
    VD(v.tff);
    VD(v.rff);
    VD(v.rptfrm);
    VD(v.max_b_frames);
    VD(v.quantizer_mode);
    VD(v.field_mode);
    VD(v.fcm);
    VD(v.fptype);
    VD(v.refdist_flag);
    VD(v.extended_mv);
    VD(v.dquant);
    VD(v.vstransform);
    VD(v.overlap);
    VD(v.postprocflag);
    VD(v.hrd_param_flag);
    VD(v.hrd_num_leaky_buckets);
    VD(v.pqindex);
    VD(v.pq);
    VD(v.halfpq);
    VD(v.pquantizer);
    printf(" %d", (int)vpc->v.bfraction);
    VD(v.bfraction_lut_index);
    VD(v.rangered);
    VD(v.rangeredfrm);
    VD(v.res_rtm_flag);
    VD(v.level);
    VD(v.max_coded_width);
    VD(v.max_coded_height);
    VD(v.color_prim);
    VD(v.transfer_char);
    VD(v.matrix_coef);
    VD(v.frmrtq_postproc);
    VD(v.bitrtq_postproc);
    VD(v.loop_filter);
    VD(v.multires);
    VD(v.res_fasttx);
    VD(v.fastuvmc);
    VD(v.extended_dmv);
    VD(v.resync_marker);
    VD(v.res_x8);
    VD(v.res_sprite);
    VD(v.res_y411);
    VD(v.broken_link);
    VD(v.closed_entry);
    VD(v.panscanflag);
    VD(v.refdist);
    VD(v.frfd);
    VD(v.brfd);
    VD(v.numref);
    VD(v.reffield);
    VD(v.cur_field_type);
    printf(" %d %d", vpc->v.ref_field_type[0], vpc->v.ref_field_type[1]);
    VD(v.p_frame_skipped);
    VD(v.uvsamp);
    VD(v.postproc);
    VD(v.dquantfrm);
    VD(v.dqprofile);
    VD(v.dqsbedge);
    VD(v.dqbilevel);
    VD(v.altpq);
    VD(v.interpfrm);
    VD(v.bi_type);
    VD(v.respic);
    VD(v.first_pic_header_flag);
    VD(v.pic_header_flag);
    VD(v.second_field);
    VD(v.parse_only);
    VD(v.s.slice_context_count);
    VD(v.s.height);
    VD(v.s.mb_height);
    VD(v.finterpflag);
    VD(v.range_mapy_flag);
    VD(v.range_mapy);
    VD(v.range_mapuv_flag);
    VD(v.range_mapuv);
    VD(v.res_transtab);
    printf("\n");
}

static void run_case(const Case *c, const uint8_t *data, int data_size)
{
    AVCodecContext *avctx;
    AVCodecParserContext *s;
    int off = 0;
    int guard = 0;

    printf("CASE %s\n", c->name);
    printf("CFG %d %d %d %ld %ld %ld %ld %d %d %d %d\n",
           c->codec_id, c->flags, c->chunk, c->skip_loop_filter, c->bf,
           c->max_pixels, c->lowres, c->vs_w, c->vs_h, c->extra_size,
           data_size);
    printf("EXTRA ");
    hexdump(c->extra, (size_t)c->extra_size);
    printf("\nDATA ");
    hexdump(data, (size_t)data_size);
    printf("\n");

    avctx = avcodec_alloc_context3(NULL);
    if (!avctx) {
        printf("NOAVCTX\nEND\n");
        return;
    }
    avctx->codec_id = c->codec_id;
    if (c->skip_loop_filter >= 0)
        av_opt_set_int(avctx, "skip_loop_filter", c->skip_loop_filter, 0);
    if (c->bf >= 0)
        av_opt_set_int(avctx, "bf", c->bf, 0);
    if (c->max_pixels >= 0)
        av_opt_set_int(avctx, "max_pixels", c->max_pixels, 0);
    if (c->lowres >= 0)
        av_opt_set_int(avctx, "lowres", c->lowres, 0);
    if (c->vs_w >= 0 && c->vs_h >= 0)
        av_opt_set_image_size(avctx, "video_size", c->vs_w, c->vs_h, 0);
    if (c->extra_size > 0) {
        avctx->extradata = av_mallocz((size_t)c->extra_size + AV_INPUT_BUFFER_PADDING_SIZE);
        memcpy(avctx->extradata, c->extra, (size_t)c->extra_size);
        avctx->extradata_size = c->extra_size;
    }

    s = av_parser_init(c->codec_id);
    if (!s) {
        printf("NOPARSER\nEND\n");
        avcodec_free_context(&avctx);
        return;
    }
    if (s->parser != (const AVCodecParser *)&ff_vc1_parser) {
        printf("WRONGPARSER\nEND\n");
        av_parser_close(s);
        avcodec_free_context(&avctx);
        exit(1);
    }

    while (off < data_size) {
        int n = c->chunk > 0 ? (c->chunk < data_size - off ? c->chunk : data_size - off)
                             : (data_size - off);
        uint8_t *pout = NULL;
        int pout_size = 0;
        int index;
        int64_t pos = off;
        index = av_parser_parse2(s, avctx, &pout, &pout_size, data + off, n,
                                 0, 0, pos);
        dump_call(s, avctx, index, pout, pout_size, n, 0, 0, pos);
        off += index;
        if (++guard > 1000000) {
            printf("GUARD\n");
            break;
        }
    }
    {
        uint8_t *pout = NULL;
        int pout_size = 0;
        int index = av_parser_parse2(s, avctx, &pout, &pout_size, NULL, 0,
                                     0, 0, off);
        dump_call(s, avctx, index, pout, pout_size, 0, 0, 0, off);
    }
    printf("END\n");
    av_parser_close(s);
    av_freep(&avctx->extradata);
    avcodec_free_context(&avctx);
}

/* ------------------------------------------------------------------ */
/* case battery                                                        */
/* ------------------------------------------------------------------ */

int main(void)
{
    av_log_set_level(AV_LOG_QUIET);

    /* ---- sequence header cases ---- */
    {
        static const Case cases[] = {
            { "seq_simple_valid", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
            { "seq_simple_sprite", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
            { "seq_simple_resfasttx0", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
            { "seq_simple_y411", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
            { "seq_simple_fastuvmc0", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
            { "seq_simple_extmv", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
            { "seq_simple_transtab", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
            { "seq_main_valid", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
            { "seq_complex_valid", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
            { "seq_simple_truncated", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
            { "seq_adv_min", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_display_ar1", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_display_ar0", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_display_ar15", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_display_ar14", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_display_fps_table", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_display_fps_num", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_display_color", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_hrd0", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_hrd3", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_psf", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_chroma0", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_interlace_broadcast", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_adv_truncated", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_adv, 0 },
            { "seq_emulation", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_simple, 0 },
        };
        /* simple profile */
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        memcpy(s_simple, g_stream, g_len);
        run_case(&cases[0], s_simple, (int)g_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1, .res_sprite = 1,
                                        .sprite_w = 176, .sprite_h = 144, .sprite_fr = 3,
                                        .sprite_dc = 0 });
        memcpy(s_simple, g_stream, g_len);
        run_case(&cases[1], s_simple, (int)g_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1, .res_fasttx = 0, .skip16 = 0x402F });
        memcpy(s_simple, g_stream, g_len);
        run_case(&cases[2], s_simple, (int)g_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1, .res_y411 = 1 });
        memcpy(s_simple, g_stream, g_len);
        run_case(&cases[3], s_simple, (int)g_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 0 });
        memcpy(s_simple, g_stream, g_len);
        run_case(&cases[4], s_simple, (int)g_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1, .extended_mv = 1 });
        memcpy(s_simple, g_stream, g_len);
        run_case(&cases[5], s_simple, (int)g_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1, .res_transtab = 1 });
        memcpy(s_simple, g_stream, g_len);
        run_case(&cases[6], s_simple, (int)g_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 1, .fastuvmc = 1, .res_fasttx = 1,
                                        .max_b_frames = 2, .quantizer_mode = 1, .finterpflag = 1,
                                        .rangered = 1, .dquant = 2, .vstransform = 1, .overlap = 1,
                                        .resync_marker = 1, .multires = 1, .res_x8 = 1 });
        memcpy(s_simple, g_stream, g_len);
        run_case(&cases[7], s_simple, (int)g_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 2, .fastuvmc = 1 });
        memcpy(s_simple, g_stream, g_len);
        run_case(&cases[8], s_simple, (int)g_len);

        /* truncated: keep only the first 5 bytes of the valid header */
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        memcpy(s_simple, g_stream, 5);
        run_case(&cases[9], s_simple, (int)g_len);

        /* advanced profile */
        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[10], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .display = 1, .ar = 1,
                                  .max_coded_width = 87, .max_coded_height = 71,
                                  .disp_w = 175, .disp_h = 143 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[11], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .display = 1, .ar = 0,
                                  .max_coded_width = 87, .max_coded_height = 71,
                                  .disp_w = 175, .disp_h = 143 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[12], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .display = 1, .ar = 15,
                                  .ar_w = 16, .ar_h = 9, .max_coded_width = 87,
                                  .max_coded_height = 71, .disp_w = 175, .disp_h = 143 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[13], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .display = 1, .ar = 14,
                                  .max_coded_width = 87, .max_coded_height = 71,
                                  .disp_w = 175, .disp_h = 143 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[14], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .display = 1, .fps = 1,
                                  .fps_nr = 3, .fps_dr = 1, .max_coded_width = 87,
                                  .max_coded_height = 71, .disp_w = 175, .disp_h = 143 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[15], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .display = 1, .fps = 1,
                                  .fps_num = 1, .fps_nr = 30000, .max_coded_width = 87,
                                  .max_coded_height = 71, .disp_w = 175, .disp_h = 143 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[16], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .display = 1, .color = 1,
                                  .color_prim = 1, .transfer_char = 2, .matrix_coef = 3,
                                  .max_coded_width = 87, .max_coded_height = 71,
                                  .disp_w = 175, .disp_h = 143 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[17], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .hrd = 1, .hrd_num_leaky_buckets = 0 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[18], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .hrd = 1, .hrd_num_leaky_buckets = 3 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[19], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .psf = 1 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[20], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 0 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[21], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .interlace = 1, .broadcast = 1,
                                  .tfcntrflag = 1, .finterpflag = 1 });
        memcpy(s_adv, g_stream, g_len);
        run_case(&cases[22], s_adv, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        memcpy(s_adv, g_stream, 6);
        run_case(&cases[23], s_adv, (int)g_len);

        /* emulation prevention bytes inside a simple sequence header */
        reset_stream();
        put_marker(0x0F);
        put_bytes((const uint8_t *)"\x00\x00\x03\x01\x00\x00\x03\x02\x00\x00\x03\x03"
                  "\x00\x00\x03\x00\x00\x00\x03\x04\x00\x00\x03\x05", 24);
        memcpy(s_simple, g_stream, g_len);
        run_case(&cases[24], s_simple, (int)g_len);
    }

    /* ---- entry point cases ---- */
    {
        static const Case cases[] = {
            { "ep_min", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_ep, 0 },
            { "ep_size", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_ep, 0 },
            { "ep_extmv", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_ep, 0 },
            { "ep_rangemap", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_ep, 0 },
            { "ep_hrd", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_ep, 0 },
            { "ep_truncated", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_ep, 0 },
        };
        reset_stream();
        gen_entry((EntryArgs){ 0 });
        memcpy(s_ep, g_stream, g_len);
        run_case(&cases[0], s_ep, (int)g_len);

        reset_stream();
        gen_entry((EntryArgs){ .coded_size = 1, .size_w = 87, .size_h = 71 });
        memcpy(s_ep, g_stream, g_len);
        run_case(&cases[1], s_ep, (int)g_len);

        reset_stream();
        gen_entry((EntryArgs){ .extended_mv = 1, .extended_dmv = 1 });
        memcpy(s_ep, g_stream, g_len);
        run_case(&cases[2], s_ep, (int)g_len);

        reset_stream();
        gen_entry((EntryArgs){ .range_mapy_flag = 1, .range_mapy = 7,
                               .range_mapuv_flag = 1, .range_mapuv = 3 });
        memcpy(s_ep, g_stream, g_len);
        run_case(&cases[3], s_ep, (int)g_len);

        /* hrd_param_flag is set by the sequence header; build seq+ep together */
        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .hrd = 1, .hrd_num_leaky_buckets = 2 });
        gen_entry((EntryArgs){ .hrd_num_leaky_buckets = 2 });
        memcpy(s_ep, g_stream, g_len);
        run_case(&cases[4], s_ep, (int)g_len);

        reset_stream();
        gen_entry((EntryArgs){ .coded_size = 1, .size_w = 87, .size_h = 71 });
        memcpy(s_ep, g_stream, 4);
        run_case(&cases[5], s_ep, (int)g_len);
    }

    /* ---- simple-profile frame header cases ---- */
    {
        static const Case cases[] = {
            { "frame_simple_i", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_simple_p", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_simple_b", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_simple_bi", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_simple_bfraction21", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_simple_rangered", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_simple_finterp", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_simple_mss2", AV_CODEC_ID_MSS2, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
        };
        reset_stream();
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 0, .b_bit = 1, .buffer_fullness = 0x55, .max_b_frames = 0 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[0], s_frame, (int)g_len);

        reset_stream();
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .max_b_frames = 0 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[1], s_frame, (int)g_len);

        reset_stream();
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 0, .b_bit = 0, .bfraction_idx = 1, .max_b_frames = 2 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[2], s_frame, (int)g_len);

        reset_stream();
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 0, .b_bit = 0, .bfraction_idx = 7, .bfraction_ext = 15, .max_b_frames = 2 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[3], s_frame, (int)g_len);

        reset_stream();
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 0, .b_bit = 0, .bfraction_idx = 7, .bfraction_ext = 14, .max_b_frames = 2 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[4], s_frame, (int)g_len);

        reset_stream();
        gen_frame_simple((FrameSimpleArgs){ .rangered = 1, .rangeredfrm = 1, .pict_bit = 1, .max_b_frames = 0 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[5], s_frame, (int)g_len);

        reset_stream();
        gen_frame_simple((FrameSimpleArgs){ .finterpflag = 1, .interpfrm = 1, .pict_bit = 1, .max_b_frames = 0 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[6], s_frame, (int)g_len);

        reset_stream();
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .framecnt = 1, .max_b_frames = 0 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[7], s_frame, (int)g_len);
    }

    /* ---- advanced frame header cases ---- */
    {
        static const Case cases[] = {
            { "frame_adv_i", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_p", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_b", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_bi", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_skipped", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_field", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_field_b", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_interlace_frame", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_broadcast_rptfrm", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_tfcntr", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_panscan", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_postproc", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_qmode1", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_qmode2", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_qmode3", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_pqindex0", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_refdist", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_refdist_unary", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "frame_adv_truncated", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
        };
        /* Each case is a full stream: advanced sequence header + frame. */
        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 2, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[0], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 0, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[1], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 1, .bfraction_idx = 1, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[2], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 3, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[3], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 4, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[4], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .interlace = 1 });
        gen_frame_adv((FrameAdvArgs){ .interlace = 1, .fcm = 2, .field_mode = 1, .pict = 0,
                                      .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[5], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .interlace = 1 });
        gen_frame_adv((FrameAdvArgs){ .interlace = 1, .fcm = 2, .field_mode = 1, .pict = 4,
                                      .bfraction_idx = 1, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[6], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .interlace = 1 });
        gen_frame_adv((FrameAdvArgs){ .interlace = 1, .fcm = 1, .pict = 2, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[7], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .broadcast = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 2, .rptfrm = 3, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[8], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .tfcntrflag = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 2, .tfcntr = 0xAB, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[9], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        gen_entry((EntryArgs){ .panscanflag = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 2, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[10], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .postprocflag = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 2, .postproc = 2, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[11], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        gen_entry((EntryArgs){ .quantizer_mode = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 2, .pqindex = 5, .pquantizer = 1, .quantizer_mode = 1 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[12], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        gen_entry((EntryArgs){ .quantizer_mode = 2 });
        gen_frame_adv((FrameAdvArgs){ .pict = 2, .pqindex = 5, .quantizer_mode = 2 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[13], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        gen_entry((EntryArgs){ .quantizer_mode = 3 });
        gen_frame_adv((FrameAdvArgs){ .pict = 2, .pqindex = 5, .quantizer_mode = 3 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[14], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        gen_frame_adv((FrameAdvArgs){ .pict = 2, .pqindex = 0 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[15], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .interlace = 1 });
        gen_frame_adv((FrameAdvArgs){ .interlace = 1, .fcm = 2, .field_mode = 1, .pict = 0,
                                      .refdist_flag = 1, .refdist = 2, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[16], s_frame, (int)g_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .interlace = 1 });
        gen_frame_adv((FrameAdvArgs){ .interlace = 1, .fcm = 2, .field_mode = 1, .pict = 0,
                                      .refdist_flag = 1, .refdist = 3, .refdist_unary = 5, .pqindex = 5 });
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[17], s_frame, (int)g_len);

        /* truncated: full sequence header, then a 3-byte frame header */
        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        {
            size_t base = g_len;
            gen_frame_adv((FrameAdvArgs){ .pict = 2, .pqindex = 5 });
            g_len = base + 3;
        }
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[18], s_frame, (int)g_len);
    }

    /* ---- stream cases ---- */
    {
        static const Case cases[] = {
            { "stream_simple_ip", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_adv_ipb", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_field", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_slice", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_endofseq", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_split1", AV_CODEC_ID_VC1, 0, 1, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_split2", AV_CODEC_ID_VC1, 0, 2, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_split3", AV_CODEC_ID_VC1, 0, 3, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_split4", AV_CODEC_ID_VC1, 0, 4, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_split5", AV_CODEC_ID_VC1, 0, 5, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_split7", AV_CODEC_ID_VC1, 0, 7, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_split37", AV_CODEC_ID_VC1, 0, 37, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_whole", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_complete_frames", AV_CODEC_ID_VC1, PARSER_FLAG_COMPLETE_FRAMES, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_complete_frames_split", AV_CODEC_ID_VC1, PARSER_FLAG_COMPLETE_FRAMES, 3, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_emulation", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_garbage", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_eof_no_marker", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_start_code_at_end", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
            { "stream_zero_length_frames", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, NULL, 0, s_stream, 0 },
        };

        /* simple I/P stream */
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1, .max_b_frames = 2 });
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 0, .b_bit = 1, .buffer_fullness = 0x55, .max_b_frames = 2 });
        put_random(40);
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .max_b_frames = 2 });
        put_random(40);
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 0, .b_bit = 1, .buffer_fullness = 0x33, .max_b_frames = 2 });
        put_random(40);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[0], s_stream, (int)g_len);

        /* advanced I/P/B stream */
        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .interlace = 1, .broadcast = 1,
                                  .tfcntrflag = 1, .finterpflag = 1, .postprocflag = 1 });
        gen_entry((EntryArgs){ .refdist_flag = 1, .extended_mv = 1, .extended_dmv = 1 });
        gen_frame_adv((FrameAdvArgs){ .interlace = 1, .fcm = 2, .field_mode = 1, .pict = 0,
                                      .tfcntr = 1, .tff = 1, .rff = 0, .pqindex = 5,
                                      .postproc = 1, .interpfrm = 1 });
        put_random(60);
        gen_frame_adv((FrameAdvArgs){ .interlace = 1, .fcm = 2, .field_mode = 1, .pict = 1,
                                      .tfcntr = 2, .tff = 0, .rff = 1, .pqindex = 6,
                                      .postproc = 2, .bfraction_idx = 1 });
        put_random(60);
        gen_frame_adv((FrameAdvArgs){ .interlace = 1, .fcm = 2, .field_mode = 1, .pict = 4,
                                      .tfcntr = 3, .tff = 1, .rff = 1, .pqindex = 7,
                                      .postproc = 3, .bfraction_idx = 2 });
        put_random(60);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[1], s_stream, (int)g_len);

        /* field start codes */
        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1, .interlace = 1 });
        put_marker(0x0C);
        put_random(20);
        put_marker(0x0C);
        put_random(20);
        put_marker(0x0D);
        put_random(20);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[2], s_stream, (int)g_len);

        /* slice start codes */
        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        put_marker(0x0D);
        put_random(30);
        put_marker(0x0B);
        put_random(20);
        put_marker(0x0B);
        put_random(20);
        put_marker(0x0D);
        put_random(30);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[3], s_stream, (int)g_len);

        /* end of sequence */
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .max_b_frames = 0 });
        put_random(30);
        put_marker(0x0A);
        put_random(10);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[4], s_stream, (int)g_len);

        /* the split cases reuse the simple I/P stream */
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1, .max_b_frames = 2 });
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 0, .b_bit = 1, .buffer_fullness = 0x55, .max_b_frames = 2 });
        put_random(40);
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .max_b_frames = 2 });
        put_random(40);
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 0, .b_bit = 1, .buffer_fullness = 0x33, .max_b_frames = 2 });
        put_random(40);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[5], s_stream, (int)g_len);
        run_case(&cases[6], s_stream, (int)g_len);
        run_case(&cases[7], s_stream, (int)g_len);
        run_case(&cases[8], s_stream, (int)g_len);
        run_case(&cases[9], s_stream, (int)g_len);
        run_case(&cases[10], s_stream, (int)g_len);
        run_case(&cases[11], s_stream, (int)g_len);
        run_case(&cases[12], s_stream, (int)g_len);

        /* complete frames */
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1, .max_b_frames = 2 });
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 0, .b_bit = 1, .buffer_fullness = 0x55, .max_b_frames = 2 });
        put_random(40);
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .max_b_frames = 2 });
        put_random(40);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[13], s_stream, (int)g_len);
        run_case(&cases[14], s_stream, (int)g_len);

        /* emulation prevention bytes in frame payloads */
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .max_b_frames = 0 });
        put_bytes((const uint8_t *)"\x00\x00\x03\x01\x00\x00\x03\x02\x00\x00\x03\x03"
                  "\x00\x00\x03\x00\x00\x00\x03\x04\x00\x00\x03\x05", 24);
        put_marker(0x0D);
        put_random(20);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[15], s_stream, (int)g_len);

        /* garbage with embedded start codes */
        reset_stream();
        put_random(50);
        put_marker(0x0F);
        put_bytes((const uint8_t *)"\x00\x00\x03\x01\x00\x00\x03\x02", 8);
        put_random(30);
        put_marker(0x0D);
        put_random(30);
        put_marker(0x0D);
        put_random(30);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[16], s_stream, (int)g_len);

        /* EOF with no trailing marker */
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .max_b_frames = 0 });
        put_random(30);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[17], s_stream, (int)g_len);

        /* start code at the very end */
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .max_b_frames = 0 });
        put_random(30);
        put_marker(0x0D);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[18], s_stream, (int)g_len);

        /* zero-length frames: consecutive frame markers */
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        put_marker(0x0D);
        put_marker(0x0D);
        put_marker(0x0D);
        put_random(10);
        memcpy(s_stream, g_stream, g_len);
        run_case(&cases[19], s_stream, (int)g_len);
    }

    /* ---- extradata cases ---- */
    {
        static const Case cases[] = {
            { "extra_seq", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, s_extra, 0, s_frame, 0 },
            { "extra_seq_ep", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, s_extra, 0, s_frame, 0 },
            { "extra_multi", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, s_extra, 0, s_frame, 0 },
            { "extra_short", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, s_extra, 0, s_frame, 0 },
            { "extra_empty", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, s_extra, 0, s_frame, 0 },
            { "extra_truncated", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, s_extra, 0, s_frame, 0 },
            { "extra_garbage", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, s_extra, 0, s_frame, 0 },
            { "extra_ep_only", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, -1, -1, s_extra, 0, s_frame, 0 },
        };
        /* frame data for the extradata cases */
        reset_stream();
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .max_b_frames = 0 });
        put_random(20);
        memcpy(s_frame, g_stream, g_len);
        {
            int frame_len = (int)g_len;

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        memcpy(s_extra, g_stream, g_len);
        run_case(&cases[0], s_frame, frame_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        gen_entry((EntryArgs){ .coded_size = 1, .size_w = 87, .size_h = 71 });
        memcpy(s_extra, g_stream, g_len);
        run_case(&cases[1], s_frame, frame_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        gen_entry((EntryArgs){ 0 });
        gen_seq_simple((SeqSimpleArgs){ .profile = 1, .fastuvmc = 1 });
        gen_entry((EntryArgs){ .coded_size = 1, .size_w = 100, .size_h = 80 });
        memcpy(s_extra, g_stream, g_len);
        run_case(&cases[2], s_frame, frame_len);

        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1 });
        memcpy(s_extra, g_stream, 10);
        run_case(&cases[3], s_frame, frame_len);

        reset_stream();
        memcpy(s_extra, g_stream, 0);
        run_case(&cases[4], s_frame, frame_len);

        reset_stream();
        gen_seq_adv((SeqAdvArgs){ .chromaformat = 1 });
        memcpy(s_extra, g_stream, 7);
        run_case(&cases[5], s_frame, frame_len);

        reset_stream();
        put_random(40);
        memcpy(s_extra, g_stream, g_len);
        run_case(&cases[6], s_frame, frame_len);

        reset_stream();
        gen_entry((EntryArgs){ .coded_size = 1, .size_w = 87, .size_h = 71 });
        memcpy(s_extra, g_stream, g_len);
        run_case(&cases[7], s_frame, frame_len);
        }
    }

    /* ---- option cases ---- */
    {
        static const Case cases[] = {
            { "opt_skip_loop", AV_CODEC_ID_VC1, 0, 0, 48, -1, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "opt_bf", AV_CODEC_ID_VC1, 0, 0, -1, 5, -1, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "opt_maxpixels", AV_CODEC_ID_VC1, 0, 0, -1, -1, 1000, -1, -1, -1, NULL, 0, s_frame, 0 },
            { "opt_lowres", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, 1, -1, -1, NULL, 0, s_frame, 0 },
            { "opt_videosize", AV_CODEC_ID_VC1, 0, 0, -1, -1, -1, -1, 176, 144, NULL, 0, s_frame, 0 },
        };
        reset_stream();
        gen_seq_simple((SeqSimpleArgs){ .profile = 0, .fastuvmc = 1, .loop_filter = 1 });
        gen_frame_simple((FrameSimpleArgs){ .pict_bit = 1, .max_b_frames = 0 });
        put_random(20);
        memcpy(s_frame, g_stream, g_len);
        run_case(&cases[0], s_frame, (int)g_len);
        run_case(&cases[1], s_frame, (int)g_len);
        run_case(&cases[2], s_frame, (int)g_len);
        run_case(&cases[3], s_frame, (int)g_len);
        run_case(&cases[4], s_frame, (int)g_len);
    }

    printf("DONE\n");
    return 0;
}
